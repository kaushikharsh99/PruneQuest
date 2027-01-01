"""Offline contracts for structured calls and synthetic long-context retrieval."""

import json

import pytest

from prunequest.benchmarks.registry import BenchmarkRegistry
from prunequest.benchmarks.spec import BenchmarkSpec, NativeBenchmark
from prunequest.datasets import ScorerRegistry, TaskType
from prunequest.exceptions import BenchmarkError


def test_tool_metric_discovery_and_spec_dispatch():
    # This fails on the untouched upstream by design: no tool-call scorer.
    metadata = ScorerRegistry.get_scorer_info("tool_call_accuracy")
    assert metadata is not None
    assert metadata.higher_is_better and metadata.is_bounded_0_1
    assert ScorerRegistry.resolve_scorer(TaskType.TOOL_CALL)[0] == "tool_call_accuracy"
    spec = BenchmarkSpec(
        name="calls",
        dataset={"source": "jsonl", "path": "unused.jsonl"},
        task={"type": "tool_call"},
        scoring={"metric": "tool_call_accuracy"},
    )
    bench = NativeBenchmark(spec)
    assert bench.score_answer('{"name":"lookup","arguments":{"id":2}}',
                              '{"arguments":{"id":2},"name":"lookup"}')
    assert not bench.score_answer('{"name":"lookup","arguments":{"id":true}}',
                                  '{"name":"lookup","arguments":{"id":1}}')


def test_long_context_registry_and_reproducible_splits():
    # The second independent gap on untouched upstream.
    assert "long_context_retrieval" in BenchmarkRegistry.list_benchmarks()
    assert "long_context_retrieval" in BenchmarkRegistry.search_benchmarks("context")
    a = BenchmarkRegistry.get_benchmark("long_context_retrieval", seed=37)
    b = BenchmarkRegistry.get_benchmark("long_context_retrieval", seed=37)
    kwargs = dict(calibration_size=2, screening_size=2, dev_size=15, smoke_size=2)
    left, right = a.load_data(**kwargs), b.load_data(**kwargs)
    assert left == right
    roles = ["calibration", "screening", "dev", "test"]
    ids = [{s.id for s in left[role]} for role in roles]
    answers = [{s.gold_answer for s in left[role]} for role in roles]
    for i, first in enumerate(roles):
        for j in range(i + 1, len(roles)):
            assert ids[i].isdisjoint(ids[j]), first
            assert answers[i].isdisjoint(answers[j]), first
    assert left["smoke"] == left["dev"][:2]
    assert left["acceptance"] == left["dev"]


@pytest.mark.parametrize(
    ("prediction", "code"),
    [
        ('{"name":"lookup","arguments":', "invalid_json"),
        ('{"name":"lookup","name":"lookup","arguments":{"id":1}}', "invalid_json"),
        ('{"name":"lookup","arguments":{"id":NaN}}', "invalid_json"),
        ('{"name":"lookup","arguments":{"id":1e9999}}', "invalid_json"),
        ('{"name":"lookup","arguments":[]}', "invalid_call"),
        ('{"name":"lookup","arguments":"{bad"}', "invalid_call"),
        ('{"name":"wrong","arguments":{"id":1}}', "name_mismatch"),
        ('{"name":"lookup","arguments":{"id":true}}', "argument_type"),
        ('{"name":"lookup","arguments":{"id":"1"}}', "argument_type"),
        ('{"name":"lookup","arguments":{"id":2}}', "argument_value"),
        ('{"name":"lookup","arguments":{}}', "missing_argument"),
        ('{"name":"lookup","arguments":{"id":1,"extra":0}}', "unexpected_argument"),
        ('[]', "call_count"),
        ('[{"name":"lookup","arguments":{"id":1}},{"name":"extra","arguments":{}}]', "call_count"),
        ('{"calls":[{"name":"lookup","arguments":{"id":1}}],"schemas":{}}', "invalid_call"),
        ('prefix {"name":"lookup","arguments":{"id":1}}', "invalid_json"),
    ],
)
def test_typed_tool_call_failure_breakdown(prediction, code):
    from prunequest.benchmarks.tool_calls import score_tool_calls
    score = score_tool_calls(prediction, '{"name":"lookup","arguments":{"id":1}}')
    assert not score.correct
    assert code in {issue.code.value for issue in score.issues}
    assert isinstance(score.to_dict()["issues"], list)


def test_tool_call_normalization_preserves_types_precision_and_order():
    from prunequest.benchmarks.tool_calls import score_tool_calls
    gold = '{"calls":[{"name":"lookup","arguments":{"big":9007199254740993,"values":[1,true,null,{"x":"A"}]}},{"name":"done","arguments":{}}]}'
    correct = '[{"type":"function","id":"call-1","function":{"name":"lookup","arguments":"{\\"values\\":[1.0,true,null,{\\"x\\":\\"A\\"}],\\"big\\":9007199254740993.0}"}},{"name":"done","arguments":{}}]'
    score = score_tool_calls(correct, gold)
    assert score.correct and score.matched_calls == 2
    assert not score_tool_calls(correct.replace("9007199254740993.0", "9007199254740992.0"), gold).correct
    assert not score_tool_calls(correct.replace("1.0,true", "1.0,1"), gold).correct
    assert not score_tool_calls(correct.replace('A', 'a'), gold).correct
    calls = json.loads(correct)
    assert not score_tool_calls(json.dumps(list(reversed(calls))), gold).correct
    assert score_tool_calls('[]', '{"calls":[]}').correct


def test_tool_schema_validates_local_refs_and_invalid_gold_is_not_a_miss():
    from prunequest.benchmarks.tool_calls import score_tool_calls
    gold = {
        "calls": [{"name": "lookup", "arguments": {"id": 4}}],
        "schemas": {
            "lookup": {
                "type": "object",
                "$defs": {"id": {"type": "integer", "minimum": 2}},
                "properties": {"id": {"$ref": "#/$defs/id"}},
                "required": ["id"],
                "additionalProperties": False,
            },
        }
    }
    assert score_tool_calls('{"name":"lookup","arguments":{"id":4.0}}', json.dumps(gold)).correct
    invalid = score_tool_calls('{"name":"lookup","arguments":{"id":1}}', json.dumps(gold))
    assert not invalid.correct
    assert "argument_value" in {issue.code.value for issue in invalid.issues}
    assert any(issue.path == ("id",) for issue in invalid.issues)
    gold["calls"][0]["arguments"]["id"] = 1
    with pytest.raises(BenchmarkError, match="Invalid tool-call reference"):
        score_tool_calls('[]', json.dumps(gold))
    gold["schemas"]["lookup"]["properties"]["id"] = {"$ref": "https://example.invalid/schema"}
    with pytest.raises(BenchmarkError, match="Invalid tool-call reference"):
        score_tool_calls('[]', json.dumps(gold))


def test_tool_call_size_depth_and_no_exec():
    from prunequest.benchmarks.tool_calls import MAX_JSON_CHARS, score_tool_calls
    gold = '{"name":"lookup","arguments":{}}'
    for prediction in (' ' * (MAX_JSON_CHARS + 1), '[' * 100 + '0' + ']' * 100,
                       '__import__("os").system("false")'):
        score = score_tool_calls(prediction, gold)
        assert not score.correct
        assert score.issues[0].code.value == "invalid_json"


def test_dataset_inspection_partition_and_native_tool_reference(tmp_path):
    from prunequest.datasets import DatasetInspector, DatasetPartitioner, DatasetSourceResolver
    path = tmp_path / "calls.jsonl"
    rows = [
        {"question": f"Lookup {i}", "answer": {"name": "lookup", "arguments": {"id": i}}}
        for i in range(7)
    ]
    rows[0]["answer"] = []
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    inspection = DatasetInspector.inspect(str(path))
    assert inspection.task_type == "tool_call"
    assert inspection.proposed_scorer == "tool_call_accuracy"
    # The actual dataset partition path must retain JSON rather than repr.
    partitions, _ = DatasetPartitioner.partition_records(
        DatasetSourceResolver.resolve(str(path)), rows, "question", "answer",
        task_type="tool_call", scorer="tool_call_accuracy",
        calibration_size=1, screening_size=1, dev_size=3, seed=31,
    )
    native = NativeBenchmark(BenchmarkSpec(
        name="tools", dataset={"source": "jsonl", "path": str(path)},
        task={"type": "tool_call"}, scoring={"metric": "tool_call_accuracy"},
    ), seed=31)
    native_data = native.load_data(calibration_size=1, screening_size=1, dev_size=3)
    assert [s.id for s in native_data["dev"]] == [s.id for s in partitions["dev"]]
    assert [s.gold_answer for s in native_data["dev"]] == [s.gold_answer for s in partitions["dev"]]
    for sample in native_data["full"]:
        assert native.score_answer(sample.gold_answer, sample.gold_answer)
    validation = DatasetInspector.validate(
        str(path), calibration_size=1, screening_size=1, dev_size=3, seed=31,
    )
    assert validation.is_valid, validation.errors


class _Tokenizer:
    """Tiny deterministic whitespace tokenizer, no vocabulary download."""
    pad_token = "<pad>"
    eos_token = "<eos>"
    pad_token_id = 0
    eos_token_id = 1
    padding_side = "right"
    model_max_length = 4096

    def __init__(self):
        self.vocab = {self.pad_token: 0, self.eos_token: 1}
        self.reverse = {0: self.pad_token, 1: self.eos_token}

    def encode(self, text, **kwargs):
        values = []
        for word in text.split():
            if word not in self.vocab:
                value = len(self.vocab)
                self.vocab[word] = value
                self.reverse[value] = word
            values.append(self.vocab[word])
        return values

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(self.reverse[int(i)] for i in ids if not skip_special_tokens or int(i) > 1)

    def __call__(self, prompts, **kwargs):
        import torch
        from transformers import BatchEncoding
        if isinstance(prompts, str):
            prompts = [prompts]
        encoded = [self.encode(p) for p in prompts]
        width = max(map(len, encoded))
        rows = [
            ([0] * (width - len(row)) + row if self.padding_side == "left"
             else row + [0] * (width - len(row)))
            for row in encoded
        ]
        input_ids = torch.tensor(rows, dtype=torch.long)
        return BatchEncoding({"input_ids": input_ids, "attention_mask": (input_ids != 0).long()})


class _SyntheticGenerator:
    def __init__(self, tokenizer, respond):
        self.tokenizer = tokenizer
        self.respond = respond
        self.calls = 0

    def eval(self):
        return self

    def generate(self, input_ids, attention_mask, **kwargs):
        import torch
        self.calls += 1
        assert not kwargs["do_sample"]
        rows = [self.tokenizer.encode(self.respond(self.tokenizer.decode(row))) for row in input_ids]
        width = max(map(len, rows))
        result = torch.tensor([row + [0] * (width - len(row)) for row in rows], dtype=torch.long)
        return torch.cat((input_ids, result), dim=1)


def test_tool_native_evaluation_records_diagnostics_and_progress(tmp_path):
    path = tmp_path / "tool_data.json"
    rows = [{"question": f"Lookup {i}", "answer": {"name": "lookup", "arguments": {"id": i}}} for i in range(6)]
    path.write_text(json.dumps(rows), encoding="utf-8")
    bench = NativeBenchmark(BenchmarkSpec(
        name="tool-data", dataset={"source": "json", "path": str(path)},
        task={"type": "tool_call"}, scoring={"metric": "tool_call_accuracy"},
    ), batch_size=2)
    bench.load_data(calibration_size=1, screening_size=1, dev_size=4)
    tokenizer = _Tokenizer()
    def respond(prompt):
        index = int(prompt.split()[-1])
        return '{"name":"lookup","arguments":{"id":' + str(index if index % 2 == 0 else 99) + '}}'
    model = _SyntheticGenerator(tokenizer, respond)
    progress = []
    result = bench.evaluate(model, tokenizer, split_name="dev", device="cpu", progress_callback=progress.append)
    assert result.total == 4
    assert result.correct == sum(int(s.question.split()[-1]) % 2 == 0 for s in bench.data_splits["dev"])
    assert len(result.records) == 4 and model.calls == 2
    assert len(progress) == 4
    for record in result.records:
        detail = record["tool_call_score"]
        assert detail["correct"] == record["is_correct"]
        if not record["is_correct"]:
            assert detail["issues"][0]["code"] == "argument_value"


def test_long_context_real_generation_and_recall_grid():
    import re
    from prunequest.benchmarks.long_context import LongContextRetrievalBenchmark
    bench = LongContextRetrievalBenchmark(
        seed=41, max_new_tokens=4, batch_size=2, context_lengths=(24, 48), depth_percentages=(0, 50, 100),
    )
    datasets = bench.load_data(calibration_size=1, screening_size=1, dev_size=6, smoke_size=1)
    for sample in datasets["dev"]:
        context = sample.question.split("\n\n")[1].split()
        meta = sample.metadata
        assert len(context) == meta["context_words"]
        assert context[meta["needle_start_word"]] == "Record"
        assert context.count(sample.gold_answer + ".") == 1
        assert context[meta["needle_start_word"] + 4] == sample.gold_answer + "."
        assert meta["needle_start_word"] == ((len(context) - meta["needle_words"]) * meta["depth_percent"] + 50) // 100
    tokenizer = _Tokenizer()
    def respond(prompt):
        key = re.search(r"What code does record (K[0-9a-f]+) contain\?", prompt).group(1)
        answer = re.search(rf"Record {key} contains code (V[0-9a-f]+)\.", prompt).group(1)
        # Deliberate long-context loss in the toy model, so the matrix
        # distinguishes genuine successes and failures, not only a happy path.
        return answer if len(prompt.split()) < 50 else "WRONG"
    model = _SyntheticGenerator(tokenizer, respond)
    progress = []
    result = bench.evaluate(model, tokenizer, split_name="dev", device="cpu", progress_callback=progress.append)
    assert result.total == 6 and result.correct == 3 and result.accuracy == 0.5
    assert len(progress) == 6 and model.calls == 3
    matrix = bench.recall_matrix(result.records)
    for depth in (0, 50, 100):
        assert matrix[24][depth]["recall"] == 1.0
        assert matrix[48][depth]["recall"] == 0.0
        assert matrix[24][depth]["samples"] == matrix[48][depth]["samples"] == 1
        assert result.metrics[f"recall_words_24_depth_{depth}"] == 1.0
        assert result.metrics[f"recall_words_48_depth_{depth}"] == 0.0
        assert matrix[24][depth]["min_prompt_tokens"] < matrix[48][depth]["min_prompt_tokens"]
    partial = bench.evaluate(model, tokenizer, split_name="dev", max_samples=1, device="cpu")
    partial_grid = bench.recall_matrix(partial.records)
    assert sum(cell["recall"] is None for row in partial_grid.values() for cell in row.values()) == 5
    empty = bench.evaluate(model, tokenizer, split_name="dev", max_samples=0, device="cpu")
    assert empty.total == 0 and empty.metrics == {}


def test_long_context_split_resize_and_configuration_guards():
    from prunequest.benchmarks.long_context import LongContextRetrievalBenchmark
    for options in [
        {"context_lengths": [1]},
        {"context_lengths": [16, 16]},
        {"context_lengths": None},
        {"depth_percentages": [False]},
        {"depth_percentages": [101]},
        {"test_samples_per_cell": 0},
        {"context_lengths": list(range(16, 100)), "depth_percentages": [0, 10, 20, 30]},
    ]:
        with pytest.raises(BenchmarkError):
            LongContextRetrievalBenchmark(**options)
    bench = LongContextRetrievalBenchmark(context_lengths=(16, 32), depth_percentages=(0, 100))
    a = bench.load_data(calibration_size=1, screening_size=1, dev_size=4)
    b = bench.load_data(calibration_size=3, screening_size=2, dev_size=4)
    assert a["dev"] == b["dev"] and a["test"] == b["test"]
    assert a["calibration"] == b["calibration"][:1]
    assert set(s.gold_answer for s in b["calibration"]).isdisjoint(s.gold_answer for s in b["dev"])
    c = LongContextRetrievalBenchmark(seed=43, context_lengths=(16, 32), depth_percentages=(0, 100))
    assert c.load_data(calibration_size=1, screening_size=1, dev_size=4)["dev"] != a["dev"]
    big = LongContextRetrievalBenchmark(context_lengths=(131072,), depth_percentages=(50,))
    with pytest.raises(BenchmarkError, match="word budget"):
        big.load_data(calibration_size=100, screening_size=100, dev_size=100)
    tokenizer = _Tokenizer()
    tokenizer.model_max_length = 20
    model = _SyntheticGenerator(tokenizer, lambda _: "bad")
    with pytest.raises(BenchmarkError, match="context limit"):
        bench.evaluate(model, tokenizer, split_name="dev", device="cpu")
    assert model.calls == 0


@pytest.mark.parametrize("source", ["json", "jsonl"])
def test_structured_file_precision_duplicate_keys_and_partition_alignment(tmp_path, source):
    from prunequest.datasets import DatasetInspector, DatasetPartitioner, DatasetSourceResolver
    path = tmp_path / f"exact.{source}"
    # A decimal literal that ordinary binary-float parsing rounds down.
    rows = [
        '{"id":"a","question":"Lookup A","answer":{"name":"lookup","arguments":{"id":9007199254740993.0}}}',
        '{"id":"b","question":" Lookup A ","answer":{"name":"lookup","arguments":{"id":3}}}',
        '{"id":"c","question":"Lookup C","answer":{"name":"lookup","arguments":{"id":4}}}',
        '{"id":"d","question":"Lookup D","answer":{"name":"lookup","arguments":{"id":5}}}',
        '{"id":"e","question":"Lookup E","answer":{"name":"lookup","arguments":{"id":6}}}',
    ]
    def write(lines):
        path.write_text("\n".join(lines) if source == "jsonl" else "[" + ",".join(lines) + "]", encoding="utf-8")
    def native():
        return NativeBenchmark(BenchmarkSpec(
            name="exact-tools", dataset={"source": source, "path": str(path)},
            task={"type": "tool_call"}, scoring={"metric": "tool_call_accuracy"},
        ), seed=17)
    write(rows)
    bench = native()
    partitions = bench.load_data(calibration_size=1, screening_size=1, dev_size=2)
    assert len(partitions["full"]) == 4
    a = next(sample for sample in partitions["full"] if sample.id == "a")
    assert "9007199254740993.0" in a.gold_answer
    assert bench.score_answer('{"name":"lookup","arguments":{"id":9007199254740993}}', a.gold_answer)
    assert not bench.score_answer('{"name":"lookup","arguments":{"id":9007199254740992}}', a.gold_answer)
    assert DatasetInspector.inspect(str(path)).task_type == "tool_call"
    resolved = DatasetSourceResolver.resolve(str(path))
    precise_rows, _, _ = DatasetSourceResolver.read_preview_records(resolved, preserve_json_numbers=True)
    split, _ = DatasetPartitioner.partition_records(
        resolved, precise_rows, "question", "answer", task_type="tool_call",
        scorer="tool_call_accuracy", calibration_size=1, screening_size=1, dev_size=2, seed=17,
    )
    for role in ("calibration", "screening", "dev"):
        assert [s.id for s in split[role]] == [s.id for s in partitions[role]]
        assert [s.gold_answer for s in split[role]] == [s.gold_answer for s in partitions[role]]

    # Duplicate keys fail before decoding or reference validation.
    write([rows[0].replace('"id":9007199254740993.0', '"id":1,"id":9007199254740993.0')] + rows[1:])
    with pytest.raises(BenchmarkError, match="duplicate keys"):
        native().load_data(calibration_size=1, screening_size=1, dev_size=2)
    assert not DatasetInspector.validate(
        str(path), calibration_size=1, screening_size=1, dev_size=2,
    ).is_valid

    # Different prompts with same ID cannot be split across partitions.
    write(rows[:-1] + [rows[-1].replace('"id":"e"', '"id":"a"')])
    with pytest.raises(BenchmarkError, match="duplicate sample IDs"):
        native().load_data(calibration_size=1, screening_size=1, dev_size=2)
    assert not DatasetInspector.validate(
        str(path), calibration_size=1, screening_size=1, dev_size=2,
    ).is_valid


def test_malformed_tool_annotation_is_detected_not_generic(tmp_path):
    from prunequest.datasets import DatasetInspector
    path = tmp_path / "mixed-malformed.jsonl"
    rows = [
        {"question": "First", "answer": {"name": "lookup", "arguments": {"id": 3}}},
        {"question": "Second", "answer": {"name": "lookup", "arguments": "broken json"}},
        {"question": "Third", "answer": []},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert DatasetInspector.inspect(str(path)).task_type == "tool_call"
    report = DatasetInspector.validate(
        str(path), calibration_size=0, screening_size=0, dev_size=2,
    )
    assert report.scorer == "tool_call_accuracy"
    assert not report.is_valid


def test_reference_schemas_never_evaluate_mismatching_model_values():
    from prunequest.benchmarks.tool_calls import score_tool_calls
    gold = {
        "calls": [{"name": "f", "arguments": {"n": 1, "text": "a", "recursive": 0}}],
        "schemas": {"f": {
            "type": "object",
            "properties": {
                "n": {"type": "number", "multipleOf": 0.1},
                "text": {"type": "string", "pattern": "^(a+)+$"},
                "recursive": {"anyOf": [{"const": 0}, {"$ref": "#/$defs/rec"}]},
            },
            "$defs": {"rec": {"$ref": "#/$defs/rec"}},
        }},
    }
    # Gold is valid, but each prediction would be a problematic path if run
    # through arbitrary schema regexes, recursion, or Decimal remainder.
    gold_text = json.dumps(gold)
    score = score_tool_calls('{"name":"f","arguments":{"n":1e1000,"text":"' + "a" * 200 + '!","recursive":1}}', gold_text)
    assert not score.correct
    assert {issue.code.value for issue in score.issues} == {"argument_value"}
    assert score_tool_calls('{"name":"f","arguments":{"n":1.0,"text":"a","recursive":0}}', gold_text).correct

    # Explicit supported top-level dialect is safe; nested dialect switches
    # would bypass the exact number type/validator and are rejected.
    gold["schemas"]["f"]["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    assert score_tool_calls('{"name":"f","arguments":{"n":1,"text":"a","recursive":0}}', json.dumps(gold)).correct
    gold["schemas"]["f"]["properties"]["n"]["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    with pytest.raises(BenchmarkError, match="Invalid tool-call reference"):
        score_tool_calls("[]", json.dumps(gold))


def test_reference_schema_exact_multiple_of_for_extreme_decimal():
    from prunequest.benchmarks.tool_calls import score_tool_calls
    gold = '{"calls":[{"name":"f","arguments":{"n":1e100}}],"schemas":{"f":{"type":"object","properties":{"n":{"type":"number","multipleOf":0.1}}}}}'
    assert score_tool_calls('{"name":"f","arguments":{"n":1e100}}', gold).correct
    assert not score_tool_calls('{"name":"f","arguments":{"n":1e101}}', gold).correct


def test_local_schema_refs_cannot_point_into_unchecked_example_resources():
    from prunequest.benchmarks.tool_calls import score_tool_calls
    gold = {
        "calls": [{"name": "f", "arguments": {"id": 1}}],
        "schemas": {"f": {
            "type": "object",
            "examples": [{"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "integer"}],
            "properties": {"id": {"$ref": "#/examples/0"}},
        }},
    }
    with pytest.raises(BenchmarkError, match="Invalid tool-call reference"):
        score_tool_calls('{"name":"f","arguments":{"id":1.0}}', json.dumps(gold))
