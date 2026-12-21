"""Verify checkpoint metadata with a tiny locally generated CPU checkpoint."""

from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from prunequest.flap.export.exporter import CheckpointExporter
from prunequest.flap.export.validator import CheckpointValidator


@pytest.fixture(scope="module")
def exported_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    config = GPT2Config(
        vocab_size=3,
        n_positions=16,
        n_embd=8,
        n_layer=1,
        n_head=1,
        bos_token_id=None,
        eos_token_id=None,
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab={"one": 0, "two": 1, "<unk>": 2}, unk_token="<unk>")),
    )
    return Path(
        CheckpointExporter.export(
            GPT2LMHeadModel(config),
            tokenizer,
            str(tmp_path_factory.mktemp("flap-export")),
            "tiny",
            {"fixture": "synthetic"},
        )
    )


def test_validate_exported_checkpoint(exported_checkpoint: Path) -> None:
    ok, detail = CheckpointValidator.validate(str(exported_checkpoint), prompt="one", max_new_tokens=1)

    assert ok, detail


@pytest.mark.parametrize("filename", ["provenance.json", "prunequest_metadata.json"])
def test_validate_rejects_malformed_export_metadata(exported_checkpoint: Path, filename: str) -> None:
    metadata = exported_checkpoint / filename
    valid_json = metadata.read_text(encoding="utf-8")
    try:
        metadata.write_text("{", encoding="utf-8")
        ok, detail = CheckpointValidator.validate(str(exported_checkpoint), prompt="one", max_new_tokens=1)
    finally:
        metadata.write_text(valid_json, encoding="utf-8")

    assert not ok
    assert "Expecting property name" in detail
