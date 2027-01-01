"""Deterministic, data-only grading of JSON function/tool calls.

References are trusted dataset annotations. Generated text is parsed as JSON,
never evaluated as Python, executed, or sent to a tool.
"""

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum
from fractions import Fraction
import json
from typing import Any
from urllib.parse import unquote

from jsonschema import Draft202012Validator, ValidationError, validators
from referencing import Registry

from prunequest.exceptions import BenchmarkError


MAX_JSON_CHARS = 128 * 1024
MAX_JSON_DEPTH = 64
MAX_CALLS = 128


class ToolCallError(str, Enum):
    INVALID_JSON = "invalid_json"
    INVALID_CALL = "invalid_call"
    CALL_COUNT = "call_count"
    NAME_MISMATCH = "name_mismatch"
    MISSING_ARGUMENT = "missing_argument"
    UNEXPECTED_ARGUMENT = "unexpected_argument"
    ARGUMENT_TYPE = "argument_type"
    ARGUMENT_VALUE = "argument_value"


@dataclass(frozen=True)
class ToolCallIssue:
    code: ToolCallError
    call_index: int | None = None
    path: tuple[str | int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code.value, "call_index": self.call_index, "path": list(self.path)}


@dataclass(frozen=True)
class ToolCallScore:
    correct: bool
    expected_calls: int
    predicted_calls: int
    matched_calls: int
    issues: tuple[ToolCallIssue, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "correct": self.correct,
            "expected_calls": self.expected_calls,
            "predicted_calls": self.predicted_calls,
            "matched_calls": self.matched_calls,
            "issues": [issue.to_dict() for issue in self.issues],
        }


@dataclass(frozen=True)
class _Call:
    name: str
    arguments: dict[str, Any]


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _invalid_constant(value: str) -> Any:
    raise ValueError("nonfinite JSON constant")


def _decimal(value: str) -> Decimal:
    result = Decimal(value)
    # Bound extreme exponents that would make numeric schema operations costly.
    if not result.is_finite() or abs(result.adjusted()) > 1000 or len(result.as_tuple().digits) > 1001:
        raise ValueError("unsupported JSON numeric magnitude")
    return result


def _integer(value: str) -> int:
    if len(value.lstrip("-")) > 1001:
        raise ValueError("unsupported JSON integer magnitude")
    return int(value)


def load_tool_dataset_json(text: str) -> Any:
    """Parse tool dataset JSON without losing numeric precision or duplicate keys."""
    try:
        return json.loads(
            text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant, parse_float=_decimal, parse_int=_integer
        )
    except (ValueError, TypeError, InvalidOperation, RecursionError, OverflowError) as exc:
        raise BenchmarkError("Invalid tool-call dataset JSON (malformed or duplicate keys)") from exc


def _json_text(value: Any, depth: int = 0) -> str:
    """Serialize JSON-native values including exact Decimal numbers, not strings."""
    if depth > MAX_JSON_DEPTH:
        raise ValueError("JSON nesting limit exceeded")
    if isinstance(value, Decimal):
        if not value.is_finite() or abs(value.adjusted()) > 1000:
            raise ValueError("unsupported JSON numeric magnitude")
        return str(value)
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("JSON keys must be strings")
        return "{" + ",".join(
            json.dumps(key, ensure_ascii=False) + ":" + _json_text(value[key], depth + 1)
            for key in sorted(value)
        ) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_json_text(item, depth + 1) for item in value) + "]"
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _parse_json(value: str) -> Any:
    if not isinstance(value, str) or len(value) > MAX_JSON_CHARS:
        raise ValueError("JSON must be text within the size limit")
    parsed = json.loads(
        value, object_pairs_hook=_unique_object, parse_constant=_invalid_constant, parse_float=_decimal, parse_int=_integer
    )
    stack = [(parsed, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > MAX_JSON_DEPTH:
            raise ValueError("JSON nesting limit exceeded")
        if isinstance(node, dict):
            stack.extend((child, depth + 1) for child in node.values())
        elif isinstance(node, list):
            stack.extend((child, depth + 1) for child in node)
    return parsed


def _parse_call(raw: Any) -> _Call:
    if not isinstance(raw, dict):
        raise ValueError("call must be an object")
    if "function" in raw:
        if not set(raw) <= {"type", "id", "function"} or raw.get("type", "function") != "function":
            raise ValueError("invalid function-call wrapper")
        raw = raw["function"]
    if not isinstance(raw, dict) or set(raw) != {"name", "arguments"}:
        raise ValueError("call must contain exactly name and arguments")
    name, arguments = raw["name"], raw["arguments"]
    if not isinstance(name, str) or not name.strip() or name != name.strip():
        raise ValueError("call name must be nonempty text")
    if isinstance(arguments, str):
        arguments = _parse_json(arguments)
    if not isinstance(arguments, dict):
        raise ValueError("arguments must be a JSON object")
    return _Call(name, arguments)


def _parse_calls(raw: Any, *, reference: bool) -> tuple[list[_Call], dict[str, Any]]:
    schemas = {}
    if isinstance(raw, dict) and ("calls" in raw or "tool_calls" in raw):
        field = "calls" if "calls" in raw else "tool_calls"
        allowed = {field, "schemas"} if reference else {field}
        if not set(raw) <= allowed:
            raise ValueError("unexpected tool-call envelope fields")
        schemas = raw.get("schemas", {})
        raw = raw[field]
        if not isinstance(raw, list):
            raise ValueError("calls must be a list")
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list) or len(raw) > MAX_CALLS:
        raise ValueError("expected a tool call or a bounded array of calls")
    if not isinstance(schemas, dict):
        raise ValueError("schemas must map tool names to JSON Schema objects")
    return [_parse_call(call) for call in raw], schemas


def _is_number(_checker: Any, value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, Decimal))


def _is_integer(_checker: Any, value: Any) -> bool:
    return _is_number(_checker, value) and (
        isinstance(value, int) or value == value.to_integral_value()
    )


def _multiple_of(validator: Any, divisor: Any, instance: Any, schema: Any):
    if validator.is_type(instance, "number") and (Fraction(instance) / Fraction(divisor)).denominator != 1:
        yield ValidationError("number is not a multiple of schema divisor")


_ExactValidator = validators.extend(
    Draft202012Validator, validators={"multipleOf": _multiple_of},
    type_checker=Draft202012Validator.TYPE_CHECKER.redefine_many(
        {"number": _is_number, "integer": _is_integer}
    ),
)


def _schema_validators(schemas: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for name, schema in schemas.items():
        if not isinstance(name, str) or not isinstance(schema, dict):
            raise ValueError("schemas must map tool names to JSON Schema objects")
        # No remote resolution. Local fragment refs remain supported. An
        # explicit empty Registry also disables automatic network retrieval.
        schema = dict(schema)
        dialect = schema.pop("$schema", "https://json-schema.org/draft/2020-12/schema")
        if dialect != "https://json-schema.org/draft/2020-12/schema":
            raise ValueError("only JSON Schema Draft 2020-12 is supported")
        def pointer(parent: str, *parts: str) -> str:
            return parent + "".join("/" + part.replace("~", "~0").replace("/", "~1") for part in parts)

        locations: set[str] = set()
        references: list[str] = []
        stack = [(schema, "#")]
        while stack:
            node, location = stack.pop()
            if isinstance(node, bool):
                locations.add(location)
                continue
            if not isinstance(node, dict):
                continue
            locations.add(location)
            if "$schema" in node:
                raise ValueError("nested schema dialects are not supported")
            if location != "#" and "$id" in node:
                raise ValueError("nested schema resources are not supported")
            for keyword in ("$anchor", "$dynamicAnchor"):
                if isinstance(node.get(keyword), str):
                    locations.add("#" + node[keyword])
            for keyword in ("$ref", "$dynamicRef"):
                if keyword in node:
                    if not isinstance(node[keyword], str) or not node[keyword].startswith("#"):
                        raise ValueError("only local JSON Schema references are supported")
                    references.append(unquote(node[keyword]))
            for keyword in ("properties", "patternProperties", "$defs", "dependentSchemas"):
                children = node.get(keyword)
                if isinstance(children, dict):
                    stack.extend((child, pointer(location, keyword, name)) for name, child in children.items())
            for keyword in ("allOf", "anyOf", "oneOf", "prefixItems"):
                children = node.get(keyword)
                if isinstance(children, list):
                    stack.extend((child, pointer(location, keyword, str(index))) for index, child in enumerate(children))
            for keyword in (
                "additionalProperties", "unevaluatedProperties", "items", "unevaluatedItems",
                "contains", "propertyNames", "not", "if", "then", "else", "contentSchema",
            ):
                if keyword in node:
                    stack.append((node[keyword], pointer(location, keyword)))
        if any(reference not in locations for reference in references):
            raise ValueError("local references must target declared JSON Schema locations")
        _ExactValidator.check_schema(schema)
        result[name] = _ExactValidator(schema, registry=Registry())
    return result


def _reference(gold: str) -> tuple[list[_Call], dict[str, Any]]:
    try:
        calls, schemas = _parse_calls(_parse_json(gold), reference=True)
        validators_by_name = _schema_validators(schemas)
        for call in calls:
            validator = validators_by_name.get(call.name)
            if validator is not None and not validator.is_valid(call.arguments):
                raise ValueError("reference arguments violate their schema")
        return calls, validators_by_name
    except Exception as exc:
        # An invalid dataset target is not a model error. Fail the benchmark
        # instead of silently counting malformed references as model misses.
        raise BenchmarkError("Invalid tool-call reference or JSON Schema") from exc


def serialize_tool_reference(value: Any) -> str:
    """Preserve structured JSON/JSONL/Parquet targets rather than Python repr."""
    try:
        result = value if isinstance(value, str) else _json_text(value)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise BenchmarkError("Invalid structured tool-call reference") from exc
    _reference(result)
    return result


def looks_like_tool_call_reference(value: Any, *, allow_empty: bool = False) -> bool:
    """Recognize a tool-call shape, even if its arguments/schema are invalid."""
    if isinstance(value, str):
        try:
            value = _parse_json(value)
        except (ValueError, TypeError, InvalidOperation, RecursionError, OverflowError):
            # A truncated or otherwise malformed but clearly structured
            # annotation must fail tool validation, not silently become a
            # generic text task. Avoid interpreting unrelated free text.
            stripped = value.lstrip()
            return stripped.startswith(("{", "[")) and (
                ('"name"' in stripped and '"arguments"' in stripped)
                or '"tool_calls"' in stripped or '"calls"' in stripped
            )
    if isinstance(value, dict):
        if "calls" in value or "tool_calls" in value:
            return True
        function = value.get("function", value)
        return isinstance(function, dict) and {"name", "arguments"} <= function.keys()
    if isinstance(value, list):
        if not value:
            return allow_empty
        return any(looks_like_tool_call_reference(item) for item in value)
    return False


def _kind(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, Decimal)):
        return "number"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    if isinstance(value, str):
        return "string"
    return "null"


def _compare_arguments(
    expected: Any, predicted: Any, index: int, path: tuple[str | int, ...], issues: list[ToolCallIssue]
) -> None:
    if _kind(expected) != _kind(predicted):
        issues.append(ToolCallIssue(ToolCallError.ARGUMENT_TYPE, index, path))
    elif isinstance(expected, dict):
        for key in sorted(expected.keys() - predicted.keys()):
            issues.append(ToolCallIssue(ToolCallError.MISSING_ARGUMENT, index, path + (key,)))
        for key in sorted(predicted.keys() - expected.keys()):
            issues.append(ToolCallIssue(ToolCallError.UNEXPECTED_ARGUMENT, index, path + (key,)))
        for key in sorted(expected.keys() & predicted.keys()):
            _compare_arguments(expected[key], predicted[key], index, path + (key,), issues)
    elif isinstance(expected, list):
        if len(expected) != len(predicted):
            issues.append(ToolCallIssue(ToolCallError.ARGUMENT_VALUE, index, path))
        for offset, (want, got) in enumerate(zip(expected, predicted)):
            _compare_arguments(want, got, index, path + (offset,), issues)
    elif expected != predicted:
        issues.append(ToolCallIssue(ToolCallError.ARGUMENT_VALUE, index, path))


def score_tool_calls(prediction: str, gold: str) -> ToolCallScore:
    """Score ordered calls with exact names and typed, normalized JSON values.

    Object key order and JSON layout are ignored; numeric representations of
    the same number compare equal, but booleans, strings and numbers never do.
    Optional per-tool gold schemas are validated against the reference only. No predicted
    schema is accepted. Malformed predictions are typed failures, whereas
    malformed gold raises BenchmarkError.
    """
    expected, _ = _reference(gold)
    try:
        raw = _parse_json(prediction)
    except (ValueError, TypeError, InvalidOperation, RecursionError, OverflowError):
        return ToolCallScore(False, len(expected), 0, 0, (ToolCallIssue(ToolCallError.INVALID_JSON),))
    try:
        predicted, _ = _parse_calls(raw, reference=False)
    except (ValueError, TypeError, InvalidOperation, RecursionError, OverflowError):
        return ToolCallScore(False, len(expected), 0, 0, (ToolCallIssue(ToolCallError.INVALID_CALL),))

    issues: list[ToolCallIssue] = []
    if len(expected) != len(predicted):
        issues.append(ToolCallIssue(ToolCallError.CALL_COUNT))
    matched = 0
    for index, (want, got) in enumerate(zip(expected, predicted)):
        before = len(issues)
        if want.name != got.name:
            issues.append(ToolCallIssue(ToolCallError.NAME_MISMATCH, index))
        else:
            _compare_arguments(want.arguments, got.arguments, index, (), issues)
            # The reference was schema-validated. Typed equality to it
            # implies schema-valid arguments; a mismatch is already wrong.
            # Never run reference regexes or recursive validators over
            # model-generated text merely to add diagnostics.
        if len(issues) == before:
            matched += 1
    return ToolCallScore(not issues, len(expected), len(predicted), matched, tuple(issues))
