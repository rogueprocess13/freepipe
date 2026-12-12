"""A tiny JSON-Schema-subset validator and JSON extraction from model text."""
from __future__ import annotations

import json
import re
from typing import Any, Optional


class ValidationError(ValueError):
    """Output did not match expectations. `str(err)` is safe to feed back to a model."""

    def __init__(self, message: str, path: str = "$"):
        super().__init__(f"{path}: {message}" if path else message)
        self.path = path
        self.detail = message


_TYPES = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
    "null": lambda v: v is None,
}


def validate(value: Any, schema: dict, path: str = "$") -> None:
    """Validate `value` against a schema subset; raise ValidationError on mismatch.

    Supported: type (name or list), enum, const, minimum, maximum, minLength,
    maxLength, minItems, maxItems, items, required, properties,
    additionalProperties (bool or schema).
    """
    t = schema.get("type")
    if t is not None:
        names = t if isinstance(t, list) else [t]
        if not any(_TYPES[n](value) for n in names):
            raise ValidationError(f"expected {' or '.join(names)}, got {_type_name(value)}", path)
    if "enum" in schema and value not in schema["enum"]:
        raise ValidationError(f"must be one of {schema['enum']}, got {value!r}", path)
    if "const" in schema and value != schema["const"]:
        raise ValidationError(f"must equal {schema['const']!r}", path)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise ValidationError(f"must be >= {schema['minimum']}, got {value}", path)
        if "maximum" in schema and value > schema["maximum"]:
            raise ValidationError(f"must be <= {schema['maximum']}, got {value}", path)
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise ValidationError(f"must have at least {schema['minLength']} characters", path)
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise ValidationError(f"must have at most {schema['maxLength']} characters", path)
    if isinstance(value, list):
        _validate_array(value, schema, path)
    if isinstance(value, dict):
        _validate_object(value, schema, path)


def _validate_array(value: list, schema: dict, path: str) -> None:
    if "minItems" in schema and len(value) < schema["minItems"]:
        raise ValidationError(f"must have at least {schema['minItems']} items, got {len(value)}", path)
    if "maxItems" in schema and len(value) > schema["maxItems"]:
        raise ValidationError(f"must have at most {schema['maxItems']} items, got {len(value)}", path)
    if "items" in schema:
        for i, item in enumerate(value):
            validate(item, schema["items"], f"{path}[{i}]")


def _validate_object(value: dict, schema: dict, path: str) -> None:
    for name in schema.get("required", []):
        if name not in value:
            raise ValidationError(f"missing required property '{name}'", path)
    props = schema.get("properties", {})
    for name, sub in props.items():
        if name in value:
            validate(value[name], sub, f"{path}.{name}")
    extra = schema.get("additionalProperties", True)
    for name in value:
        if name in props:
            continue
        if extra is False:
            raise ValidationError(f"unexpected property '{name}'", path)
        if isinstance(extra, dict):
            validate(value[name], extra, f"{path}.{name}")


def _type_name(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "boolean"
    return {int: "integer", float: "number", str: "string", list: "array", dict: "object"}.get(
        type(v), type(v).__name__)


_FENCE = re.compile(r"```(?:json|JSON)?\s*\n?(.*?)```", re.DOTALL)


def extract_json(text: str) -> Any:
    """Parse JSON out of model text.

    Tries the whole text, then fenced code blocks, then the first balanced
    {...} or [...] found by scanning. Raises ValidationError if none parses.
    """
    if not text or not text.strip():
        raise ValidationError("reply is empty", "")
    candidates = [text.strip()]
    candidates += [m.strip() for m in _FENCE.findall(text)]
    for cand in candidates:
        try:
            return json.loads(cand)
        except ValueError:
            continue
    for source in candidates:
        blob = _first_balanced(source)
        if blob is not None:
            try:
                return json.loads(blob)
            except ValueError:
                continue
    raise ValidationError("reply does not contain valid JSON", "")


def _first_balanced(text: str) -> Optional[str]:
    """Return the first balanced {...} or [...] substring, honouring string literals."""
    for start, ch in enumerate(text):
        if ch not in "{[":
            continue
        close = "}" if ch == "{" else "]"
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == ch:
                depth += 1
            elif c == close:
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
        # unbalanced from this start: try the next opener
    return None


def parse_and_validate(text: str, schema: Optional[dict] = None) -> Any:
    """extract_json + optional schema validation. Raises ValidationError."""
    value = extract_json(text)
    if schema is not None:
        validate(value, schema)
    return value
