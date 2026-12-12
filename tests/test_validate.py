import unittest

from freepipe.validate import ValidationError, extract_json, parse_and_validate, validate

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["relevant", "score"],
          "properties": {"relevant": {"type": "boolean"},
                         "score": {"type": "integer", "minimum": 1, "maximum": 5},
                         "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
                         "kind": {"enum": ["a", "b"]}}}


class ValidateTests(unittest.TestCase):
    def test_valid(self):
        validate({"relevant": True, "score": 3, "tags": ["x"], "kind": "a"}, SCHEMA)

    def test_failures_have_paths(self):
        cases = [({"relevant": True}, "missing required property 'score'"),
                 ({"relevant": "yes", "score": 3}, "$.relevant"),
                 ({"relevant": True, "score": 9}, "<= 5"),
                 ({"relevant": True, "score": 0}, ">= 1"),
                 ({"relevant": True, "score": True}, "expected integer"),
                 ({"relevant": True, "score": 2, "extra": 1}, "unexpected property 'extra'"),
                 ({"relevant": True, "score": 2, "tags": [1]}, "$.tags[0]"),
                 ({"relevant": True, "score": 2, "tags": ["a", "b", "c"]}, "at most 2"),
                 ({"relevant": True, "score": 2, "kind": "z"}, "one of")]
        for value, needle in cases:
            with self.assertRaises(ValidationError) as cm:
                validate(value, SCHEMA)
            self.assertIn(needle, str(cm.exception))

    def test_type_list_and_strings(self):
        validate(None, {"type": ["string", "null"]})
        with self.assertRaises(ValidationError):
            validate("ab", {"type": "string", "minLength": 3})
        with self.assertRaises(ValidationError):
            validate(1.5, {"type": "integer"})
        validate(1.5, {"type": "number"})

    def test_additional_properties_schema(self):
        validate({"a": 1}, {"type": "object", "additionalProperties": {"type": "integer"}})
        with self.assertRaises(ValidationError):
            validate({"a": "x"}, {"type": "object", "additionalProperties": {"type": "integer"}})

    def test_extract_variants(self):
        self.assertEqual(extract_json('{"a": 1}'), {"a": 1})
        self.assertEqual(extract_json('Sure!\n```json\n{"a": 1}\n```\nDone'), {"a": 1})
        self.assertEqual(extract_json('Here: {"a": {"b": "}"}} trailing'), {"a": {"b": "}"}})
        self.assertEqual(extract_json("noise [1, 2, 3] more"), [1, 2, 3])
        self.assertEqual(extract_json('{broken {"ok": true}'), {"ok": True})

    def test_extract_failures(self):
        for text in ["", "   ", "no json here", "{unclosed"]:
            with self.assertRaises(ValidationError):
                extract_json(text)

    def test_parse_and_validate(self):
        self.assertEqual(parse_and_validate('{"relevant": false, "score": 1}', SCHEMA)["score"], 1)
        with self.assertRaises(ValidationError):
            parse_and_validate('{"relevant": false}', SCHEMA)


if __name__ == "__main__":
    unittest.main()
