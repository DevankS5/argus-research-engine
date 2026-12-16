import pytest
from pydantic import BaseModel

from argus.core.errors import StructuredOutputError
from argus.llm.structured import extract_json, parse_model


class Point(BaseModel):
    x: int
    y: int


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"x": 1, "y": 2}', {"x": 1, "y": 2}),
        ('Sure! Here you go:\n```json\n{"x": 1, "y": 2}\n```', {"x": 1, "y": 2}),
        ('{"x": 1, "y": 2} and some trailing words {"z": 3}', {"x": 1, "y": 2}),
        (
            '{"msg": "braces } inside { strings", "n": [1, {"a": 2}]}',
            {"msg": "braces } inside { strings", "n": [1, {"a": 2}]},
        ),
        ('[{"x": 1}]', [{"x": 1}]),
        ('{"quote": "she said \\"hi\\""}', {"quote": 'she said "hi"'}),
    ],
)
def test_extract_json_handles_wrapping(text: str, expected: object) -> None:
    assert extract_json(text) == expected


@pytest.mark.parametrize("text", ["no json here", '{"x": 1', '{"x": 1,}'])
def test_extract_json_rejects_bad_input(text: str) -> None:
    with pytest.raises(StructuredOutputError):
        extract_json(text)


def test_parse_model_validates_schema() -> None:
    assert parse_model('{"x": 3, "y": 4}', Point) == Point(x=3, y=4)
    with pytest.raises(StructuredOutputError, match="does not match Point"):
        parse_model('{"x": "nope"}', Point)
