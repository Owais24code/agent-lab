import pytest
from langchain_core.tools import ToolException
from pydantic import ValidationError

from agent_lab.calculator import calculator


def calculate(expression):
    return calculator.invoke({"expression": expression})


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("123 * 456", "56088"),
        ("2 + 3 * 4", "14"),
        ("(2 + 3) * 4", "20"),
        ("7 / 2", "3.5"),
        ("10 - 2 - 3", "5"),
        ("-3 + +5", "2"),
        ("2 ** 10", "1024"),
        ("2 ** -1", "0.5"),
        ("0 ** 2", "0"),
        ("1.5 * 2", "3.0"),
    ],
)
def test_arithmetic(expression, expected):
    assert calculate(expression) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').getcwd()",
        "().__class__.__base__.__subclasses__()",
        "open('.env')",
        "x",
        "'a' * 3",
        "[1, 2]",
        "True + 1",
        "2 if 1 else 3",
        "1 < 2",
        "2j * 2",
    ],
)
def test_anything_but_arithmetic_is_rejected(expression):
    with pytest.raises(ToolException, match="Only numbers"):
        calculate(expression)


@pytest.mark.parametrize(
    "expression",
    [
        "9 ** 9 ** 9",
        "10 ** 101",
        "0.1 ** -101",
        "10 ** 60 * 10 ** 60",
        "1e999",
        "9" * 150,
    ],
)
def test_huge_numbers_are_rejected(expression):
    with pytest.raises(ToolException, match="too large"):
        calculate(expression)


@pytest.mark.parametrize("expression", ["1 / 0", "0 ** -1"])
def test_division_by_zero_is_explained(expression):
    with pytest.raises(ToolException, match="divide by zero"):
        calculate(expression)


def test_root_of_negative_number_is_explained():
    with pytest.raises(ToolException, match="real number"):
        calculate("(-8) ** 0.5")


def test_malformed_expression_is_explained():
    with pytest.raises(ToolException, match="not a valid expression"):
        calculate("2 +")


@pytest.mark.parametrize(
    "args",
    [
        {"expression": " "},
        {"expression": "1+" * 100 + "1"},
        {"expression": "1", "mode": "python"},
    ],
)
def test_invalid_arguments_are_rejected(args):
    with pytest.raises(ValidationError):
        calculator.invoke(args)
