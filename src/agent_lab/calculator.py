import ast
import math
import operator
from typing import Annotated

from langchain_core.tools import ToolException, tool
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

# A short expression can still ask for a number that takes all memory to build,
# such as 9 ** 9 ** 9, so every step is limited to 100 digits or so.
MAX_EXPONENT_OF_TEN = 100
MAX_VALUE = 10**MAX_EXPONENT_OF_TEN

TOO_LARGE = "The result is too large to calculate."
UNSUPPORTED = "Only numbers, brackets and + - * / ** are supported."


def _power(base: int | float, exponent: int | float) -> int | float:
    # Estimate the size first: checking afterwards would be too late, because
    # computing the number is the expensive part.
    if base != 0 and exponent * math.log10(abs(base)) > MAX_EXPONENT_OF_TEN:
        raise ToolException(TOO_LARGE)

    result = base**exponent
    if isinstance(result, complex):
        raise ToolException("The result is not a real number.")
    return result


# An allowlist, so syntax nobody thought about is rejected by default.
BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: _power,
}
UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _evaluate(node: ast.expr) -> int | float:
    match node:
        # Compare exact types because Python counts True as an int.
        case ast.Constant(value=value) if type(value) in (int, float):
            result = value
        case ast.BinOp(left=left, op=op, right=right) if type(op) in BINARY_OPERATORS:
            result = BINARY_OPERATORS[type(op)](_evaluate(left), _evaluate(right))
        case ast.UnaryOp(op=op, operand=operand) if type(op) in UNARY_OPERATORS:
            result = UNARY_OPERATORS[type(op)](_evaluate(operand))
        case _:
            raise ToolException(UNSUPPORTED)

    if abs(result) > MAX_VALUE:
        raise ToolException(TOO_LARGE)
    return result


class CalculatorArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expression: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
    ] = Field(description="Arithmetic using numbers, brackets and + - * / **.")


@tool(args_schema=CalculatorArgs)
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression."""
    try:
        # Parsing only builds a syntax tree. Nothing in the expression is run.
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError) as error:
        raise ToolException("That is not a valid expression.") from error

    try:
        return str(_evaluate(tree.body))
    except ZeroDivisionError as error:
        raise ToolException("Cannot divide by zero.") from error
