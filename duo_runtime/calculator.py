"""Restricted arithmetic evaluator. Never evaluates arbitrary Python code."""

from __future__ import annotations

import ast
import math
import operator
from typing import Callable


MAX_EXPRESSION_LENGTH = 200
MAX_ABS_RESULT = 10**15
MAX_EXPONENT = 12

_BINARY_OPERATORS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class CalculationError(ValueError):
    """Raised when an expression is invalid or outside the safe limits."""


def calculate(expression: str) -> int | float:
    """Evaluate a small arithmetic grammar without eval/exec or name access."""
    if not isinstance(expression, str) or not expression.strip():
        raise CalculationError("Enter an arithmetic expression.")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise CalculationError("Expression is too long.")

    try:
        tree = ast.parse(expression, mode="eval")
        value = _evaluate(tree.body)
    except (SyntaxError, ZeroDivisionError, OverflowError, TypeError) as exc:
        raise CalculationError("That arithmetic expression is not valid.") from exc

    if not math.isfinite(value) or abs(value) > MAX_ABS_RESULT:
        raise CalculationError("The result is outside the supported numeric range.")
    if value.is_integer():
        return int(value)
    return value


def _evaluate(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
        value = float(node.value)
        if not math.isfinite(value) or abs(value) > MAX_ABS_RESULT:
            raise CalculationError("Number is outside the supported range.")
        return value

    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate(node.operand))

    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise CalculationError("Exponent is outside the supported range.")
        result = _BINARY_OPERATORS[type(node.op)](left, right)
        if not math.isfinite(result) or abs(result) > MAX_ABS_RESULT:
            raise CalculationError("Intermediate result is outside the supported range.")
        return result

    raise CalculationError("Only basic arithmetic operators and numbers are allowed.")
