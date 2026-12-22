# Modified from PySR for EidosSR.
"""Define utilities to export to sympy"""

from __future__ import annotations

import ast
import keyword
import re
from collections.abc import Callable

import numpy as np
import sympy  # type: ignore
from sympy import sympify
from sympy.codegen.cfunctions import log1p, log2, log10

from .utils import ArrayLike


class RoundEven(sympy.Function):
    nargs = 1
    _imp_ = staticmethod(np.rint)

    @classmethod
    def eval(cls, value):
        if value.is_number and value.is_real and value.is_finite:
            return value.round()


def _cbrt(x, *, evaluate=False):
    return sympy.Mul(sympy.sign(x), sympy.cbrt(abs(x)), evaluate=evaluate)


class _RealPower(sympy.Pow):
    pass


class _Quotient(sympy.Mul):
    @property
    def operands(self):
        return self.args[0], self.args[1].base


def _power(x, y):
    kind = sympy.Pow if y.is_Integer and y.is_nonnegative else _RealPower
    return kind(x, y, evaluate=False)


def _add(x, y):
    return sympy.Add(x, y, evaluate=False)


def _mul(x, y):
    return sympy.Mul(x, y, evaluate=False)


def _neg(x):
    return -x if x.is_Number else _mul(sympy.S.NegativeOne, x)


def _inv(x):
    return sympy.Pow(x, -1, evaluate=False)


def _sub(x, y):
    return _add(x, _neg(y))


def _div(x, y):
    return _Quotient(x, _inv(y), evaluate=False)


sympy_mappings = {
    "div": _div,
    "inv": _inv,
    "mult": _mul,
    "sqrt": sympy.sqrt,
    "sqrt_abs": lambda x: sympy.sqrt(abs(x)),
    "cbrt": _cbrt,
    "square": lambda x: sympy.Pow(x, 2, evaluate=False),
    "cube": lambda x: sympy.Pow(x, 3, evaluate=False),
    "plus": _add,
    "sub": _sub,
    "neg": _neg,
    "pow": _power,
    "pow_abs": _power,
    "cos": sympy.cos,
    "sin": sympy.sin,
    "tan": sympy.tan,
    "cosh": sympy.cosh,
    "sinh": sympy.sinh,
    "tanh": sympy.tanh,
    "exp": sympy.exp,
    "acos": sympy.acos,
    "asin": sympy.asin,
    "atan": sympy.atan,
    "acosh": sympy.acosh,
    "acosh_abs": lambda x: sympy.acosh(abs(x) + 1),
    "asinh": sympy.asinh,
    "atanh": sympy.atanh,
    "atanh_clip": lambda x: sympy.atanh(sympy.Mod(x + 1, 2) - sympy.S(1)),
    "abs": lambda x: sympy.Abs(x, evaluate=False),
    "mod": lambda x, y: sympy.Mod(x, y, evaluate=False),
    "erf": sympy.erf,
    "erfc": sympy.erfc,
    "log": sympy.log,
    "log10": lambda x: log10(x, evaluate=False),
    "log2": lambda x: log2(x, evaluate=False),
    "log1p": lambda x: log1p(x, evaluate=False),
    "log_abs": lambda x: sympy.log(abs(x)),
    "log10_abs": lambda x: sympy.log(abs(x), 10),
    "log2_abs": lambda x: sympy.log(abs(x), 2),
    "log1p_abs": lambda x: log1p(abs(x), evaluate=False),
    "floor": sympy.floor,
    "ceil": sympy.ceiling,
    "sign": sympy.sign,
    "gamma": lambda x: sympy.gamma(x, evaluate=False),
    "round": lambda x: RoundEven(x, evaluate=False),
    "max": lambda *args: sympy.Max(*args, evaluate=False),
    "min": lambda *args: sympy.Min(*args, evaluate=False),
    "greater": lambda x, y: sympy.Piecewise((1.0, x > y), (0.0, True)),
    "less": lambda x, y: sympy.Piecewise((1.0, x < y), (0.0, True)),
    "greater_equal": lambda x, y: sympy.Piecewise((1.0, x >= y), (0.0, True)),
    "less_equal": lambda x, y: sympy.Piecewise((1.0, x <= y), (0.0, True)),
    "cond": lambda x, y: sympy.Piecewise((y, x > 0), (0, True)),
    "logical_or": lambda x, y: sympy.Piecewise((1.0, (x > 0) | (y > 0)), (0.0, True)),
    "logical_and": lambda x, y: sympy.Piecewise((1.0, (x > 0) & (y > 0)), (0.0, True)),
    "relu": lambda x: sympy.Piecewise((x, x > 0), (0, True)),
    "fma": lambda x, y, z: x * y + z,
    "muladd": lambda x, y, z: x * y + z,
    "clamp": lambda x, min_val, max_val: sympy.Piecewise(
        (min_val, x < min_val), (max_val, x > max_val), (x, True)
    ),
}


def create_sympy_symbols_map(
    feature_names_in: ArrayLike[str],
) -> dict[str, sympy.Symbol]:
    return {variable: sympy.Symbol(variable) for variable in feature_names_in}


def create_sympy_symbols(
    feature_names_in: ArrayLike[str],
) -> list[sympy.Symbol]:
    return [sympy.Symbol(variable) for variable in feature_names_in]


_BINARY = {ast.Add: _add, ast.Sub: _sub, ast.Mult: _mul, ast.Div: _div, ast.Pow: _power}


def _arithmetic_tree(text, mappings):
    source = text.replace("^", "**").strip()
    tree = ast.parse(source, mode="eval")

    def build(node):
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return _BINARY[type(node.op)](build(node.left), build(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return _neg(build(node.operand))
        if isinstance(node, ast.Name) and isinstance(mappings.get(node.id), sympy.Symbol):
            return mappings[node.id]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            fn = mappings.get(node.func.id)
            if callable(fn):
                args = [build(arg) for arg in node.args]
                if fn is sympy_mappings.get(node.func.id) and (
                    isinstance(fn, sympy.FunctionClass) or fn is sympy.sqrt
                ):
                    return fn(*args, evaluate=False)
                return sympify(fn(*args))
        return sympify(ast.get_source_segment(source, node), locals=mappings, evaluate=False)

    return build(tree.body)


def eidossr2sympy(
    equation: str | float,
    *,
    feature_names_in: ArrayLike[str] | None = None,
    extra_sympy_mappings: dict[str, Callable] | None = None,
):
    if feature_names_in is None:
        feature_names_in = []
    local_sympy_mappings = {
        **create_sympy_symbols_map(feature_names_in),
        **sympy_mappings,
        **(extra_sympy_mappings if extra_sympy_mappings is not None else {}),
    }
    if isinstance(equation, str):
        aliases = {}
        for i, name in enumerate(feature_names_in):
            if name.isidentifier() and not keyword.iskeyword(name):
                continue
            assert_valid_sympy_symbol(name)
            alias = f"_eidossr_column_{i}"
            while alias in local_sympy_mappings or alias in equation:
                alias += "_"
            aliases[name] = alias
            local_sympy_mappings[alias] = local_sympy_mappings[name]
        if aliases:
            equation = re.sub(r"\w+", lambda m: aliases.get(m[0], m[0]), equation)

    try:
        if isinstance(equation, str) and any(op in equation for op in "+-*/^"):
            return _arithmetic_tree(equation, local_sympy_mappings)
        return sympify(equation, locals=local_sympy_mappings, evaluate=False)
    except TypeError as e:
        if "got an unexpected keyword argument 'evaluate'" in str(e):
            return sympify(equation, locals=local_sympy_mappings)
        raise TypeError(f"Error processing equation '{equation}'") from e


def assert_valid_sympy_symbol(var_name: str) -> None:
    if not re.fullmatch(r"[a-zA-Z_₀-₉][a-zA-Z_0-9₀-₉]*", var_name):
        raise ValueError(
            f"Invalid variable name {var_name!r}. Start string names with a letter "
            "or underscore to distinguish features from numeric constants. "
            "For numeric DataFrame labels, use numbers instead of strings."
        )
    if var_name in sympy_mappings or var_name in sympy.__dict__:
        raise ValueError(f"Variable name {var_name} is already a function name.")
