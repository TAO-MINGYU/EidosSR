# Modified from PySR for EidosSR.
"""Code for exporting discovered expressions to numpy"""

from __future__ import annotations

import functools
import warnings

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sympy import S, Expr, Symbol, lambdify, sstr
from sympy.printing.numpy import SciPyPrinter

from ._sympy_pickle import _preserve_expression


def _restricted_power(base, exponent):
    base = np.asarray(base)
    if not np.issubdtype(base.dtype, np.floating):
        base = base.astype(float)
    exponent = np.asarray(exponent, dtype=base.dtype)
    valid = np.isfinite(base) & (
        ((exponent == np.floor(exponent)) | (base >= 0))
        & ~((base == 0) & (exponent < 0))
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        value = np.power(base, exponent)
    return np.where(valid & np.isfinite(value), value, np.nan)


def _safe_log(fn, x, lower=0):
    if np.iscomplexobj(x):
        return fn(x)
    x = np.asarray(x)
    return fn(np.where(x > lower, x, np.nan))


def _safe_gamma(x):
    from scipy.special import gamma

    result = gamma(x)
    return np.where(np.isinf(result), np.nan, result)


def _signed_extreme(fn, x, y):
    result = fn(x, y)
    if np.iscomplexobj(result):
        return result
    sx, sy = np.signbit(x), np.signbit(y)
    negative = (sx | sy) if fn is np.minimum else (sx & sy)
    return np.where((x == 0) & (y == 0), np.where(negative, -0.0, 0.0), result)


_NUMERIC_FUNCTIONS = {
    "RoundEven": np.rint,
    "gamma": _safe_gamma,
    "sign": lambda x: np.where(x == 0, x, np.sign(x)),
    "minimum": functools.partial(_signed_extreme, np.minimum),
    "maximum": functools.partial(_signed_extreme, np.maximum),
    "log": functools.partial(_safe_log, np.log),
    "log2": functools.partial(_safe_log, np.log2),
    "log10": functools.partial(_safe_log, np.log10),
    "log1p": functools.partial(_safe_log, np.log1p, lower=-1),
}


def _real_power(base, exponent):
    base = _evaluation_array(base)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        value = np.power(base, exponent)
    if np.iscomplexobj(value):
        return value
    integer = np.isfinite(exponent) & (exponent == np.floor(exponent))
    invalid = ((base == 0) & (exponent < 0)) | ((base < 0) & ~integer)
    return np.where(invalid, np.nan, value)


class _EquationPrinter(SciPyPrinter):
    def __init__(self, settings, symbols):
        super().__init__(settings)
        self.arguments = {symbol: f"_column_{i}" for i, symbol in enumerate(symbols)}

    def _print_Symbol(self, expr):
        if expr not in self.arguments:
            raise ValueError(f"Equation references unknown feature {expr}.")
        return self.arguments[expr]

    def _print__Quotient(self, expr):
        x, y = expr.operands
        return f"eidossr_divide({self._print(x)}, {self._print(y)})"

    def _print_Pow(self, expr, rational=False):
        if expr.exp == -1:
            return f"eidossr_divide(1, {self._print(expr.base)})"
        if expr.base.is_number and expr.exp != S.Half:
            return self._print__RealPower(expr)
        return super()._print_Pow(expr, rational=rational)

    def _print_Add(self, expr, order=None):
        return "(" + " + ".join(self._print(arg) for arg in expr.args) + ")"

    def _print_Mul(self, expr):
        return "(" + " * ".join(self._print(arg) for arg in expr.args) + ")"

    def _print__RealPower(self, expr):
        return f"eidossr_real_power({self._print(expr.base)}, {self._print(expr.exp)})"


class _RestrictedPowerPrinter(_EquationPrinter):
    def _print_Pow(self, expr):
        return (
            f"eidossr_restricted_power({self._print(expr.base)}, {self._print(expr.exp)})"
        )

    _print__RealPower = _print_Pow


def sympy2numpy(eqn, sympy_symbols, *, selection=None, guarded_power=False):
    return CallableEquation(
        eqn, sympy_symbols, selection=selection, guarded_power=guarded_power
    )


def _evaluation_array(values):
    array = np.asarray(values)
    return array.astype(np.result_type(array.dtype, np.float64), copy=False)


class CallableEquation:
    """Simple wrapper for numpy lambda functions built with sympy"""

    _sympy: Expr
    _sympy_symbols: list[Symbol]
    _selection: NDArray[np.bool_] | None

    def __init__(self, eqn, sympy_symbols, selection=None, guarded_power=False):
        self._sympy = eqn
        self._sympy_symbols = sympy_symbols
        self._selection = selection
        self._guarded_power = guarded_power

    def __repr__(self):
        return f"EidosFunction(X=>{sstr(self._sympy, order='none')})"

    def __getstate__(self):
        # lambdify creates a runtime function that ordinary pickle cannot save.
        # Old checkpoints have no cache; both old and new objects rebuild lazily.
        state = {
            key: value for key, value in self.__dict__.items() if key != "_lambda_cache"
        }
        state["_sympy"] = _preserve_expression(state["_sympy"])
        return state

    def __call__(self, X):
        expected_shape = (X.shape[0],)
        if isinstance(X, pd.DataFrame):
            return self._lambda(
                *(_evaluation_array(X[str(k)]) for k in self._sympy_symbols)
            ) * np.ones(expected_shape)

        if self._selection is not None and X.shape[1] != self._selection.sum():
            warnings.warn(
                "`X` should be of shape (n_samples, len(self._selection)). "
                "Automatically filtering `X` to selection. "
                "Note: Filtered `X` column order may not match column order in fit "
                "this may lead to incorrect predictions and other errors."
            )
            X = X[:, self._selection]

        return self._lambda(*_evaluation_array(X).T) * np.ones(expected_shape)

    @property
    def _lambda(self):
        guarded_power = getattr(self, "_guarded_power", False)
        key = (self._sympy, tuple(self._sympy_symbols), guarded_power)
        cached = getattr(self, "_lambda_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        functions = {
            **_NUMERIC_FUNCTIONS,
            "functools": functools,
            "eidossr_real_power": _real_power,
            "eidossr_divide": np.divide,
            "eidossr_restricted_power": _restricted_power,
        }
        printer_type = _RestrictedPowerPrinter if guarded_power else _EquationPrinter
        printer = printer_type(
            {
                "fully_qualified_modules": False,
                "allow_unknown_functions": True,
                "user_functions": {name: name for name in _NUMERIC_FUNCTIONS},
            },
            self._sympy_symbols,
        )
        compiled = lambdify(
            list(printer.arguments.values()),
            [self._sympy],
            modules=[functions, "scipy", "numpy"],
            docstring_limit=0,
            printer=printer,
        )

        def evaluate(*columns):
            return compiled(*columns)[0]

        self._lambda_cache = (key, evaluate)
        return evaluate
