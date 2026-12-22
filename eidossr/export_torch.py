# Modified from PySR for EidosSR.
# Fork of https://github.com/patrick-kidger/sympytorch

import collections as co
import functools as ft

import numpy as np  # noqa: F401
import sympy  # type: ignore
from sympy.codegen.cfunctions import log1p, log2, log10
from sympy.functions.elementary.piecewise import ExprCondPair

from .export_sympy import RoundEven, _Quotient, _RealPower


def _reduce(fn):
    def fn_(*args):
        return ft.reduce(fn, args)

    return fn_


torch_initialized = False
torch = None
SingleSymPyModule = None


def _real_power(base, exponent):
    result = torch.pow(base, exponent)
    if result.is_complex():
        return result
    integer = torch.isfinite(exponent) & (exponent == torch.floor(exponent))
    invalid = ((base == 0) & (exponent < 0)) | ((base < 0) & ~integer)
    return torch.where(invalid, torch.nan, result)


def _restricted_power(base, exponent):
    if not base.is_floating_point():
        base = base.to(dtype=exponent.dtype)
    exponent = exponent.to(dtype=base.dtype, device=base.device)
    valid = torch.isfinite(base) & (
        ((exponent == torch.floor(exponent)) | (base >= 0))
        & ~((base == 0) & (exponent < 0))
    )
    value = torch.pow(base, exponent)
    return torch.where(valid & torch.isfinite(value), value, torch.nan)


def _safe_log(fn, x, lower=0):
    if x.is_complex():
        return fn(x)
    return fn(torch.where(x > lower, x, torch.nan))


def _piecewise(*branches):
    result = torch.nan
    for value, condition in reversed(branches):
        result = value if condition is True else torch.where(condition, value, result)
    return result


def _initialize_torch():
    global torch_initialized
    global torch
    global SingleSymPyModule

    # Way to lazy load torch, only if this is called,
    # but still allow this module to be loaded in __init__
    if not torch_initialized:
        import torch as _torch

        torch = _torch

        _global_func_lookup = {
            sympy.Mul: _reduce(torch.mul),
            _Quotient: torch.div,
            sympy.Add: _reduce(torch.add),
            sympy.div: torch.div,
            sympy.Abs: torch.abs,
            sympy.sign: torch.sign,
            # Note: May raise error for ints.
            sympy.ceiling: torch.ceil,
            sympy.floor: torch.floor,
            RoundEven: torch.round,
            sympy.log: ft.partial(_safe_log, torch.log),
            log2: ft.partial(_safe_log, torch.log2),
            log10: ft.partial(_safe_log, torch.log10),
            log1p: ft.partial(_safe_log, torch.log1p, lower=-1),
            sympy.exp: torch.exp,
            sympy.sqrt: torch.sqrt,
            sympy.cos: torch.cos,
            sympy.acos: torch.acos,
            sympy.sin: torch.sin,
            sympy.asin: torch.asin,
            sympy.tan: torch.tan,
            sympy.atan: torch.atan,
            sympy.atan2: torch.atan2,
            # Note: May give NaN for complex results.
            sympy.cosh: torch.cosh,
            sympy.acosh: torch.acosh,
            sympy.sinh: torch.sinh,
            sympy.asinh: torch.asinh,
            sympy.tanh: torch.tanh,
            sympy.atanh: torch.atanh,
            sympy.Pow: torch.pow,
            _RealPower: _real_power,
            sympy.re: torch.real,
            sympy.im: torch.imag,
            sympy.arg: torch.angle,
            # Note: May raise error for ints and complexes
            sympy.erf: torch.erf,
            sympy.erfc: torch.erfc,
            sympy.loggamma: torch.lgamma,
            sympy.Eq: torch.eq,
            sympy.Ne: torch.ne,
            sympy.StrictGreaterThan: torch.gt,
            sympy.StrictLessThan: torch.lt,
            sympy.LessThan: torch.le,
            sympy.GreaterThan: torch.ge,
            sympy.And: _reduce(torch.logical_and),
            sympy.Or: _reduce(torch.logical_or),
            sympy.Not: torch.logical_not,
            sympy.Max: _reduce(torch.maximum),
            sympy.Min: _reduce(torch.minimum),
            sympy.Piecewise: _piecewise,
            ExprCondPair: lambda value, condition: (value, condition),
            type(sympy.true): lambda: True,
            sympy.Mod: torch.remainder,
            sympy.Heaviside: torch.heaviside,
            sympy.core.numbers.Half: (lambda: 0.5),
            sympy.core.numbers.One: (lambda: 1.0),
        }

        class _Node(torch.nn.Module):
            """Forked from https://github.com/patrick-kidger/sympytorch"""

            def __init__(
                self, *, expr, _memodict, _func_lookup, constant_dtype=None, **kwargs
            ):
                super().__init__(**kwargs)

                self._sympy_func = expr.func

                if issubclass(expr.func, sympy.Float):
                    self._value = torch.nn.Parameter(
                        torch.tensor(float(expr), dtype=constant_dtype)
                    )
                    self._torch_func = lambda: self._value
                    self._args = ()
                elif issubclass(expr.func, sympy.Rational):
                    # Includes Integer, since Integer is a subclass of Rational
                    self.register_buffer(
                        "_value", torch.tensor(float(expr), dtype=constant_dtype)
                    )
                    self._torch_func = lambda: self._value
                    self._args = ()
                elif issubclass(expr.func, sympy.UnevaluatedExpr):
                    if len(expr.args) != 1 or not issubclass(
                        expr.args[0].func, sympy.Float
                    ):
                        raise ValueError(
                            "UnevaluatedExpr should only be used to wrap floats."
                        )
                    self.register_buffer(
                        "_value",
                        torch.tensor(float(expr.args[0]), dtype=constant_dtype),
                    )
                    self._torch_func = lambda: self._value
                    self._args = ()
                elif issubclass(expr.func, sympy.NumberSymbol):
                    # Can get here from exp(1) or exact pi
                    self.register_buffer(
                        "_value", torch.tensor(float(expr), dtype=constant_dtype)
                    )
                    self._torch_func = lambda: self._value
                    self._args = ()
                elif issubclass(expr.func, sympy.Symbol):
                    self._name = expr.name
                    self._torch_func = lambda value: value
                    self._args = ((lambda memodict: memodict[expr.name]),)
                else:
                    try:
                        self._torch_func = _func_lookup[expr.func]
                    except KeyError:
                        raise KeyError(
                            f"Function {expr.func} was not found in Torch function mappings."
                            "Please add it to extra_torch_mappings in the format, e.g., "
                            "{sympy.sqrt: torch.sqrt}."
                        )
                    args = []
                    operands = expr.operands if isinstance(expr, _Quotient) else expr.args
                    if (
                        self._torch_func is torch.pow
                        and expr.func is sympy.Pow
                        and expr.exp == sympy.S.Half
                    ):
                        self._torch_func = torch.sqrt
                        operands = (expr.base,)
                    for arg in operands:
                        try:
                            arg_ = _memodict[arg]
                        except KeyError:
                            arg_ = type(self)(
                                expr=arg,
                                _memodict=_memodict,
                                _func_lookup=_func_lookup,
                                constant_dtype=constant_dtype,
                                **kwargs,
                            )
                            _memodict[arg] = arg_
                        args.append(arg_)
                    self._args = torch.nn.ModuleList(args)

            def forward(self, memodict):
                args = []
                for arg in self._args:
                    try:
                        arg_ = memodict[arg]
                    except KeyError:
                        arg_ = arg(memodict)
                        memodict[arg] = arg_
                    args.append(arg_)
                return self._torch_func(*args)

        class _SingleSymPyModule(torch.nn.Module):
            """Forked from https://github.com/patrick-kidger/sympytorch"""

            def __init__(
                self,
                expression,
                symbols_in,
                selection=None,
                extra_funcs=None,
                guarded_power=False,
                constant_dtype=None,
                **kwargs,
            ):
                super().__init__(**kwargs)

                if extra_funcs is None:
                    extra_funcs = {}
                elif sympy.Pow in extra_funcs:
                    extra_funcs = {_RealPower: extra_funcs[sympy.Pow], **extra_funcs}
                _func_lookup = co.ChainMap(extra_funcs, _global_func_lookup)
                if guarded_power:
                    _func_lookup = _func_lookup.new_child(
                        {sympy.Pow: _restricted_power, _RealPower: _restricted_power}
                    )

                _memodict = {}
                self._node = _Node(
                    expr=expression,
                    _memodict=_memodict,
                    _func_lookup=_func_lookup,
                    constant_dtype=constant_dtype,
                )
                self._expression_string = sympy.sstr(expression, order="none")
                self._selection = selection
                self.symbols_in = [str(symbol) for symbol in symbols_in]

            def __repr__(self):
                return f"{type(self).__name__}(expression={self._expression_string})"

            def forward(self, X):
                if self._selection is not None:
                    X = X[:, self._selection]
                symbols = {symbol: X[:, i] for i, symbol in enumerate(self.symbols_in)}
                return self._node(symbols)

        SingleSymPyModule = _SingleSymPyModule
        torch_initialized = True


def sympy2torch(
    expression,
    symbols_in,
    selection=None,
    extra_torch_mappings=None,
    *,
    guarded_power=False,
    precision=None,
):
    """Returns a module for a given sympy expression with trainable parameters;

    This function will assume the input to the module is a matrix X, where
        each column corresponds to each symbol you pass in `symbols_in`.
    """
    _initialize_torch()

    return SingleSymPyModule(
        expression,
        symbols_in,
        selection=selection,
        extra_funcs=extra_torch_mappings,
        guarded_power=guarded_power,
        constant_dtype=torch.float64
        if precision == 64
        else (torch.float32 if precision == 32 else None),
    )
