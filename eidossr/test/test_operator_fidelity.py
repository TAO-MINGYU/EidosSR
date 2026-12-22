import pickle

import numpy as np
import pandas as pd
import pytest
import sympy as sp

from eidossr import EidosRegressor
from eidossr.exponent_policy import build_exponent_policy
from eidossr.export import add_export_formats
from eidossr.export_sympy import eidossr2sympy


def _cases():
    x = np.array([-2.5, -1.5, -1, -0.5, -1e-18, 0, 1e-18, 0.5, 1, 1.5, 2.5])
    with np.errstate(all="ignore"):
        return x[:, None], {
            "round(x0)": np.rint(x),
            "atanh(x0)": np.arctanh(x),
            "atanh_clip(x0)": np.arctanh(np.mod(x + 1, 2) - 1),
            "log1p(x0)": np.where(x > -1, np.log1p(x), np.nan),
            "log1p(x0) / x0": np.where(x > -1, np.log1p(x) / x, np.nan),
            "exp(log(x0))": np.where(x > 0, x, np.nan),
            "exp(log1p(x0))": np.where(x > -1, 1 + x, np.nan),
            "exp(log2(x0))": np.where(x > 0, np.exp(np.log2(x)), np.nan),
            "exp(log10(x0))": np.where(x > 0, np.exp(np.log10(x)), np.nan),
            "square(sqrt(x0))": np.where(x >= 0, x, np.nan),
            "cbrt(x0)": np.cbrt(x),
            "max(x0, 0)": np.maximum(x, 0),
            "min(x0, 0)": np.minimum(x, 0),
            "cond(x0, log(x0))": np.where(x > 0, np.log(x), 0),
            "relu(log(x0))": np.where(x > 1, np.log(x), 0),
            "abs(x0^(-1))": np.where(x == 0, np.nan, np.abs(1 / x)),
            "1/(x0^(-1))": np.where(x == 0, np.nan, x),
            "x0 + (1e16 - 1e16)": x,
            "relu(x0)": np.maximum(x, 0),
            "greater_equal(x0, 0)": (x >= 0).astype(float),
            "less_equal(x0, 0)": (x <= 0).astype(float),
        }


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("engine", ["numpy", "jax", "torch"])
def test_native_operator_values_and_domains(engine, guarded):
    X, expected = _cases()
    _assert_exports(engine, guarded, X, expected)


@pytest.mark.parametrize("engine", ["numpy", "jax", "torch"])
def test_real_power_with_nonfinite_intermediates(engine):
    X = np.array([[-1.0], [-0.0], [0.0], [1.0], [2.0]])
    expected = {
        "(-1.0) ^ (1.0 / x0)": [-1, np.nan, np.nan, -1, np.nan],
        "(-0.5) ^ (1.0 / x0)": [-2, np.nan, np.nan, -0.5, np.nan],
        "(-1.0) ^ abs(1.0 / x0)": [-1, np.nan, np.nan, -1, np.nan],
        "(1.0 / x0) ^ 1.5": [np.nan, np.nan, np.inf, 1, 0.5**1.5],
        "(1.0 / x0) ^ (-1.5)": [np.nan, np.nan, 0, 1, 0.5**-1.5],
        "sqrt(1.0 / x0)": [np.nan, np.nan, np.inf, 1, np.sqrt(0.5)],
        "x0 + inv(0.0)": [np.inf] * 5,
        "x0 + sin(inv(0.0))": [np.nan] * 5,
    }
    _assert_exports(engine, False, X, expected)


def _assert_exports(engine, guarded, X, expected):
    if engine == "jax":
        jax = pytest.importorskip("jax")
        jax.config.update("jax_enable_x64", True)
    elif engine == "torch":
        torch = pytest.importorskip("torch")
    policy = None
    if guarded:
        policy = build_exponent_policy(
            "rational", None, None, operators={2: ["^"]}, precision=64
        )
    exports = add_export_formats(
        pd.DataFrame({"equation": list(expected)}),
        feature_names_in=["x0"],
        exponent_policy=policy,
        output_torch_format=engine == "torch",
        output_jax_format=engine == "jax",
    )
    for index, (source, target) in enumerate(expected.items()):
        row = exports.iloc[index]
        with np.errstate(all="ignore"):
            if engine == "numpy":
                result = pickle.loads(pickle.dumps(row.lambda_format))(X)
            elif engine == "jax":
                result = row.jax_format["callable"](
                    jax.numpy.asarray(X), row.jax_format["parameters"]
                )
            else:
                result = row.torch_format(torch.from_numpy(X)).detach().numpy()
        np.testing.assert_allclose(
            result, target, rtol=1e-6, atol=0, equal_nan=True, err_msg=source
        )


def test_round_even_halfway_and_adjacent_floats(tmp_path):
    points = np.arange(-32.5, 33, 0.5)
    x = np.concatenate([
        points, np.nextafter(points, np.inf), np.nextafter(points, -np.inf)
    ])
    pd.DataFrame({
        "Equation": ["round(x0)"], "Loss": [0.0], "Complexity": [2]
    }).to_csv(tmp_path / "hall_of_fame.csv", index=False)
    model = EidosRegressor.from_file(
        run_directory=tmp_path, n_features_in=1, unary_operators=["round"]
    )
    for restored in (model, pickle.loads(pickle.dumps(model))):
        np.testing.assert_array_equal(restored.predict(x[:, None]), np.rint(x))
    expr = eidossr2sympy("round(x0)", feature_names_in=["x0"])
    for point in points:
        assert int(expr.subs(sp.Symbol("x0"), point)) == round(point)


@pytest.mark.parametrize(
    "formula,values,expected",
    [
        ("div(log(x0),log(x0))", [-1, 0, 1, 2], [np.nan, np.nan, np.nan, 1]),
        ("plus(log(x0),neg(log(x0)))", [-1, 0, 1], [np.nan, np.nan, 0]),
        ("pow_abs(x0,0.5)", [-1, 0, 4], [np.nan, 0, 2]),
        ("pow(0,-1)", [-1, 0, 1], [np.nan, np.nan, np.nan]),
        ("inv(x0)", [0, 1], [np.inf, 1]),
        ("x0 ^ (-2)", [0, -2], [np.nan, 0.25]),
        ("gamma(x0)", [0.5, 172.5], [np.sqrt(np.pi), np.nan]),
        ("x0 + (-1.0)^0.5", [0, 2], [np.nan, np.nan]),
        ("x0 + pow(-1.0, 0.3)", [0, 2], [np.nan, np.nan]),
        ("x0 + pow(1.1, 12000.0)", [0, 2], [np.inf, np.inf]),
        ("x0 + inv(0.0)", [0, 2], [np.inf, np.inf]),
        ("x0 + sin(inv(0.0))", [0, 2], [np.nan, np.nan]),
    ],
)
def test_operator_aliases_preserve_invalid_intermediates(formula, values, expected):
    row = add_export_formats(
        pd.DataFrame({"equation": [formula]}), feature_names_in=["x0"]
    ).iloc[0]
    with np.errstate(all="ignore"):
        actual = row.lambda_format(np.array(values)[:, None])
    np.testing.assert_allclose(actual, expected, equal_nan=True)


@pytest.mark.parametrize("custom", [False, True])
def test_legacy_export_upgrade_respects_custom_formulas(tmp_path, custom):
    pd.DataFrame({
        "Complexity": [2], "Loss": [0.0], "Equation": ["round(x0)"]
    }).to_csv(tmp_path / "hall_of_fame.csv", index=False)
    model = EidosRegressor.from_file(
        run_directory=tmp_path,
        n_features_in=1,
        unary_operators=["round"],
        extra_sympy_mappings={"round": sp.sin if custom else lambda x: sp.ceiling(x - 0.5)},
    )
    with pytest.warns(UserWarning, match="extra_sympy_mappings"):
        state = model.__getstate__()
    state.pop("_numeric_export_version")
    restored = EidosRegressor.__new__(EidosRegressor)
    restored.__setstate__(pickle.loads(pickle.dumps(state)))
    x = np.array([-0.5, 0.5, 1.5, 2.5])
    np.testing.assert_allclose(
        restored.predict(x[:, None]), np.sin(x) if custom else np.rint(x)
    )


@pytest.mark.parametrize("formula", ["x0 / x1", "div(x0,x1)"])
def test_divide_does_not_materialize_reciprocal(formula):
    row = add_export_formats(
        pd.DataFrame({"equation": [formula]}), feature_names_in=["x0", "x1"]
    ).iloc[0]
    inputs = np.array([[1e-310, 1e-310], [-1e-310, 1e-310], [1.0, -0.0]])
    with np.errstate(all="ignore"):
        actual = pickle.loads(pickle.dumps(row.lambda_format))(inputs)
    np.testing.assert_array_equal(actual, [1.0, -1.0, -np.inf])


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("inv(sign(x0))", [-np.inf, np.inf]),
        ("inv(cbrt(x0))", [-np.inf, np.inf]),
        ("inv(min(x0,x1))", [-np.inf, -np.inf]),
        ("inv(max(x0,x1))", [np.inf, np.inf]),
        ("mod(x0, x0)", [np.nan, np.nan]),
        ("mod(x0, 0.0)", [np.nan, np.nan]),
        ("max(x0,min(x0,log(x1)))", [np.nan, np.nan]),
    ],
)
def test_signed_zero_and_nonfinite_intermediates(expression, expected):
    frame = pd.DataFrame({"equation": [expression]})
    row = add_export_formats(frame, feature_names_in=["x0", "x1"]).iloc[0]
    with np.errstate(all="ignore"):
        actual = row.lambda_format(np.array([[-0.0, 0.0], [0.0, -0.0]]))
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("engine", ["jax", "torch"])
@pytest.mark.parametrize("guarded", [False, True])
def test_explicit_power_mapping_and_constrained_priority(engine, guarded):
    options = {}
    if engine == "jax":
        jax = pytest.importorskip("jax")
        jax.config.update("jax_enable_x64", True)
        options.update(output_jax_format=True, extra_jax_mappings={sp.Pow: "jnp.add"})
    else:
        torch = pytest.importorskip("torch")
        options.update(output_torch_format=True, extra_torch_mappings={sp.Pow: torch.add})
    if guarded:
        options["exponent_policy"] = build_exponent_policy(
            "rational", None, None, operators={2: ["^"]}, precision=64
        )
    expressions = ["x0 ^ 2", "x0 ^ 0.5"]
    if not guarded:
        expressions.append("x0 ^ x1")
    rows = add_export_formats(
        pd.DataFrame({"equation": expressions}), feature_names_in=["x0", "x1"], **options
    )
    values = np.array([[4.0, 3.0]])
    for row, expected in zip(rows.itertuples(), [16, 2] if guarded else [6, 4.5, 7]):
        if engine == "jax":
            export = row.jax_format
            actual = export["callable"](jax.numpy.asarray(values), export["parameters"])
        else:
            actual = row.torch_format(torch.from_numpy(values)).detach().numpy()
        np.testing.assert_allclose(actual, [expected])
