"""Public prediction contracts shared by the optimized unlabeled path."""

import pickle
import warnings
from typing import ClassVar
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import sympy

from eidossr import EidosRegressor
from eidossr.export_numpy import sympy2numpy


def _model(selected=False):
    model = EidosRegressor(model_selection="accuracy")
    names = ["a", "c"] if selected else ["a", "b", "c"]
    symbols = list(sympy.symbols(" ".join(names), seq=True))
    model.feature_names_in_ = np.array(names)
    model.n_features_in_ = len(names)
    model.selection_mask_ = np.array([True, False, True]) if selected else None
    model.nout_ = 1
    model.equations_ = pd.DataFrame(
        {
            "complexity": [3],
            "loss": [0.1],
            "equation": [str(symbols[0] + 2 * symbols[1])],
            "lambda_format": [sympy2numpy(symbols[0] + 2 * symbols[1], symbols)],
        }
    )
    return model


@pytest.mark.parametrize(
    "dtype", [np.float32, np.float64, np.int64, np.bool_, object, np.complex128]
)
@pytest.mark.parametrize("selected", [False, True])
def test_unlabeled_prediction_preserves_numeric_contract(dtype, selected):
    X = np.arange(24).reshape(8, 3).astype(dtype)
    model = _model(selected)
    names = model.feature_names_in_.copy()
    before = X.copy()
    expected = X[:, 0] + 2 * X[:, 2 if selected else 1]
    if dtype is object:
        expected = expected.astype(float)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(2):
            np.testing.assert_allclose(model.predict(X), expected, rtol=2e-7, atol=2e-7)
    assert not caught
    np.testing.assert_array_equal(model.feature_names_in_, names)
    np.testing.assert_array_equal(X, before)


@pytest.mark.parametrize(
    "layout", ["F", "negative-stride", "slice", "read-only", "list"]
)
def test_unlabeled_prediction_accepts_existing_array_layouts(layout):
    X = np.arange(24.0).reshape(8, 3)
    if layout == "F":
        X = X.copy(order="F")
    elif layout == "negative-stride":
        X = X[::-1, ::-1]
    elif layout == "slice":
        X = np.vstack([X, X])[::2]
    elif layout == "read-only":
        X.setflags(write=False)
    expected = X[:, 0] + 2 * X[:, 1]
    np.testing.assert_array_equal(
        _model().predict(X.tolist() if layout == "list" else X), expected
    )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_unselected_nonfinite_columns_still_fail_validation(bad):
    X = np.ones((8, 3))
    X[0, 1] = bad
    with pytest.raises(ValueError):
        _model(selected=True).predict(X)


def test_already_selected_array_width_is_not_silently_reinterpreted():
    with pytest.raises(IndexError):
        _model(selected=True).predict(np.ones((8, 2)))


@pytest.mark.parametrize(
    "X",
    [
        np.ones(3),
        np.ones((2, 3, 1)),
        np.empty((0, 3)),
        np.empty((2, 0)),
        np.ones((2, 2)),
        np.ones((2, 4)),
    ],
)
def test_invalid_unlabeled_shapes_remain_invalid(X):
    with pytest.raises(ValueError):
        _model().predict(X)


class _MetadataFrame(pd.DataFrame):
    _metadata: ClassVar[list[str]] = ["scientific_metadata"]

    @property
    def _constructor(self):
        return _MetadataFrame


class _FixedFeatureReplay:
    def transform(self, X):
        return np.column_stack([X, X[:, 0] * X[:, 1]])


@pytest.mark.parametrize("subclass", [False, True])
@pytest.mark.parametrize("afe", [False, True])
def test_rangeindex_prediction_never_renames_caller_dataframe(subclass, afe):
    values = np.arange(24.0).reshape(8, 3)
    frame = _MetadataFrame(values) if subclass else pd.DataFrame(values)
    metadata = {"source": "caller"}
    if subclass:
        frame.scientific_metadata = metadata
    before = frame.copy(deep=True)
    model = _model()
    if afe:
        model.auto_feature_engineering = True
        model.feature_engineer_ = _FixedFeatureReplay()
        model.raw_feature_names_in_ = np.array(["a", "b", "c"])
        model.augmented_feature_names_ = np.array(["a", "b", "c", "d"])
        model.selection_mask_ = np.array([True, True, True, False])
    for _ in range(2):
        np.testing.assert_array_equal(
            model.predict(frame), values[:, 0] + 2 * values[:, 1]
        )
        pd.testing.assert_frame_equal(frame, before)
        if subclass:
            assert frame.scientific_metadata is metadata


def test_named_dataframe_selection_and_reordering_keep_existing_meaning():
    values = np.arange(24.0).reshape(8, 3)
    frame = pd.DataFrame(values, columns=["a", "b", "c"])
    before = frame.copy(deep=True)
    model = _model(selected=True)
    for X in (frame[["c", "b", "a"]], frame[["c", "a"]]):
        np.testing.assert_array_equal(model.predict(X), values[:, 0] + 2 * values[:, 2])
    pd.testing.assert_frame_equal(frame, before)


def test_live_frontier_selection_is_not_cached():
    model = _model()
    a, b, c = sympy.symbols("a b c")
    first = model.equations_.iloc[0].copy()
    alternative = first.copy()
    alternative["loss"] = 0.2
    alternative["lambda_format"] = sympy2numpy(c, [a, b, c])
    model.equations_ = pd.DataFrame([first, alternative], index=[7, 11])
    X = np.arange(24.0).reshape(8, 3)
    np.testing.assert_array_equal(model.predict(X), X[:, 0] + 2 * X[:, 1])
    model.equations_.loc[11, "loss"] = 0.01
    np.testing.assert_array_equal(model.predict(X), X[:, 2])


@pytest.mark.parametrize(
    "dtype,value",
    [
        (np.int8, 100),
        (np.uint8, 200),
        (np.int16, 300),
        (np.int32, 50000),
        (np.int64, 4_000_000_000),
        (np.float16, 300),
        (np.float32, 1e20),
        (np.complex64, 1e20 + 1e20j),
    ],
)
def test_equation_promotes_before_arithmetic(dtype, value):
    x = sympy.Symbol("x")
    equation = sympy2numpy(sympy.Mul(x, x, evaluate=False), [x])
    X = np.array([[value], [1]], dtype=dtype)
    expected = X[:, 0].astype(np.result_type(dtype, np.float64)) ** 2
    with np.errstate(over="raise", invalid="raise"):
        np.testing.assert_allclose(equation(X), expected)
        np.testing.assert_allclose(equation(pd.DataFrame(X, columns=["x"])), expected)


def test_integer_model_score_agrees_with_training_loss():
    model = _model()
    a, b, c = sympy.symbols("a b c")
    model.equations_.at[0, "lambda_format"] = sympy2numpy(a * a, [a, b, c])
    X = np.array([[100, 0, 0], [1, 0, 0], [-20, 0, 0]], dtype=np.int8)
    y = np.array([10000.0, 1.0, 400.0])
    assert model.score(X, y) == 1.0
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(model)).predict(X), y)


@pytest.mark.parametrize(
    "labels", [pd.RangeIndex(3), [30, 10, 20], [-7, 101, 4], [1.5, 3.5, 2.5]]
)
def test_numeric_columns_survive_fit_permutation_and_pickle(labels):
    values = np.arange(24.0).reshape(8, 3)
    frame = pd.DataFrame(values, columns=labels)
    model = EidosRegressor(temp_equation_file=True, model_selection="accuracy")
    with patch.object(model, "_run"):
        model.fit(frame, values[:, 0])
    names = list(sympy.symbols("x0:3"))
    model.equations_ = _model().equations_
    model.equations_.at[0, "lambda_format"] = sympy2numpy(names[0] + 2 * names[1], names)
    expected = values[:, 0] + 2 * values[:, 1]
    restored = pickle.loads(pickle.dumps(model))
    for X in (frame, frame.iloc[:, ::-1], frame.iloc[:, [1, 2, 0]]):
        before = X.copy()
        np.testing.assert_array_equal(restored.predict(X), expected)
        pd.testing.assert_frame_equal(X, before)
    np.testing.assert_array_equal(restored.predict(values), expected)
    with pytest.raises(ValueError, match="Missing numeric"):
        restored.predict(frame.iloc[:, 1:])
    with pytest.raises(ValueError, match="unique"):
        restored.predict(frame.iloc[:, [0, 0, 2]])


@pytest.mark.parametrize("afe", [False, True])
def test_numeric_labels_with_feature_selection(afe):
    model = _model(selected=True)
    model._numeric_columns_in_ = pd.Index([10, 30, 20])
    values = np.arange(24.0).reshape(8, 3)
    frame = pd.DataFrame(values, columns=model._numeric_columns_in_)
    if afe:
        model.auto_feature_engineering = True
        model.feature_engineer_ = _FixedFeatureReplay()
        model.raw_feature_names_in_ = np.array(["a", "b", "c"])
        model.augmented_feature_names_ = np.array(["a", "b", "c", "d"])
        model.selection_mask_ = np.array([True, False, True, False])
    else:
        frame = frame[[10, 20]]
    expected = values[:, 0] + 2 * values[:, 2]
    np.testing.assert_array_equal(model.predict(frame.iloc[:, ::-1]), expected)
    np.testing.assert_array_equal(model.predict(values), expected)


def test_legacy_rangeindex_is_aligned_by_position_label():
    model = _model()
    frame = pd.DataFrame(np.arange(24.0).reshape(8, 3))
    expected = model.predict(frame.to_numpy())
    for test_frame in (frame, frame.iloc[:, ::-1]):
        with pytest.warns(UserWarning, match="did not record.*ascending.*training order"):
            np.testing.assert_array_equal(model.predict(test_frame), expected)


@pytest.mark.parametrize("labels", [[True, False, 3], ["name", 0, 1], ["a b", 0, 1]])
def test_unsupported_labels_fail_before_fit_and_prediction(labels):
    frame = pd.DataFrame(np.arange(24.0).reshape(8, 3), columns=labels)
    model = EidosRegressor(temp_equation_file=True)
    with patch.object(model, "_run") as search:
        with pytest.raises(ValueError, match="column labels must be"):
            model.fit(frame, frame.iloc[:, 0])
        search.assert_not_called()
    with pytest.raises(ValueError, match="column labels must be"):
        _model().predict(frame)


def test_numeric_alignment_preserves_large_integer_identity_across_dtypes():
    labels = pd.Index([2**53, 2**53 + 1, 3])
    model = _model()
    model._numeric_columns_in_ = labels
    frame = pd.DataFrame(np.arange(24.0).reshape(8, 3), columns=labels)
    np.testing.assert_array_equal(model.predict(frame.iloc[:, ::-1]), model.predict(frame.to_numpy()))
    rounded = frame.set_axis([float(2**53), 4.0, 3.0], axis="columns")
    with pytest.raises(ValueError, match=str(2**53 + 1)):
        model.predict(rounded)


def test_object_index_numpy_scalars_cannot_alias_adjacent_large_integers():
    expected = np.int64(2**53 + 1)
    model = _model()
    model._numeric_columns_in_ = pd.Index([expected, 2, 3], dtype=object)
    other = pd.Index([np.float64(2**53), 2, 3], dtype=object)
    frame = pd.DataFrame(np.arange(24.0).reshape(8, 3), columns=other)
    with pytest.raises(ValueError, match=str(expected)):
        model.predict(frame)
    with pytest.raises(ValueError, match="differs from the saved column schema"):
        model._restore_checkpoint_columns(other, None)


def test_missing_named_feature_is_reported_by_name():
    frame = pd.DataFrame(np.arange(16.0).reshape(8, 2), columns=["a", "b"])
    with pytest.raises(ValueError, match="Missing input columns.*'c'"):
        _model(selected=True).predict(frame)


def test_warm_start_preserves_legacy_schema_uncertainty():
    frame = pd.DataFrame(np.arange(24.0).reshape(8, 3))
    model = EidosRegressor(temp_equation_file=True)
    with patch.object(EidosRegressor, "_run"):
        model.fit(frame, frame[0])
        del model._numeric_columns_in_
        model.julia_state_stream_ = np.array([1], dtype=np.uint8)
        model.set_params(warm_start=True)
        with pytest.raises(ValueError, match="warm_start.*training order"):
            model.fit(frame.iloc[:, ::-1], frame[0])
        with pytest.warns(UserWarning, match="did not record"):
            model.fit(frame, frame[0])
        model.fit(frame.to_numpy(), frame[0])
    assert not hasattr(pickle.loads(pickle.dumps(model)), "_numeric_columns_in_")


def test_named_warm_start_rejects_reordering_without_selection():
    frame = pd.DataFrame(np.arange(24.0).reshape(8, 3), columns=["a", "b", "c"])
    model = EidosRegressor(temp_equation_file=True)
    with patch.object(EidosRegressor, "_run"):
        model.fit(frame, frame["a"])
        model.julia_state_stream_ = np.array([1], dtype=np.uint8)
        model.set_params(warm_start=True)
        with pytest.raises(ValueError, match="names/order changed during warm_start"):
            model.fit(frame.iloc[:, ::-1], frame["a"])
        np.testing.assert_array_equal(model.feature_names_in_, frame.columns)
        model.fit(frame.to_numpy(), frame["a"])
    np.testing.assert_array_equal(model.feature_names_in_, frame.columns)


def test_refresh_can_clear_a_custom_mapping(tmp_path):
    (tmp_path / "hall_of_fame.csv").write_text(
        "Complexity,Loss,Equation\n2,0.1,square(x0)\n"
    )
    model = EidosRegressor.from_file(
        run_directory=tmp_path, n_features_in=1, unary_operators=["square"],
        extra_sympy_mappings={"square": lambda x: x + 1},
    )
    np.testing.assert_array_equal(model.predict([[3.0]]), [4.0])
    model.set_params(extra_sympy_mappings=None)
    model.refresh()
    np.testing.assert_array_equal(model.predict([[3.0]]), [9.0])


def test_checkpoint_mapping_override_applies_before_first_prediction(tmp_path):
    (tmp_path / "hall_of_fame.csv").write_text("Complexity,Loss,Equation\n2,0.1,sq(x0)\n")
    model = EidosRegressor.from_file(
        run_directory=tmp_path, n_features_in=1, unary_operators=["sq"],
        extra_sympy_mappings={"sq": lambda x: x**2},
    )
    model._checkpoint()
    original = EidosRegressor.from_file(run_directory=tmp_path)
    changed = EidosRegressor.from_file(
        run_directory=tmp_path, extra_sympy_mappings={"sq": lambda x: x**3}
    )
    np.testing.assert_array_equal(original.predict([[2.0]]), [4.0])
    np.testing.assert_array_equal(changed.predict([[2.0]]), [8.0])


@pytest.mark.parametrize("finished", [False, True])
def test_moved_checkpoint_uses_the_requested_run_directory(tmp_path, monkeypatch, finished):
    old = tmp_path / "old"
    new = tmp_path / "copies" / "new"
    for directory, equation in ((old, "x0"), (new, "x0 + 1")):
        directory.mkdir(parents=True)
        (directory / "hall_of_fame.csv").write_text(
            f"Complexity,Loss,Equation\n3,0.1,{equation}\n"
        )
    model = EidosRegressor.from_file(
        run_directory=old, n_features_in=1, binary_operators=["+"],
        output_directory=str(old.parent), run_id=old.name, warm_start=True,
    )
    if not finished:
        model.equations_ = None
        model.equation_file_contents_ = None
    (new / "checkpoint.pkl").write_bytes(pickle.dumps(model))

    with monkeypatch.context() as context:
        context.chdir(new)
        restored = EidosRegressor.from_file(run_directory=".")
    # A finished checkpoint retains its saved equations even if the CSV differs.
    np.testing.assert_array_equal(restored.predict([[2.0]]), [2.0 if finished else 3.0])
    assert restored.get_equation_file() == new / "hall_of_fame.csv"
    restored._setup_equation_file()
    assert restored.get_equation_file() == new / "hall_of_fame.csv"


@pytest.mark.parametrize("width", [2, 3])
@pytest.mark.parametrize("names", [None, ["a", "b", "c"], ["a", "c"]])
def test_csv_recovery_uses_original_feature_positions(tmp_path, width, names):
    selected_names = ["x0", "x2"] if names is None else ["a", "c"]
    equation = f"{selected_names[1]} - {selected_names[0]}"
    pd.DataFrame({"Complexity": [3], "Loss": [0], "Equation": [equation]}).to_csv(
        tmp_path / "hall_of_fame.csv", index=False
    )
    model = EidosRegressor.from_file(
        run_directory=tmp_path,
        binary_operators=["-"],
        n_features_in=width,
        feature_names_in=names,
        selection_mask=np.array([True, False, True]),
    )
    values = np.arange(24.0).reshape(8, 3) ** 2
    expected = values[:, 2] - values[:, 0]
    assert model.n_features_in_ == 2
    np.testing.assert_array_equal(model.feature_names_in_, selected_names)
    np.testing.assert_array_equal(model.predict(values), expected)
    frame = pd.DataFrame(values[:, [2, 0]], columns=selected_names[::-1])
    np.testing.assert_array_equal(model.predict(frame), expected)


@pytest.mark.parametrize("selected", [False, True])
def test_explicit_numeric_schema_restores_legacy_csv_and_pickle(tmp_path, selected):
    pd.DataFrame({"Complexity": [3], "Loss": [0], "Equation": ["x2 - x0"]}).to_csv(
        tmp_path / "hall_of_fame.csv", index=False
    )
    mask = np.array([True, False, True]) if selected else None
    options = dict(binary_operators=["-"], n_features_in=3, selection_mask=mask)
    labels = [2, 1, 0]
    values = np.arange(24.0).reshape(8, 3) ** 2
    frame = pd.DataFrame(values, columns=labels)
    expected = values[:, 2] - values[:, 0]
    from_csv = EidosRegressor.from_file(run_directory=tmp_path, feature_names_in=labels, **options)
    legacy = EidosRegressor.from_file(run_directory=tmp_path, **options)
    legacy._profile_raw_feature_names_ = ["x0", "x1", "x2"]
    checkpoint = tmp_path / "checkpoint.pkl"
    checkpoint.write_bytes(pickle.dumps(legacy))
    with pytest.raises(ValueError, match="all original"):
        EidosRegressor.from_file(run_directory=tmp_path, feature_names_in=[2, 0])
    with pytest.raises(ValueError, match="saved selection mask"):
        EidosRegressor.from_file(run_directory=tmp_path, selection_mask=[False, True, True])
    migrated = EidosRegressor.from_file(run_directory=tmp_path, feature_names_in=labels)
    checkpoint.write_bytes(pickle.dumps(migrated))
    with pytest.raises(ValueError, match="saved column schema"):
        EidosRegressor.from_file(run_directory=tmp_path, feature_names_in=[0, 1, 2])
    for model in (from_csv, migrated, EidosRegressor.from_file(run_directory=tmp_path)):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            np.testing.assert_array_equal(model.predict(frame), expected)
            np.testing.assert_array_equal(model.predict(frame.iloc[:, ::-1]), expected)
            np.testing.assert_array_equal(model.predict(values), expected)


def test_explicit_numeric_schema_cannot_replace_legacy_string_names(tmp_path):
    (tmp_path / "checkpoint.pkl").write_bytes(pickle.dumps(_model()))
    with pytest.raises(ValueError, match="saved feature names"):
        EidosRegressor.from_file(run_directory=tmp_path, feature_names_in=[2, 1, 0])


@pytest.mark.parametrize("label", ["0", "1e2", "1st"])
def test_digit_leading_names_do_not_become_constants(tmp_path, label):
    frame = pd.DataFrame({label: [-2.0, 3.0], "v": [1.0, 0.0]})
    with patch.object(EidosRegressor, "_run") as search:
        with pytest.raises(ValueError, match="numeric constants"):
            EidosRegressor(temp_equation_file=True).fit(frame, frame[label])
        search.assert_not_called()
    pd.DataFrame({
        "Complexity": [3], "Loss": [0.0], "Equation": [f"{label} + v"]
    }).to_csv(tmp_path / "hall_of_fame.csv", index=False)
    with pytest.raises(ValueError, match="numeric constants"):
        EidosRegressor.from_file(
            run_directory=tmp_path, binary_operators=["+"],
            n_features_in=2, feature_names_in=list(frame),
        )
    model = _model()
    model.feature_names_in_[0] = label[0]
    model.equations_["sympy_format"] = [sympy.Integer(0)]
    with pytest.raises(ValueError, match="numeric constants"):
        pickle.loads(pickle.dumps(model))


@pytest.mark.parametrize("names", [
    ["x₀", "x₁"], ["lambda", "yield"], ["lambda", "_eidossr_column_0"],
])
def test_symbolic_column_names_round_trip_without_rewriting_terms(tmp_path, names):
    a, b = names
    frame = pd.DataFrame({a: [0., 3., 1e-310], b: [1., 2., 1e-310]})
    pd.DataFrame({
        "Complexity": [3, 5], "Loss": [1.0, 0.0],
        "Equation": [f"{a} / {a}", f"{a} + 2.0 * {b}"],
    }).to_csv(tmp_path / "hall_of_fame.csv", index=False)
    model = EidosRegressor.from_file(
        run_directory=tmp_path, binary_operators=["+", "*", "/"],
        n_features_in=2, feature_names_in=names,
    )
    for restored in [model, pickle.loads(pickle.dumps(model))]:
        assert restored.sympy(index=1).free_symbols == {sympy.Symbol(a), sympy.Symbol(b)}
        with np.errstate(all="ignore"):
            np.testing.assert_array_equal(restored.predict(frame, index=0), [np.nan, 1, 1])
        np.testing.assert_allclose(
            restored.predict(frame[[b, a]], index=1), frame[a] + 2 * frame[b], atol=0,
        )


@pytest.mark.parametrize("nout", [1, 2])
def test_csv_feature_names_are_not_missing_values(tmp_path, nout):
    frame = pd.DataFrame({"NA": [-1., 2.], "NULL": [0., 3.]})
    for i in range(nout):
        name = "hall_of_fame.csv" if nout == 1 else f"hall_of_fame_output{i+1}.csv"
        pd.DataFrame({
            "Complexity": [1], "Loss": [0.0], "Equation": [frame.columns[i]],
        }).to_csv(tmp_path / name, index=False)
    model = EidosRegressor.from_file(
        run_directory=tmp_path, n_features_in=2, nout=nout,
        binary_operators=["+"], feature_names_in=list(frame),
    )
    expected = frame["NA"].to_numpy() if nout == 1 else frame.to_numpy()
    np.testing.assert_array_equal(model.predict(frame.iloc[:, ::-1]), expected)


@pytest.mark.parametrize("unknown", ["x2", "_column_0"])
def test_csv_rejects_equations_with_unknown_features(tmp_path, unknown):
    pd.DataFrame({
        "Complexity": [3], "Loss": [0.0], "Equation": [f"{unknown} + x0"],
    }).to_csv(tmp_path / "hall_of_fame.csv", index=False)
    model = EidosRegressor.from_file(
        run_directory=tmp_path, n_features_in=2, binary_operators=["+"],
    )
    with pytest.raises(ValueError, match="Failed to evaluate") as error:
        model.predict(np.ones((3, 2)))
    assert f"unknown feature {unknown}" in str(error.value.__cause__)


def test_original_names_with_spaces_restore_from_csv_and_pickle(tmp_path):
    frame = pd.DataFrame({"raw a": [1., 2.], "raw b": [4., -1.]})
    pd.DataFrame({
        "Complexity": [3], "Loss": [0.0], "Equation": ["raw_a - raw_b"],
    }).to_csv(tmp_path / "hall_of_fame.csv", index=False)
    options = dict(run_directory=tmp_path, feature_names_in=list(frame))
    model = EidosRegressor.from_file(n_features_in=2, binary_operators=["-"], **options)
    (tmp_path / "checkpoint.pkl").write_bytes(pickle.dumps(model))
    for restored in (model, EidosRegressor.from_file(**options)):
        with pytest.warns(UserWarning, match="Spaces"):
            np.testing.assert_array_equal(restored.predict(frame.iloc[:, ::-1]), [-3, 3])


@pytest.mark.parametrize("name,equation,expected", [
    ("arcsin", "asin(arcsin)", np.pi / 6),
    ("RoundEven", "round(RoundEven)", 0.0),
    ("select", "relu(select)", 0.5),
    ("eidossr_divide", "eidossr_divide / 2", 0.25),
    ("eidossr_real_power", "eidossr_real_power ^ 0.5", np.sqrt(0.5)),
])
def test_column_names_cannot_shadow_numeric_helpers(tmp_path, name, equation, expected):
    pd.DataFrame({
        "Complexity": [3], "Loss": [0.0], "Equation": [equation],
    }).to_csv(tmp_path / "hall_of_fame.csv", index=False)
    model = EidosRegressor.from_file(
        run_directory=tmp_path, n_features_in=1,
        feature_names_in=[name], binary_operators=["+"],
    )
    for restored in (model, pickle.loads(pickle.dumps(model))):
        np.testing.assert_allclose(restored.predict(pd.DataFrame({name: [0.5]})), [expected])
