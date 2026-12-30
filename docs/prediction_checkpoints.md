# Prediction checkpoints

The NumPy evaluator promotes numeric inputs to at least float64 or complex128
before applying the expression. This also applies when loading a saved equation
from 0.1.1. The search precision remains independent of this conversion.

When you move or copy a run, pass its new directory to
`EidosRegressor.from_file(run_directory=path)`. A completed checkpoint keeps
its saved equations. An interrupted checkpoint reads the available equation
files in that directory. A warm start continues in the directory you opened.

You can export a saved SymPy expression to JAX or PyTorch even if its original
Python mapping was removed during serialization. To change an operator,
pass `extra_sympy_mappings` to `from_file`. The first prediction uses the
replacement. To reparse the equations after changing a mapping on a loaded
model, call `model.refresh()`.

Starting with 0.1.2, models retain integer and floating-point DataFrame column
labels. Labels must be unique and must be either all strings or all integer or
floating-point numbers. Boolean labels are unsupported. Prediction matches the
labels before feature engineering or selection. An array always uses the full
original training order.

String feature names must not begin with a digit. For example, a CSV header
containing the strings `"0"` and `"1"` can be confused with constants in an
equation. Rename the columns to `x0` and `x1` or assign integer labels before
fitting. If an old equation used ambiguous names, refit it with distinct names.
Python keywords and subscript digits in names such as `lambda` and `x₀` retain
their original spelling when exported.

Version 0.1.1 did not record numeric labels. If the original labels and order
are known, pass them when loading the model. For example, if the training table
had columns `[2, 1, 0]`, use
`EidosRegressor.from_file(run_directory=path, feature_names_in=[2, 1, 0])`.
Include columns removed by feature selection. The returned model aligns
reordered frames and retains the supplied schema when pickled. Use the same
argument when recovering the equations from CSV, along with the original
selection mask if applicable.

Without this information, predictions on numeric DataFrames issue a warning
and assume that training used labels `0, 1, …` in ascending order. Another
training order can produce incorrect predictions even on the original table.
For these checkpoints, an array in the original training order works without
restoring labels. Warm continuation with an array preserves the unresolved
schema. A continuation on default labels also warns and preserves that status.

Checkpoints store Python and Julia package names. If a checkpoint refers to
different packages, load it in the environment that created it. To create
an EidosSR checkpoint, refit the model with EidosSR using the original
training data and settings.

In the enhanced paired backend, searches retain an independent copy of each
initialized population before its first genetic dispatch. An early stop can
therefore return the configured population sizes even when some dispatches
were not received. Received results replace their own initial snapshots;
unreceived work is still unreceived in search statistics. The retained initial
members have native full-data scores, but do not represent the latest pending
worker state or newly published migration donors.

Compatible continuation reuses these populations and recomputes their losses.
It still performs evaluation work and is not a free resume. Old checkpoints
containing undersized populations retain the existing regeneration behavior;
loading them does not silently repair their serialized state. Existing AFE
continuation restrictions also remain in effect.

The native search checkpoint remains a pair of populations and HOF state. It
does not contain RNG stream counters or a worker schedule. Each search
invocation, including compatible warm continuation, starts its local per-output
and per-population event indices at zero. A continued search therefore retains
discovered expressions without promising the same trajectory as one uninterrupted
run. Within an invocation, completed population events advance evolution,
optimization, migration and surrogate report indices independently of tracing.

EidosSR preserves the arithmetic order of ordinary NumPy expressions when saving
and restoring a model. This includes unevaluated sums, products and powers:
rewriting `(x + a) * b` into `x * b + a * b` can change floating-point results.
The saved SymPy export and the NumPy callable retain the same expression tree.
Runtime lambdas are rebuilt lazily after restoration.
Deep copies also retain ordinary SymPy objects in the exported equation table.

Checkpoint serialization uses local reductions for native SymPy nodes. It does
not change SymPy's global evaluation settings. Existing atom precision, symbol
assumptions and custom reducers remain available. A tree already simplified by an older serializer requires the retained equation exports to recover its original
operation order.

NumPy expressions using restricted powers also support `Min` and `Max`; their
generated functions receive the required standard-library namespace. The
restricted-power domain checks remain the same.

Prediction, metadata and search-state restoration can be checked without
repeating a search. Keep the matching source/runtime, saved equations and
validation predictions when auditing a checkpoint. These contracts do not
establish a search-quality or speed advantage over another method.
