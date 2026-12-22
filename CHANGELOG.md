# EidosSR changelog

## 0.1.2

- Preserve keyword and subscript feature names in exported equations. Reject digit-leading string names that could be read as numeric constants.
- Keep column names separate from numeric functions and CSV missing-value markers. Apply the same space normalization when loading and fitting.
- Apply explicit JAX and PyTorch power mappings to unconstrained variable and fractional exponents.
- Promote NumPy inputs before equation evaluation to prevent integer wraparound and premature overflow in low-precision floating-point inputs.
- Preserve numeric DataFrame labels across prediction, feature selection and checkpoint loading. Match reordered columns by their original labels.
- Restore missing numeric labels on older models by passing the original column order to `from_file`. Keep raw feature positions when recovering a selected model from CSV.
- Preserve expression grouping, evaluate division directly and use the same rounding, logarithm, inverse hyperbolic tangent and power domains as the Julia operators.
- Rebuild affected built-in predictions on loading older checkpoints when their stored expressions match the previous mapping. Preserve custom expressions.
- Retain the EidosSRCore 0.1.1 revision and the existing checkpoint format.

## 0.1.1

Resolve symbolic links to the Julia executable before JuliaCall starts in a JuliaPkg-managed environment. Use EidosSRCore 0.1.1 for two-thread population searches.

## 0.1.0

Introduce the `eidossr` distribution, CLI, and `EidosRegressor` interface, paired with EidosSRCore 0.1.0.

## Predecessor release history

Earlier entries use the current component names. Their version numbers refer to the predecessor project.

## 0.3.1 — 2026-12-04

- Supply `feature_affinity` and `complexity_of_variables` to `fit` with
  the input column metadata. Both options are removed from the constructor.
- Pair EidosSR with EidosSRCore 0.3.1 for expanded GPSR initialization.
- When omitted, let the Core choose `ncycles_per_iteration` for the search
  time limit. Explicit cycle counts continue to take precedence.

## 0.2.1 — 2026-11-30

- Add opt-in training-data formula proposals and precision selection for
  symbolic regression with global or per-population priors.
- Add optional feature affinity planning for the existing `feature_affinity`
  and `population_profiles` settings.
- Keep the package pinned to the EidosSRCore 0.1.4 revision used in evaluation.

On the 16 independently held-out tasks, the grouped workflow recovered 8
formulas versus 7 with EidosSR 0.1.4. Its engineering-equivalent coverage was
10 versus 13. With the same priors applied globally, formula recovery was
9 versus 8. These counts use one point per task with at least one of five
seeds recovering the formula under the same structural review.

## 0.1.4 — 2026-11-26

Pin the Python package to the EidosSRCore 0.1.4 release, which improves offspring
selection during subtree crossover.

## 0.1.3 — 2026-11-25

Pin the Python package to the exact EidosSRCore 0.1.3 commit. The backend can compare two variable replacements on a small training sample during mutation.

## 0.1.2 — 2026-11-21

Release the frontend paired with EidosSRCore 0.1.2 and the broodcopy1 search
snapshot.

- Pin JuliaPkg to the exact EidosSRCore 0.1.2 release commit.
- Expose the retained Core search and initialization behavior through the
  existing EidosSR API without changing the public fit contract.
- Record the benchmark-scoped release evidence of 16 wins, 7 ties, and 1 loss
  against PySR on the preserved 24-task recovery-first comparison.

The benchmark result is task-bank evidence and does not establish universal
performance superiority.

# Changelog

## 0.1.1 — 2026-10-27

Record the retained G116 cumulative enhancements, paired with EidosSRCore 0.1.1.

- Expanded AFE proposals and training-only relevance sampling, including weighted
  and dimensional workflows.
- Loss-tolerant simplicity selection and inspectable search statistics.
- More consistent prediction/checkpoint replay and initialized population state.
- Exact backend revision pin, synchronized API references, and bounded checkpoint
  test fixtures with unchanged recovery assertions.

Validation covers all 2,201 frontend cases: 2,188 passed and 13 explicit skips,
including one corrected metadata recheck. Installed-wheel fit/predict and
checkpoint replay passed. These are correctness and scoped development results;
they do not establish whole-bank search-quality superiority.

## 0.1.0 — 2026-10-16

First official version of the completed EidosSR codebase, paired with EidosSRCore
0.1.0. Earlier development tags and GitHub releases are retired; Git history
and development evidence are retained.

- EidosRegressor configuration, data validation, Julia bridging and checkpoint
  prediction/continuation.
- Expression search, dimensional metadata, profiles, feature selection,
  optional automated feature engineering and RNN-GPSR seeding.
- Formula exports, optional parent/offspring surrogate controls and the
  source-matched Agent handbook/skill.

The version reset introduces no new search algorithm or performance claim.

Modified from PySR for EidosSR.
