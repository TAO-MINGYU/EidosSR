# EidosSR changelog

## 0.1.3

- Restore public access to the archived [MySRCore 0.3.1](https://github.com/TAO-MINGYU/MySRCore.jl/tree/v0.3.1)
  and [FormaGPCore releases](https://github.com/TAO-MINGYU/FormaGPCore.jl/tags).
  The [MySRCore source download](https://pkg.julialang.org/package/65629769-74ff-4293-a07c-ae7483a03f6e/2b4104888d4eab698c2d8d4881a667f6d13d8226)
  matches the [General registry record](https://github.com/JuliaRegistries/General/blob/master/M/MySRCore/Versions.toml).
- Trace the transition from MySR and FormaGP to EidosSR and document
  [how we will preserve package identities and public sources](PROJECT_HISTORY.md#maintenance-commitment).
- Pin the Julia engine to the EidosSRCore 0.1.3 source commit.
- Link the [project history](PROJECT_HISTORY.md) and separate
  [earlier development records](docs/history/pre-eidossr.md) from EidosSR releases.
- Clarify how to open checkpoints created with different packages and identify
  the original RNN-GPSR benchmark.
- Use `eidossr.SearchEngine` for the Julia engine. The existing
  `eidossr.SymbolicRegression` import remains an alias for Python clients.
- Read and resume moved checkpoints in the directory passed to `from_file`.
  Apply replacement SymPy mappings before the first prediction and retain
  saved expressions when exporting to JAX or PyTorch without a new mapping.
- Support `jax.jit` on exported equations that use a feature selection mask.

## 0.1.2

- Preserve keyword and subscript feature names in exported equations. Reject digit-leading string names that could be read as numeric constants.
- Keep column names separate from numeric functions and CSV missing-value markers. Apply the same space normalization when loading and fitting.
- Apply explicit JAX and PyTorch power mappings to unconstrained variable and fractional exponents.
- Promote NumPy inputs before equation evaluation to prevent integer wraparound and premature overflow in low-precision floating-point inputs.
- Preserve numeric DataFrame labels across prediction, feature selection and checkpoint loading. Match reordered columns by their original labels.
- Restore missing numeric labels on older models by passing the original column order to `from_file`. Keep raw feature positions when recovering a selected model from CSV.
- Preserve expression grouping, evaluate division directly and use the same rounding, logarithm, inverse hyperbolic tangent and power domains as the Julia operators.
- Rebuild affected built-in predictions on loading older checkpoints when their stored expressions match the previous mapping. Preserve custom expressions.
- Pin EidosSRCore 0.1.2 and retain the existing checkpoint format.

## 0.1.1

Resolve symbolic links to the Julia executable before JuliaCall starts in a JuliaPkg-managed environment. Use EidosSRCore 0.1.1 for two-thread population searches.

## 0.1.0

Introduce the `eidossr` distribution, CLI, and `EidosRegressor` interface, paired with EidosSRCore 0.1.0.

Modified from PySR for EidosSR.
