<div align="center">
  <img src="https://raw.githubusercontent.com/TAO-MINGYU/EidosSR/main/assets/eidossr-lockup.svg" alt="EidosSR" width="385">
  <p><strong>Discover equations from data with Python and Julia.</strong></p>
  <p>
    <a href="https://tao-mingyu.github.io/EidosSR/"><strong>Project website</strong></a> ·
    <a href="https://tao-mingyu.github.io/EidosSR/examples.html">Examples</a> ·
    <a href="https://tao-mingyu.github.io/EidosSR/api.html">Python API</a> ·
    <a href="https://tao-mingyu.github.io/EidosSRCore.jl/">Julia documentation</a>
  </p>
</div>

EidosSR is a symbolic regression library for scientists who want to find
equations that fit their measurements and respect what they already know
about a system. Give `EidosRegressor` your data and a set of operators, then
compare the resulting equations by prediction error and complexity.

Mingyu Tao develops EidosSR independently. Its Python interface derives from
[PySR](https://github.com/astroautomata/PySR) 2.0.0-beta.3. Its Julia engine,
[EidosSRCore.jl](https://github.com/TAO-MINGYU/EidosSRCore.jl), derives from
[SymbolicRegression.jl](https://github.com/astroautomata/SymbolicRegression.jl).
We thank Miles Cranmer and the contributors to both projects for the
estimator interface and evolutionary search algorithms that made EidosSR possible.

EidosSR and EidosSRCore are the maintained successors to MySR and FormaGP
and their Julia engines. The [project history](https://github.com/TAO-MINGYU/EidosSR/blob/main/PROJECT_HISTORY.md)
lists the original repositories and explains how to reproduce older runs.

## What you can do

- **Use physical knowledge.** Supply units to rule out dimensionally inconsistent
  equations, or allow a fitted coefficient to carry the missing units.
- **Discover useful inputs.** Automatic feature engineering proposes combinations
  of variables and reuses the fitted transformations when you call `predict`.
- **Explore competing hypotheses.** Population profiles let each group of
  populations search with different variables and settings.
- **Choose starting equations.** Provide your own guesses or use RNN-GPSR
  to learn from a short search and propose new expressions.
- **Screen expensive candidates.** An optional surrogate learns from previous
  evaluations to decide which new expressions to score in full.

## Installation

With Python 3.10 or later, install the latest release from PyPI.

```bash
python -m pip install eidossr
```

The first import may take several minutes while JuliaPkg sets up Julia
and installs the matching revision of EidosSRCore.

## Quickstart

Can the search recover distance from speed and elapsed time? Each row of
`X` is one observation. The search can use addition, subtraction and multiplication.

```python
import numpy as np
from eidossr import EidosRegressor

X = np.random.default_rng(7).uniform(1, 10, size=(100, 2))
distance = X[:, 0] * X[:, 1]

model = EidosRegressor(
    binary_operators=["+", "-", "*"],
    populations=2, niterations=10, ncycles_per_iteration=20,
    parallelism="serial", deterministic=True, random_state=7,
    progress=False, verbosity=0,
)
model.fit(X, distance, variable_names=["speed", "duration"])
print(model.sympy())
```

This example returns `duration*speed`. Inspect `model.equations_` to compare
alternatives, or follow the [prediction and export example](https://tao-mingyu.github.io/EidosSR/quickstart.html).

[Release notes](https://github.com/TAO-MINGYU/EidosSR/blob/main/CHANGELOG.md) ·
[Citation](https://github.com/TAO-MINGYU/EidosSR/blob/main/CITATION.cff) ·
[Upstream sources](https://github.com/TAO-MINGYU/EidosSR/blob/main/VENDORING.md) ·
[Attribution](https://github.com/TAO-MINGYU/EidosSR/blob/main/NOTICE) ·
[Apache License 2.0](https://github.com/TAO-MINGYU/EidosSR/blob/main/LICENSE)
