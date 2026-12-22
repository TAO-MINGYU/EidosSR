<div align="center">
  <img src="https://raw.githubusercontent.com/TAO-MINGYU/EidosSR/test-0.1.2/assets/eidossr-lockup.svg" alt="EidosSR" width="385">
  <p><strong>Discover interpretable equations from data with Python and Julia.</strong></p>
  <p>EidosSR’s Python frontend is derived from <a href="https://github.com/astroautomata/PySR">PySR</a>, and its Julia engine is derived from <a href="https://github.com/astroautomata/SymbolicRegression.jl">SymbolicRegression.jl</a>. We thank both projects’ contributors.</p>
  <p>
    <a href="#installation">Install</a> ·
    <a href="#quickstart">Quickstart</a> ·
    <a href="#eidossr-extensions">Extensions</a> ·
    <a href="#loss-functions">Loss</a> ·
    <a href="#core-gpsr-algorithms">Algorithms</a> ·
    <a href="#guides">Guides</a> ·
    <a href="https://github.com/TAO-MINGYU/EidosSRCore.jl">Julia Core</a>
  </p>
</div>

## Installation

Download the EidosSR 0.1.2 wheel from the package index. From the download directory, run

```bash
python -m pip install ./eidossr-0.1.2-py3-none-any.whl
```

EidosSR requires Python 3.10 or later. On first import, JuliaPkg sets up
the Julia environment and installs the pinned EidosSRCore 0.1.1 revision.

## From data to equations

EidosSR uses genetic programming to search for equations from input
variables, target values, and allowed operators.

1. **Prepare the search.** Set the expression constraints and available
   inputs. User guesses, eligible data-derived seeds, and optional RNN-GPSR
   proposals can supply starting trees.
2. **Evolve candidates.** Select parents, then mutate or exchange parts of
   their expression trees. Score retained candidates on the training data
   and refine their constants when applicable. The archive tracks the
   trade-off between loss and complexity.
3. **Use the result.** Select an equation from the returned frontier for
   prediction or export. The Python estimator replays any fitted feature
   transformations on the original input columns.

<p align="center">
  <img src="https://raw.githubusercontent.com/TAO-MINGYU/EidosSR/test-0.1.2/assets/eidossr-workflow.svg" alt="Observations feed a symbolic search that builds expression trees and returns candidate equations." width="830">
</p>

## Quickstart

This example searches for a quadratic term and a cosine term in synthetic
data. It includes three input columns, with `x1` available as a distractor.
The example uses serial execution and a fixed seed.

```python
import numpy as np

from eidossr import EidosRegressor

rng = np.random.default_rng(7)
X = rng.uniform(-3, 3, size=(200, 3))
y = X[:, 0] ** 2 + 2.4 * np.cos(X[:, 2]) - 0.5

model = EidosRegressor(
    binary_operators=["+", "-", "*"],
    unary_operators=["cos"],
    niterations=35,
    populations=4,
    population_size=32,
    ncycles_per_iteration=35,
    parallelism="serial",
    deterministic=True,
    random_state=7,
    progress=False,
    verbosity=0,
)

model.fit(X, y, variable_names=["x0", "x1", "x2"])
print(model.sympy())
```

### Read the result

Each row in `model.equations_` reports the complexity, loss, and expression
of a candidate. `model.sympy()` returns the selected equation. EidosSR 0.1.1 selected this expression in the example run.

```text
x0*x0 + cos(x2)*2.4 - 0.5
```

Use `get_best()` to inspect the selected row. You can pass an equation index to
`predict` or `sympy` to work with another candidate, and export supported
expressions to NumPy, JAX, or PyTorch.

```python
print(model.equations_[["complexity", "loss", "equation"]])
X_new = np.array([[1.0, 0.0, 0.0]])
print(model.predict(X_new))
```

## EidosSR extensions

EidosSR extends the PySR-derived workflow with feature construction, learned
initialization, surrogate-assisted scoring, dimensional contracts, and controls
for how one search explores and edits equations.

[AFE](#afe) · [RNN-GPSR](#rnn-gpsr) · [Search surrogate](#search-surrogate) · [Formula type](#formula-type) · [Affinity](#affinity) · [Semantic backpropagation](#semantic-backpropagation) · [Profiles](#profiles)

### AFE

Optional automatic feature engineering (AFE) gives the search explicit
subexpressions it can reuse. The surrogate-guided route fits a predictor and probes it for
structure such as symmetries. It composes promising short expressions under a
proposal budget. The FEAT-style route fits sets of features, uses residual
correlation to propose additions, and checks promising sets on validation rows
drawn from the training data.

EidosSR merges duplicate expressions and limits how many generated features
it passes to the search. For example, it can retain `z = x1 * x2` alongside the
original variables, search with `sin(z)`, and export `sin(x1 * x2)`. Scoring
accounts for the complexity of the expanded expression. Prediction recomputes
the feature from the original inputs.

<p align="center">
  <a href="https://raw.githubusercontent.com/TAO-MINGYU/EidosSR/test-0.1.2/assets/extension-afe.png"><img src="https://raw.githubusercontent.com/TAO-MINGYU/EidosSR/test-0.1.2/assets/extension-afe.png" alt="Two routes propose features. A product of x1 and x2 becomes the terminal z in sin(z), and the exported expression expands z to its original product." width="760"></a>
</p>

The surrogate-guided route draws on AI Feynman, and the evolutionary feature
route draws on FEAT. See the [AFE guide](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/docs/automatic_feature_engineering.md)
for the supported fit settings and how to inspect generated expressions.

<details>
<summary>Enable AFE in Python</summary>

```python
feature_model = EidosRegressor(
    formula_type="empirical",
    auto_feature_engineering=True,
    feature_engineering_config={"surrogate_engine": {"enabled": True}},
)
```

</details>

### RNN-GPSR

RNN-GPSR uses a recurrent model to propose starting equations. It samples a
tree in prefix order, choosing tokens that can still complete the tree with
the allowed operators and inputs. EidosSRCore scores the decoded candidates.
Short native search runs feed evaluated expressions and their costs back to the
initializer within a separate budget.

<p align="center">
  <a href="https://raw.githubusercontent.com/TAO-MINGYU/EidosSR/test-0.1.2/assets/extension-rnn-gpsr.png"><img src="https://raw.githubusercontent.com/TAO-MINGYU/EidosSR/test-0.1.2/assets/extension-rnn-gpsr.png" alt="In the profile-diverse initializer, group A receives the seed that uses x1 and group B receives the seed that uses x3, according to each group's allowed inputs." width="760"></a>
</p>

User guesses take priority during insertion. The default `legacy` strategy
shares one pool per output. The experimental `profile_diverse` strategy shown
above divides the seed budget across active profiles, retains evaluated trees
with their fitted constants, and checks the feature scope of each destination.
Insertion respects the seed quota. The shared pool rotates through compatible
seeds. The diverse strategy removes duplicates, keeps the best eligible seed,
and can reserve slots for structural variety. Unfilled slots keep their
initialized members.

See the [initialization guide](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/docs/rnn_gpsr.md)
for seed fractions, feature eligibility, and diagnostics.

<details>
<summary>Enable RNN-GPSR in Python</summary>

```bash
python -m pip install "./eidossr-0.1.2-py3-none-any.whl[rnn]"
```

```python
seeded_model = EidosRegressor(
    rnn_gpsr_seeding=True,
    rnn_gpsr_populations=2,
    rnn_gpsr_population_size=12,
    rnn_gpsr_niterations=2,
    rnn_gpsr_ncycles_per_iteration=6,
)
```

</details>

### Search surrogate

Search Surrogate is off by default. During offspring screening and parent
scoring, a K-nearest-neighbors (KNN) model learns from actual evaluations.
The standalone refinement stage reuses exact work.

| Stage | What happens |
| --- | --- |
| `offspring` | A small probe of training rows helps estimate the cost of a new child before native scoring. After warmup and calibration, it can skip a candidate whose estimated cost remains above the parent's allowed margin after accounting for uncertainty. A true-evaluation quota and random exploration keep collecting real scores. |
| `parent` | Approximate scores on the current data guide tournament or epsilon-lexicase selection. For epsilon-lexicase, the model predicts a loss for each observation. EidosSRCore verifies the selected parent with actual evaluations. |
| `refinement` | This standalone stage reuses an exact refinement of an eligible child that reappears in the same dispatch. It matches the tree, scores, complexity, and size limit. |

Population costs, the Hall of Fame, and surrogate training labels use real
evaluations. To enable offspring screening, start with the following
configuration.

```python
surrogate_model = EidosRegressor(
    search_surrogate_enabled=True,
    search_surrogate_stages=("offspring",),
    search_surrogate_true_eval_fraction=0.25,
    search_surrogate_exploration_fraction=0.15,
    search_surrogate_probe_size=64,
)
```

Use `("parent",)` for parent scoring alone or `("offspring", "parent")` for
both. For a parent-scoring comparison on the same current data, set
`search_surrogate_parent_mode="current_exact"`. See the
[search surrogate guide](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/docs/search_surrogate.md)
for stage requirements, refinement reuse, and diagnostics.

### Formula type

`formula_type` sets the dimensional rules for candidate expressions. In the
constrained modes, EidosSRCore starts at the leaves with the input dimensions
and applies each operator's rule up the tree. Adding two terms requires matching
dimensions. Multiplication and division add and subtract their dimension
exponents, respectively.

`empirical` uses the numerical objective and structural constraints without
hard dimensional rejection. `theoretical` requires the tree's output dimension
to match the target. `semi_theoretical` checks the inner expression and fits one
outer coefficient `C_dim` to supply any remaining dimensions.

<p align="center">
  <a href="https://raw.githubusercontent.com/TAO-MINGYU/EidosSR/test-0.1.2/assets/extension-formula-type.png"><img src="https://raw.githubusercontent.com/TAO-MINGYU/EidosSR/test-0.1.2/assets/extension-formula-type.png" alt="For distance d, time t, and target speed, empirical mode can consider d plus t, semi-theoretical mode can use C_dim times d, and theoretical mode can use d divided by t." width="760"></a>
</p>

For speed, `d / t` has the required length-per-time dimension. In
`semi_theoretical` mode, `C_dim * d` is also dimensionally valid when `C_dim`
has inverse-time dimension. Pass `X_dimensions` and `y_dimensions` at fit time
for either constrained mode. Theoretical initialization can also propose
dimension-compatible inputs or short combinations such as `d / t`.
See [dimension formats and examples](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/docs/dimensions.md).

<details>
<summary>Fit a dimension-aware speed model</summary>

```python
rng = np.random.default_rng(7)
distance_and_time = rng.uniform(1.0, 5.0, size=(100, 2))
speed = distance_and_time[:, 0] / distance_and_time[:, 1]

physical_model = EidosRegressor(
    formula_type="theoretical",
    binary_operators=["+", "-", "*", "/"],
    niterations=40,
)
physical_model.fit(
    distance_and_time,
    speed,
    variable_names=["distance", "duration"],
    X_dimensions=[{"length": 1}, {"time": 1}],
    y_dimensions={"length": 1, "time": -1},
)
```

</details>

### Affinity

`operator_affinity` and `feature_affinity` guide replacements of existing
operators and input variables. EidosSR finds the legal replacements for each
eligible site, keeping the same arity for operator replacements. It
normalizes the corresponding weight row over those alternatives and mixes
the result with uniform exploration. The tree then goes through normal
candidate validation.

With two legal alternatives, weights of `4:1` and `20%` uniform exploration
give `74%` and `26%`. Profiles can set their own matrices, and
`forbidden_features` defines hard input exclusions.

<p align="center">
  <a href="https://raw.githubusercontent.com/TAO-MINGYU/EidosSR/test-0.1.2/assets/extension-affinity.png"><img src="https://raw.githubusercontent.com/TAO-MINGYU/EidosSR/test-0.1.2/assets/extension-affinity.png" alt="Feature and operator replacement each have two legal choices. Weights of four to one and 20 percent uniform exploration produce probabilities of 74 and 26 percent." width="760"></a>
</p>

See [affinity semantics](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/docs/population_profiles.md#affinity-semantics)
for matrix order, exploration, and profile overrides. On supported paths,
`operator_generation_weights` and `operator_generation_exploration` set the prior
when the search creates a new operator node.

### Semantic backpropagation

`semantic_backprop` lets the search work backward from the desired outputs
to a target for a subtree, keeping the surrounding expression fixed. For
`x1 + h`, the inverse operation gives `y - x1` as the target for `h` on the
training rows.

Semantic crossover compares the outputs of legal donor and library subtrees
with that target by squared error. If `x2 * x2` gives the closest match, it can replace `h`
to form `x1 + x2 * x2`. The full child then has to satisfy the expression
constraints and produce finite outputs. The same configuration supports a
bounded library and fitter for compatible semantic mutations and backsolve.

<p align="center">
  <a href="https://raw.githubusercontent.com/TAO-MINGYU/EidosSR/test-0.1.2/assets/extension-semantic-backprop.png"><img src="https://raw.githubusercontent.com/TAO-MINGYU/EidosSR/test-0.1.2/assets/extension-semantic-backprop.png" alt="For recipient x1 plus h, compute required outputs y minus x1, compare a donor x2 squared, and insert the donor as h when selected." width="760"></a>
</p>

The semantic mutation and crossover weights are opt-in. See [semantic mutation,
backsolve and crossover](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/docs/semantic_backprop.md) for operation
weights, library settings, and supported expression types.

### Profiles

`population_profiles` divides the populations of one fit into named groups.
They share the loss, operator vocabulary, and global constraints, and can
override local mutation weights, crossover probability, affinities, and feature
access. Allocation takes the integer part of each group's quota and assigns
the remaining populations by fractional remainder. Five populations with
shares of `0.65` and `0.35` have quotas `3.25` and `1.75`, which gives groups
of three and two.

<p align="center">
  <a href="https://raw.githubusercontent.com/TAO-MINGYU/EidosSR/test-0.1.2/assets/extension-profiles.svg"><img src="https://raw.githubusercontent.com/TAO-MINGYU/EidosSR/test-0.1.2/assets/extension-profiles.svg" alt="Population profiles split one fit into groups with separate local settings. Migration can sample within a group or between groups and checks the receiving group's feature scope." width="760"></a>
</p>

For ordinary migration, the receiving profile's weights select a
within-profile or cross-profile channel, then a peer is sampled uniformly
from that channel. The optional Hall of Fame route samples from the same output's
archive. Both routes check the receiver's feature scope. With AFE enabled,
only the designated profile can use engineered columns, so `x1 + z` can
migrate into an AFE receiver that permits `z`, while `x1 + x2` can also enter a
raw-input group that permits both variables. See
[population profiles](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/docs/population_profiles.md) and
[AFE receiving profiles](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/docs/afe_profiles.md).

## Loss functions

The loss measures how well a candidate equation fits the training data.
EidosSR computes one residual per observation as predicted minus observed,
applies the chosen loss, and aggregates the result for search.

| Setting | How it scores a residual |
| --- | --- |
| **Squared or absolute error** | Squared error is the default without measurement uncertainty. Use `l1` for absolute error. |
| **Robust loss** | `huber` is quadratic near zero and linear beyond `robust_delta`. `pseudo_huber` and `log_cosh` yield smooth losses with less influence from large residuals. |
| **Symmetric measurement uncertainty** | Divide each residual by its supplied `sigma`. The default squares the standardized residual. `gaussian_nll` uses a Gaussian likelihood. |
| **Asymmetric measurement uncertainty** | Use `sigma_minus` for a negative residual and `sigma_plus` otherwise. Available presets include two-piece Gaussian, Huber, pseudo-Huber, and Student-t losses. |

For measured uncertainties, set `uncertainty_mode="symmetry"` and pass `sigma`
to `fit`, or set `"asymmetry"` and pass both scales.
For example, with lower and upper scales of `1` and `2`, a two-piece Gaussian
assigns quadratic contributions of `2` and `0.5` to residuals of `−2` and
`+2` respectively. The likelihood also includes a normalization term.
Set `loss_scale="linear"` when using a likelihood preset, since its loss can
be negative.

```python
robust_model = EidosRegressor(loss_preset="huber", robust_delta=1.0)
```

Built-in losses can supply per-observation scores to epsilon-lexicase.
A custom `loss_function` is a Julia callback that receives the expression,
dataset, and search options and returns one scalar. This uses tournament
selection. See [loss functions](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/docs/loss_functions.md) for preset names,
`fit` arguments, and the custom objective contract.

## Core GPSR algorithms

[Initialization](#native-initialization) · [Parent selection](#parent-selection) · [Mutation and crossover](#mutation-and-crossover) · [Refinement](#constant-refinement-and-reuse) · [Survival](#population-survival) · [Dispatch](#time-aware-dispatch) · [Archive](#archive-finalization)

### Native initialization

In eligible fresh, single-output searches, EidosSR can fit short expressions
directly on the training data before evolution. One route screens groups of
terms and jointly fits their coefficients. It solves the linear weights for
fixed nonlinear parameters, then optimizes the nonlinear parameters using
the resulting residual. For example, fitting `sin(x1)` and `x2` together may
yield a complete starting tree `2*sin(x1) + 3*x2`.

The controller tries eligible initialization routes in order and stops at
the first valid, natively scored primary seed. That seed and eligible
alternatives can enter the archive and populate the first starting populations
before user guesses and RNN-GPSR seeds are inserted.

### Parent selection

With epsilon-lexicase, EidosSR considers training cases one at a time. It
shuffles the cases, or uses observation-weighted sampling without replacement
when weights are supplied. For each case, the adaptive rule keeps candidates
whose loss is within one median absolute deviation of the best finite loss
among the remaining candidates. Selection stops at a single survivor or draws
from the remaining pool. Scalar objectives without per-case scores use
tournament selection. See [lexicase selection](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/docs/lexicase.md).

### Mutation and crossover

**Probe-screened variable mutation.** In eligible unbatched searches with
unweighted squared error and safe child refinement, EidosSR can propose two
distinct edits to the same parent. It compares legal edits on the same sample
of up to 16 training rows. The better finite proposal advances to native
scoring.

**Bounded brood crossover.** In the same setting, EidosSR can try up to four
subtree exchanges between two parents. Legal pairs share a small scoring
sample. Each child's probe loss is compared with its parent's loss. The best
child on each parental side can come from a different trial,
and each advances to native evaluation. The fourth trial can exchange two
disjoint aligned sites when the trees qualify. The Julia backend also offers
size-matched crossover that favors donor subtrees close in size to the
recipient site. See [Affinity](#affinity) and
[semantic backpropagation](#semantic-backpropagation) for two other ways
EidosSR proposes edits.

### Constant refinement and reuse

After native scoring, the default `child_refinement="safe"` can refit an
eligible child's constants under a short budget. Each optimizer call is
limited to four iterations and 64 function calls, with zero restarts.
EidosSR compares the original, refined, and eligible simplified forms by
native cost. On supported least-squares fits it can solve linear coefficients
at fixed nonlinear parameters, then optimize the nonlinear remainder.
Use `child_refinement="thorough"` for a larger fit budget or `"none"` to
skip this step.

An opt-in refinement cache can reuse work within the same dispatch. A cache
hit requires an exact input tree match, the same native scores, complexity,
and active size cap. The reused result still counts against the logical
evaluation budget.

<details>
<summary>Configure parent selection and child refinement</summary>

```python
selection_model = EidosRegressor(
    parent_selection="epsilon_lexicase",
    epsilon=0.1,
    epsilon_mode="absolute",
    child_refinement="safe",
)
```

See [lexicase selection](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/docs/lexicase.md) and
[search-surrogate scoring](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/docs/search_surrogate.md) for optional
controls during the search.

</details>

### Population survival

The default `age_fitness_pareto` policy pools incumbents and admitted offspring.
A candidate dominates another if it is at least as recent and has no higher
cost, with at least one strict advantage. EidosSR repeatedly removes the
candidate with the most dominators and updates the remaining counts until the
population fits its capacity. Ties prefer removing higher-cost, older members. The `regularized_evolution` option uses
oldest-first replacement. An evaluated expression can enter the archive
before the population survival decision.

### Time-aware dispatch

A dispatch is a block of evolution cycles after which the controller can
collect results. When `timeout_in_seconds` is set and `ncycles_per_iteration`
is left at its default, EidosSR chooses a bounded cycle count from the time
budget and number of populations. For a 20-second budget and 24 populations,
the rule gives 100 cycles if the ordinary cycle count permits it. An explicit
cycle count takes precedence.

### Archive finalization

In eligible squared-loss searches with simplification enabled, EidosSR can
repair archived expressions whose apparent fit relies on finite-precision
arithmetic. It tries bounded affine and rational repairs, checks legality
and complexity, and rescores them before
rebuilding the archive. For example, floating-point cancellation can make
`(2^53 + x) - 2^53` evaluate differently from the equivalent real expression
`x`. Rescoring captures the effect of the repair.

A second pass can propose shorter factorizations or other bounded rewrites
for near-exact frontier members. EidosSR checks complexity and allows only a
small numerical tolerance in the measured loss. The resulting error–complexity
frontier supplies the selected formula and the candidates exposed by
`model.equations_`.

## Guides

| What you want to do | Where to start |
| --- | --- |
| Look up constructor options, fit inputs, or public methods | [Frontend API reference](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/examples/EidosRegressor_frontend_API.py), [migration guide](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/docs/frontend_api_migration.md) |
| Configure the equations or objective | [Formula types and dimensions](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/docs/dimensions.md), [loss functions](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/docs/loss_functions.md), [exponent policy](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/docs/exponent_policy.md) |
| Set up feature engineering or profiles | [AFE guide](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/docs/automatic_feature_engineering.md), [population profiles](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/docs/population_profiles.md), [AFE receiving profiles](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/docs/afe_profiles.md) |
| Control variable selection or initialization | [Feature budgets](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/docs/feature_selection.md), [variable sampling](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/docs/feature_sampling.md), [formula recovery workflow](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/docs/population_profiles.md#optional-formula-proposals-and-precision-selection) |
| Inspect runtime or replay predictions | [Search statistics](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/docs/search_statistics.md), [prediction and checkpoints](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/docs/prediction_checkpoints.md) |

## Architecture

The Python frontend validates inputs, prepares features, and provides
prediction and export. [EidosSRCore](https://github.com/TAO-MINGYU/EidosSRCore.jl)
implements evolutionary search, dimensional validation, constant optimization,
and the Hall of Fame. The Python bridge retains the selected expression
and its feature transformations together for prediction and replay.

<details>
<summary>Develop the Python frontend and Julia Core together</summary>

Place both checkouts side by side. From the Python checkout, install it in
editable mode and bind JuliaPkg to the local Core.

```bash
python -m pip install --editable .
python eidossr/test/generate_dev_juliapkg.py eidossr/juliapkg.json ../EidosSRCore.jl
python -c "from eidossr import EidosSRCore; print(EidosSRCore)"
```

</details>

## Citation and license

Author and maintainer [Mingyu Tao](mailto:mingyutao020410@gmail.com).

Cite the software using [CITATION.cff](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/CITATION.cff).
EidosSR is an independent [Apache-2.0](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/LICENSE)
project derived from a fixed [PySR](https://github.com/astroautomata/PySR)
2.0.0-beta.3 snapshot. See [NOTICE](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/NOTICE),
[VENDORING.md](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/VENDORING.md),
and [FORK_CHANGES.md](https://github.com/TAO-MINGYU/EidosSR/blob/test-0.1.2/FORK_CHANGES.md)
for upstream attribution and project changes. See the [PySR paper](https://arxiv.org/abs/2305.01582)
for the upstream algorithmic background.
