# FormaGP and MySR archives

These records come from the FormaGP 0.1.0 source tree. They use the names
and version numbers of the projects that produced them. See the
[project history](../../PROJECT_HISTORY.md) for the relationship between the releases.

## FormaGP 0.1.0 — 2026-12-10

FormaGP introduced the `formagp` distribution, command-line interface, and
`FormaGPRegressor` API. Its Julia bridge connected to FormaGPCore 0.1.0.

## MySR releases

### MySR 0.3.1 — 2026-12-04

- Supply `feature_affinity` and `complexity_of_variables` to `fit` with
  the input column metadata. Both options are removed from the constructor.
- Pair MySR with MySRCore 0.3.1 for expanded GPSR initialization.
- When omitted, let the Core choose `ncycles_per_iteration` for the search
  time limit. Explicit cycle counts continue to take precedence.

### MySR 0.2.3 benchmark

The MySR 0.2.3 RNN-GPSR evaluation recorded an increase in useful
subexpression injections from 6/54 to 29/54. Final formula recovery
went from 30/54 to 31/54 and recovery with automated feature engineering
from 9/18 to 10/18. The change in final recovery was inconclusive.

### MySR 0.2.1 — 2026-11-30

- Add opt-in training-data formula proposals and precision selection for
  symbolic regression with global or per-population priors.
- Add optional feature affinity planning for the existing `feature_affinity`
  and `population_profiles` settings.
- Keep the package pinned to the MySRCore 0.1.4 revision used in evaluation.

On the 16 independently held-out tasks, the grouped workflow recovered 8
formulas versus 7 with MySR 0.1.4. Its engineering-equivalent coverage was
10 versus 13. With the same priors applied globally, formula recovery was
9 versus 8. These counts use one point per task with at least one of five
seeds recovering the formula under the same structural review.

### MySR 0.1.4 — 2026-11-26

Pin the Python package to the MySRCore 0.1.4 release, which improves offspring
selection during subtree crossover.

### MySR 0.1.3 — 2026-11-25

Pin the Python package to the exact MySRCore 0.1.3 commit. The backend can compare two variable replacements on a small training sample during mutation.

### MySR 0.1.2 — 2026-11-21

Release the frontend paired with MySRCore 0.1.2 and the broodcopy1 search
snapshot.

- Pin JuliaPkg to the exact MySRCore 0.1.2 release commit.
- Expose the retained Core search and initialization behavior through the
  existing MySR API without changing the public fit contract.
- Record the benchmark-scoped release evidence of 16 wins, 7 ties, and 1 loss
  against PySR on the preserved 24-task recovery-first comparison.

The benchmark result is task-bank evidence and does not establish universal
performance superiority.

### MySR 0.1.1 — 2026-10-27

Record the retained G116 cumulative enhancements, paired with MySRCore 0.1.1.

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

### MySR 0.1.0 — 2026-10-16

First official version of the completed MySR codebase, paired with MySRCore
0.1.0. MySR retired its earlier development tags and GitHub releases at this point.

- MySRRegressor configuration, data validation, Julia bridging and checkpoint
  prediction/continuation.
- Expression search, dimensional metadata, profiles, feature selection,
  optional automated feature engineering and RNN-GPSR seeding.
- Formula exports, optional parent/offspring surrogate controls and the
  source-matched Agent handbook/skill.

The version reset introduces no new search algorithm or performance claim.

## MySR development notes

### MySR frontend API cleanup (undated)

- Added experimental, opt-in Profile-aware RNN-GPSR initialization with shared total budgets,
  constant-preserving evaluated archives, distinct seed selection and configurable
  structural diversity. Added structure-disjoint neural validation and legal-token
  regularization. Registered optimization acceptance failed, including strict
  reproducibility; legacy remains the default and old-model strategy.
- Reworked `select_k_features` with bounded nonlinear ranking, output-scale
  balance, grouped duplicate relevance, exact column budgets and saved-mask warm
  continuation. Added `feature_selection_report_` diagnostics; evolution retains
  all samples and the original target values.
- Removed `denoise`, the Gaussian-process preprocessing implementation and its
  dedicated `Xresampled` fit input. Clean, denoise or resample data before calling
  `fit(X, y)`. Input feature engineering and selection preserve the supplied targets.

### 2026-09-11 - MySR 1.1.3

- Refined AFE feature-seed exploration and replay diversity, adding reciprocal and
  normalized-sub operators by default and expanding residual-complementary beam breadth.
- Strengthened RNN-GPSR proposal path with length-aware replay ranking and
  deterministic fallback fill to avoid underfilled proposal batches.
- Raised RNN-GPSR default search budgets (candidate count, proposal count,
  rounds) to better expose high-compute potential on long-budget runs.
- Updated release metadata to `v1.1.3`/`MySRCore` `v1.1.3` for synchronized
  deployment.

### 2026-09-08 - MySR 1.1.2

- Published the patch release paired with MySRCore 1.1.2 for the corrected
  benchmark scoring and capability ablation protocol.
- Kept the 1.1.1 RNN-GPSR length-alignment behavior and exposed no new search
  defaults; the release isolates the benchmark fixes from algorithm changes.

### 2026-09-07 - MySR 1.1.1

- Fixed RNN-GPSR teacher-forcing grammar-mask dimensions when the active batch's
  longest expression is shorter than the configured maximum expression length.
- Added regression coverage for mixed short sequences and aligned the pinned
  MySRCore backend to `v1.1.1`.

### 2026-09-02 - MySR 1.1.0

- Added formula_type-conditioned RNN-GPSR proposals with a PyTorch RNN policy,
  MySRCore dimensional validation, lightweight backend GPSR, and elite feedback
  across configurable rounds.
- Routed AI Feynman-inspired generated features into the RNN-GPSR path when both
  features are enabled, while preserving direct user `guesses` as highest-priority
  formal-search seeds.
- Added configurable RNN-GPSR parameters, batched proposal sampling, bootstrap
  structural training, and focused dimensional/seeding regression tests.
- Pinned the Python frontend to the matching MySRCore.jl `v1.1.0` release.

### 2026-09-01 - MySR 1.0.0

- Promoted the MySRCore-backed dimensional search and formula-type contract to the
  first stable MySR release.
- Added formula-type-aware AI Feynman-inspired and FEAT-like feature engineering,
  including replayable AST expressions, dimension metadata, and user-configurable
  variable/operator complexity.
- Removed the inherited `X_units`, `y_units`, `dimensional_constraint_penalty`, and
  `dimensionless_constants_only` interfaces; the public contract now uses explicit
  `X_dimensions` and `y_dimensions` only.
- Pinned the Python frontend to the matching MySRCore.jl `v1.0.0` release.

### 2026-08-29 - MySR 0.2.0

- Renamed the MySR-owned public and implementation regressor class to
  `MySRRegressor` throughout runtime APIs, annotations, CLI behavior, examples, and
  tests. No public `PySRRegressor` compatibility alias is retained; truthful PySR
  names remain in provenance, licensing, upstream links, and benchmark identities.
- Added an opt-in AI Feynman-inspired automatic input feature-engineering stage with
  an always-injecting feature-engineering path. It runs before feature selection and
  denoising, and replays accepted transforms during prediction.
- Added fixed and learned pairwise generalized-symmetry candidates, including
  `xi±a*xj`, `xi*xj^a`, and `xi/xj^a`, plus bounded multi-level composition search.
- Added an MLP surrogate ensemble, multiple perturbation scales, separate surrogate
  training/candidate-construction/validation splits, importance-prioritized pair
  scheduling, domain checks, stability filtering, and detailed diagnostic reports.
- Recorded the AI Feynman papers and MIT-licensed reference implementation as
  algorithmic inspiration. MySR does not copy, bundle, or import the official AI
  Feynman source code.
- The feature-engineering switch remains off by default. Version 0.2.0 supports only
  single-output empirical mode in this branch; dimensional theoretical and
  semi-theoretical modes, FEAT, and the complete AI Feynman solver remain deferred.

### 2026-08-27 - Pinned MySRCore release resolution

- Changed the production JuliaPkg source from a sibling development path to the
  MySRCore.jl GitHub repository pinned at `v0.1.0`.
- Updated the development helper to override the `MySRCore` package with a local
  checkout while preserving its UUID and preferences.
- Added configuration contract tests and documented separate installation and
  two-repository development workflows.

### 2026-08-26 - MySR 0.1.0 package foundation

- Renamed the Python distribution and import package from `pysr` to `mysr`.
- Renamed the MySR-owned public and implementation regressor class to
  `MySRRegressor` without retaining a public `PySRRegressor` alias. Upstream PySR
  provenance remains documented separately.
- Moved the Julia backend into the independent `MySRCore.jl` repository and changed
  `juliapkg.json` to use that local development package.
- Replaced the incorrect root MIT metadata with the upstream Apache-2.0 license.
- Added MySR ownership, upstream provenance, and independent-fork notices.

Algorithm implementation files retained from PySR remain attributed to PySR unless a
later entry identifies a MySR-specific modification.
