# Project history

EidosSR is an independent symbolic regression project developed and
maintained by Mingyu Tao.

## From MySR to FormaGP

The project began as MySR. Mingyu Tao built its Python frontend on
[PySR](https://github.com/astroautomata/PySR) and its Julia search engine,
MySRCore, on [SymbolicRegression.jl](https://github.com/astroautomata/SymbolicRegression.jl).
He continued developing the two components as FormaGP and FormaGPCore.

## EidosSR 0.1.x

The EidosSR 0.1.x series builds on FormaGP 0.1.0 and FormaGPCore 0.1.0.
Mingyu Tao used the tagged source of those releases to create the
EidosSR and EidosSRCore.jl repositories. Each repository starts at 0.1.0.

| Component | Earlier project | Source used for 0.1.0 | EidosSR package |
| --- | --- | --- | --- |
| Python frontend | [MySR](https://github.com/TAO-MINGYU/MySR) | [FormaGP 0.1.0](https://github.com/TAO-MINGYU/FormaGP/tree/0.1.0) | [EidosSR](https://github.com/TAO-MINGYU/EidosSR) (`eidossr`) |
| Julia search engine | [MySRCore](https://github.com/TAO-MINGYU/MySRCore.jl) | [FormaGPCore 0.1.0](https://github.com/TAO-MINGYU/FormaGPCore.jl/tree/0.1.0) | [EidosSRCore](https://github.com/TAO-MINGYU/EidosSRCore.jl) |

The initial transition preserved the search algorithm. Later 0.1.x updates
addressed Julia startup, population scheduling, prediction, and checkpoint
handling. See the [Python changelog](CHANGELOG.md)
and [Julia changelog](https://github.com/TAO-MINGYU/EidosSRCore.jl/blob/d68b801f0520fec26247e543bf05a9331bffd8ca/CHANGELOG.md)
for changes in each version.

## Maintenance commitment

Earlier name changes interrupted public access to registered Julia sources.
We restored the repositories at their original URLs and verified that the
source trees of all five registered versions match General.

We will keep EidosSR and EidosSRCore as the maintained package names, retain
their repository URLs and preserve the EidosSRCore UUID
`8318a2e9-4d1c-4707-8f39-c8f8a823028f`. Future development will continue in
these packages. We will keep the MySR and FormaGP repositories public,
including both archived Julia engines, and preserve the original source
commits for registered versions. We will describe breaking changes and
migration steps in the changelogs.

## Reading the historical records

The [frontend archive](docs/history/pre-eidossr.md) and
[backend archive](https://github.com/TAO-MINGYU/EidosSRCore.jl/blob/d68b801f0520fec26247e543bf05a9331bffd8ca/docs/history/pre-eidossr.md)
use the original project names. Version numbers and benchmark results belong
to the projects named in those records. For example, MySRCore 0.1.3
changed how mutation selects variables in November 2026. EidosSRCore
0.1.3 renames its search module and fixes worker dispatch on Julia 1.13.

## Reproducing earlier Julia environments

MySRCore, FormaGPCore and EidosSRCore have distinct package identifiers.
Keep the original Python environment, Julia `Project.toml` and `Manifest.toml`
when reproducing an experiment. Run `using Pkg; Pkg.instantiate()` in the
original Julia project. Replacing the package name in a manifest can select
different code. Open older checkpoints with the package that wrote them.

The [MySRCore repository](https://github.com/TAO-MINGYU/MySRCore.jl) preserves
the registered [v0.3.1 source](https://github.com/TAO-MINGYU/MySRCore.jl/tree/v0.3.1)
and the later v0.3.2 tag.
The Julia package server provides the [MySRCore 0.3.1 source archive](https://pkg.julialang.org/package/65629769-74ff-4293-a07c-ae7483a03f6e/2b4104888d4eab698c2d8d4881a667f6d13d8226).
The [General entry for MySRCore 0.3.1](https://github.com/JuliaRegistries/General/blob/master/M/MySRCore/Versions.toml)
identifies its source tree by the Git hash
`2b4104888d4eab698c2d8d4881a667f6d13d8226`.
The [FormaGPCore archive](https://github.com/TAO-MINGYU/FormaGPCore.jl)
preserves the [registered versions 0.1.0, 0.2.0, 0.3.0 and 0.3.1](https://github.com/JuliaRegistries/General/blob/master/F/FormaGPCore/Versions.toml).
Active development continues in EidosSR and EidosSRCore.jl.

## Upstream attribution

We thank the contributors to PySR and SymbolicRegression.jl.
The [Python source record](VENDORING.md) and
[Julia source record](https://github.com/TAO-MINGYU/EidosSRCore.jl/blob/d68b801f0520fec26247e543bf05a9331bffd8ca/VENDORING.md)
identify the upstream revisions. Each repository retains its `NOTICE`
and `LICENSE` files.
