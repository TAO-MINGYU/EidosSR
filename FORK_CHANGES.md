# EidosSR fork changes

EidosSR builds on [PySR](VENDORING.md). It provides the `eidossr` package
and command-line interface, the `EidosRegressor` estimator, and a JuliaPkg
configuration for EidosSRCore.

## EidosSR 0.1.0 — 2026-12-21

Mingyu Tao adapted FormaGP 0.1.0 for the new package. This transition
preserved the search algorithm. Subsequent releases updated Julia startup,
prediction, equation export, and checkpoint handling.

See the [project history](PROJECT_HISTORY.md) and
[earlier development records](docs/history/pre-eidossr.md) for the original
project names, releases, and changes inherited from MySR and FormaGP.

## Modified files

eidossr/juliapkg.json was modified from the PySR distribution for EidosSR.
