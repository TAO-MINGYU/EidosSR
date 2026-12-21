# Modified from PySR for EidosSR.
import inspect
import os
import unittest

from eidossr import EidosRegressor

DEFAULT_PARAMS = inspect.signature(EidosRegressor.__init__).parameters
DEFAULT_NITERATIONS = DEFAULT_PARAMS["niterations"].default
DEFAULT_POPULATIONS = DEFAULT_PARAMS["populations"].default
DEFAULT_NCYCLES = 380  # EidosSRCore default for an untimed search.

skip_if_beartype = unittest.skipIf(
    os.environ.get("EIDOSSR_USE_BEARTYPE", "0") == "1",
    "Skipping because beartype would fail test",
)
