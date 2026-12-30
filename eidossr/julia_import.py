# Modified from PySR for EidosSR.
import os
import shutil
import sys
import warnings
from importlib import import_module
from types import ModuleType
from typing import cast

from .julia_registry_helpers import try_with_registry_fallback

if "juliacall" in sys.modules:
    warnings.warn(
        "juliacall module already imported. "
        "Make sure that you have set the environment variable `PYTHON_JULIACALL_HANDLE_SIGNALS=yes` to avoid segfaults. "
        "Also note that EidosSR will not be able to configure `PYTHON_JULIACALL_THREADS` or `PYTHON_JULIACALL_OPTLEVEL` for you."
    )
else:
    # Required to avoid segfaults (https://juliapy.github.io/PythonCall.jl/dev/faq/)
    if os.environ.get("PYTHON_JULIACALL_HANDLE_SIGNALS", "yes") != "yes":
        warnings.warn(
            "PYTHON_JULIACALL_HANDLE_SIGNALS environment variable is set to something other than 'yes' or ''. "
            + "You will experience segfaults if running with multithreading."
        )

    if os.environ.get("PYTHON_JULIACALL_THREADS", "auto") != "auto":
        warnings.warn(
            "PYTHON_JULIACALL_THREADS environment variable is set to something other than 'auto', "
            "so EidosSR was not able to set it. You may wish to set it to `'auto'` for full use "
            "of your CPU."
        )

    for k, default in (
        ("PYTHON_JULIACALL_HANDLE_SIGNALS", "yes"),
        ("PYTHON_JULIACALL_THREADS", "auto"),
        ("PYTHON_JULIACALL_OPTLEVEL", "3"),
    ):
        os.environ[k] = os.environ.get(k, default)


autoload_extensions = os.environ.get("EIDOSSR_AUTOLOAD_EXTENSIONS")
if autoload_extensions is not None:
    os.environ["PYTHON_JULIACALL_AUTOLOAD_IPYTHON_EXTENSION"] = autoload_extensions


def _import_juliacall():
    if (
        "juliacall" in sys.modules
        or any(
            f"PYTHON_JULIACALL_{key}" in os.environ
            for key in ("EXE", "PROJECT", "BINDIR")
        )
        or any(
            f"juliacall-{key}" in sys._xoptions for key in ("exe", "project", "home")
        )
    ):
        return import_module("juliacall")

    import juliapkg

    executable = juliapkg.executable()
    path = shutil.which(executable) or executable
    resolved = os.path.realpath(path)
    if resolved == os.path.abspath(path):
        return import_module("juliacall")

    project = juliapkg.project()
    os.environ["PYTHON_JULIACALL_EXE"] = resolved
    os.environ["PYTHON_JULIACALL_PROJECT"] = project
    try:
        return import_module("juliacall")
    finally:
        os.environ.pop("PYTHON_JULIACALL_PROJECT", None)
        os.environ.pop("PYTHON_JULIACALL_EXE", None)


try_with_registry_fallback(_import_juliacall)


from juliacall import AnyValue, VectorValue  # type: ignore  # noqa: F401
from juliacall import Main as jl  # type: ignore

jl = cast(ModuleType, jl)


jl_version = (jl.VERSION.major, jl.VERSION.minor, jl.VERSION.patch)

jl.seval("using EidosSRCore")
EidosSRCore = jl.EidosSRCore
# Source previews may still select the 0.1.2 backend pinned by JuliaPkg.
_engine_name = "SearchEngine" if jl.seval("isdefined(EidosSRCore, :SearchEngine)") else "SymbolicRegression"
SearchEngine = getattr(EidosSRCore, _engine_name)
SymbolicRegression = SearchEngine  # Public Python alias for existing clients.

jl.seval(f"using EidosSRCore.{_engine_name}: D, less, greater_equal, less_equal")
jl.seval(f"using EidosSRCore.{_engine_name}: plus, sub, mult, div, pow")

jl.seval("using Pkg: Pkg")
Pkg = jl.Pkg
