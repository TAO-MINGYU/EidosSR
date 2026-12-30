"""Check the Julia module used by the Python frontend."""

import eidossr
from eidossr import EidosSRCore, SearchEngine, jl


def test_engine_identity():
    assert eidossr.SymbolicRegression is SearchEngine
    assert jl.seval("parentmodule(EidosSRCore.equation_search)") == SearchEngine
    if jl.seval('pkgversion(EidosSRCore) >= v"0.1.3"'):
        assert EidosSRCore.SearchEngine == SearchEngine
        assert jl.seval("nameof(EidosSRCore.SearchEngine) == :SearchEngine")
        assert jl.seval("!Base.isexported(EidosSRCore, :SymbolicRegression)")
