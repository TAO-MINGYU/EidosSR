# Modified from PySR for EidosSR.
from __future__ import annotations

import logging
import os

eidossr_logger = logging.getLogger("eidossr")
eidossr_logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
eidossr_logger.addHandler(handler)

if os.environ.get("EIDOSSR_USE_BEARTYPE", "0") == "1":
    from beartype.claw import beartype_this_package

    beartype_this_package()

# This must be imported as early as possible to prevent
# library linking issues caused by numpy/pytorch/etc. importing
# old libraries:
from .julia_import import jl, EidosSRCore, SearchEngine, SymbolicRegression  # isort:skip

from . import sklearn_monkeypatch
from .deprecated import best, best_callable, best_row, best_tex, install
from .export_jax import sympy2jax
from .export_torch import sympy2torch
from .expression_specs import (
    AbstractExpressionSpec,
    ExpressionSpec,
    TemplateExpressionSpec,
)
from .feat_engine import FEATLikeFeatureEngineer, FeatureBundleProposal
from .feature_engineering import (
    CompositionOperator,
    DecompositionProposal,
    FEATEngineConfig,
    FeatureComplexitySpec,
    FeatureDimensionSpec,
    FeatureEngineeringConfig,
    FeatureNode,
    FeatureProposal,
    SurrogateEngineConfig,
    SurrogateFeatureEngineer,
)
from .julia_extensions import load_all_packages
from .logger_specs import AbstractLoggerSpec, TensorBoardLoggerSpec
from .mutations import (
    AbstractMutation,
    AddNodeMutation,
    BacksolveMutation,
    ConstantMutation,
    DeleteNodeMutation,
    DoNothingMutation,
    FeatureMutation,
    InsertNodeMutation,
    OperatorMutation,
    OptimizeMutation,
    RandomizeMutation,
    RotateTreeMutation,
    SimplifyMutation,
    SwapOperandsMutation,
)
from .plugins import (
    AbstractPlugin,
    AdaptiveMutationWeightsPlugin,
    AdaptiveParsimonyPlugin,
    MutationBurstPlugin,
    SimulatedAnnealingPlugin,
)
from .sr import EidosRegressor

__upstream_package__ = "PySR"

# Identify this source checkout even when another editable distribution's
# metadata is visible. Keep synchronized with pyproject.toml and wheel metadata.
__version__ = "0.1.3"

__all__ = [
    "AbstractExpressionSpec",
    "AbstractLoggerSpec",
    "AbstractMutation",
    "AbstractPlugin",
    "AdaptiveMutationWeightsPlugin",
    "AdaptiveParsimonyPlugin",
    "AddNodeMutation",
    "BacksolveMutation",
    "CompositionOperator",
    "ConstantMutation",
    "DecompositionProposal",
    "DeleteNodeMutation",
    "DoNothingMutation",
    "ExpressionSpec",
    "FEATEngineConfig",
    "FEATLikeFeatureEngineer",
    "FeatureBundleProposal",
    "FeatureComplexitySpec",
    "FeatureDimensionSpec",
    "FeatureEngineeringConfig",
    "FeatureMutation",
    "FeatureNode",
    "FeatureProposal",
    "InsertNodeMutation",
    "MutationBurstPlugin",
    "EidosSRCore",
    "EidosRegressor",
    "OperatorMutation",
    "OptimizeMutation",
    "RandomizeMutation",
    "RotateTreeMutation",
    "SimplifyMutation",
    "SimulatedAnnealingPlugin",
    "SurrogateEngineConfig",
    "SurrogateFeatureEngineer",
    "SwapOperandsMutation",
    "SearchEngine",
    "SymbolicRegression",
    "TemplateExpressionSpec",
    "TensorBoardLoggerSpec",
    "__upstream_package__",
    "__version__",
    "best",
    "best_callable",
    "best_row",
    "best_tex",
    "install",
    "jl",
    "load_all_packages",
    "sklearn_monkeypatch",
    "sympy2jax",
    "sympy2torch",
]
