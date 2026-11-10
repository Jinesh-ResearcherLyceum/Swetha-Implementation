"""Explainable Extreme-Tail Guidance (X-ETG) nowcasting package."""

from src.xetg.atlas import IncrementAtlas, FieldReconstructor
from src.xetg.physics import AttributionScorer, PhysicsConsistencyScorer, PhysicalAdmissibilityChecker
from src.xetg.gates import RetentionGate, ReliabilityGate
from src.xetg.forecasting import XETGPipeline
from src.xetg.severity import SeverityEstimator
from src.xetg.uncertainty import RHDEUncertaintyDescriptor
from src.xetg.normalization import StandardNormalizer

__all__ = [
    "IncrementAtlas",
    "FieldReconstructor",
    "AttributionScorer",
    "PhysicsConsistencyScorer",
    "PhysicalAdmissibilityChecker",
    "RetentionGate",
    "ReliabilityGate",
    "XETGPipeline",
    "SeverityEstimator",
    "RHDEUncertaintyDescriptor",
    "StandardNormalizer",
]
