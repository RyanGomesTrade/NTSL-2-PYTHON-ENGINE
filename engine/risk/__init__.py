"""Risk engine for pre-trade order validation and position sizing.

Public API::

    from engine.risk import (
        RiskEngine,
        RiskEngineConfig,
        RiskLimits,
        PositionSizer,
        ATRPositionSizer,
        KellyPositionSizer,
        FixedFractionalSizer,
        FixedRiskSizer,
        VolatilitySizer,
        # Rules (re-exported for backward compatibility)
        RiskRule,
        RiskContext,
        RiskCheckResult,
        RiskLevel,
        MaxPositionSizeRule,
        MaxExposureRule,
        MaxDrawdownRule,
        DailyLossLimitRule,
        MinCashRule,
        MaxContractsPerSymbolRule,
        MaxOpenPositionsRule,
        VolatilityFilterRule,
        PortfolioHeatRule,
        CircuitBreakerRule,
        CorrelationLimitRule,
    )
"""
from .config import RiskEngineConfig, RiskLimits
from .engine import RiskEngine
from .rules import (
    CircuitBreakerRule,
    CorrelationLimitRule,
    DailyLossLimitRule,
    MaxContractsPerSymbolRule,
    MaxDrawdownRule,
    MaxExposureRule,
    MaxOpenPositionsRule,
    MaxPositionSizeRule,
    MinCashRule,
    PortfolioHeatRule,
    RiskCheckResult,
    RiskContext,
    RiskLevel,
    RiskRule,
    VolatilityFilterRule,
)
from .sizing import (
    ATRPositionSizer,
    FixedFractionalSizer,
    FixedRiskSizer,
    KellyPositionSizer,
    PositionSizer,
    SizingContext,
    VolatilitySizer,
)

__all__ = [
    # Engine
    "RiskEngine",
    "RiskEngineConfig",
    "RiskLimits",
    # Rules
    "RiskRule",
    "RiskContext",
    "RiskCheckResult",
    "RiskLevel",
    "MaxPositionSizeRule",
    "MaxExposureRule",
    "MaxDrawdownRule",
    "DailyLossLimitRule",
    "MinCashRule",
    "MaxContractsPerSymbolRule",
    "MaxOpenPositionsRule",
    "VolatilityFilterRule",
    "PortfolioHeatRule",
    "CircuitBreakerRule",
    "CorrelationLimitRule",
    # Sizers
    "PositionSizer",
    "SizingContext",
    "ATRPositionSizer",
    "KellyPositionSizer",
    "FixedFractionalSizer",
    "FixedRiskSizer",
    "VolatilitySizer",
]
