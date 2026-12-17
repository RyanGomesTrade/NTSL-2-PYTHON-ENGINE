"""Risk engine configuration.

Defines the configurable risk limits and the overall risk engine behavior.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, Optional, Tuple

from .rules import RiskRule


@dataclass
class RiskLimits:
    """Configurable risk limits for the trading session.

    Attributes:
        max_position_size: Max contracts per single symbol.
        max_total_contracts: Max total contracts across all symbols.
        max_exposure_pct: Max gross exposure as fraction of equity
            (2.0 = 200%).
        max_drawdown_pct: Max drawdown from peak equity (20 = 20%).
        max_daily_loss_pct: Max daily realized loss as percentage of
            daily start equity (5 = 5%).
        min_cash: Minimum cash that must remain available.
        max_open_positions: Max number of simultaneously open positions
            (distinct symbols).
        max_volatility: Maximum acceptable volatility for new entries
            (0.03 = 3%).  Zero disables the check.
        min_volatility: Minimum acceptable volatility (0 = disabled).
        max_portfolio_heat_pct: Max portfolio heat as percentage of
            equity (30 = 30%).
        circuit_breaker_dd_pct: Drawdown percentage that triggers the
            circuit breaker, halting all trading (25 = 25%).
            Zero disables the circuit breaker.
        max_correlation: Maximum acceptable correlation between a new
            symbol and existing positions (0.70).  Only enforced when
            a correlation matrix is provided.
        correlations: Optional correlation matrix as a dict of
            (symbol_a, symbol_b) → Decimal in [-1, 1].
    """

    max_position_size: Decimal = Decimal("100")
    max_total_contracts: Decimal = Decimal("200")
    max_exposure_pct: Decimal = Decimal("2.0")
    max_drawdown_pct: Decimal = Decimal("20")
    max_daily_loss_pct: Decimal = Decimal("5")
    min_cash: Decimal = Decimal("0")
    # New limits
    max_open_positions: int = 10
    max_volatility: Decimal = Decimal("0.03")
    min_volatility: Decimal = Decimal("0")
    max_portfolio_heat_pct: Decimal = Decimal("30")
    circuit_breaker_dd_pct: Decimal = Decimal("0")
    max_correlation: Decimal = Decimal("0.70")
    correlations: Optional[Dict[Tuple[str, str], Decimal]] = None

    def __post_init__(self) -> None:
        """Validate limits are non-negative."""
        if self.max_position_size < Decimal("0"):
            raise ValueError("max_position_size must be >= 0")
        if self.max_total_contracts < Decimal("0"):
            raise ValueError("max_total_contracts must be >= 0")
        if self.max_exposure_pct < Decimal("0"):
            raise ValueError("max_exposure_pct must be >= 0")
        if self.max_drawdown_pct < Decimal("0"):
            raise ValueError("max_drawdown_pct must be >= 0")
        if self.max_daily_loss_pct < Decimal("0"):
            raise ValueError("max_daily_loss_pct must be >= 0")
        if self.min_cash < Decimal("0"):
            raise ValueError("min_cash must be >= 0")
        if self.max_open_positions < 1:
            raise ValueError("max_open_positions must be >= 1")
        if self.max_volatility < Decimal("0"):
            raise ValueError("max_volatility must be >= 0")
        if self.max_portfolio_heat_pct < Decimal("0"):
            raise ValueError("max_portfolio_heat_pct must be >= 0")
        if self.circuit_breaker_dd_pct < Decimal("0"):
            raise ValueError("circuit_breaker_dd_pct must be >= 0")
        if not (Decimal("-1") <= self.max_correlation <= Decimal("1")):
            raise ValueError("max_correlation must be in [-1, 1]")


@dataclass
class RiskEngineConfig:
    """Configuration for the :class:`RiskEngine`.

    Attributes:
        limits: The risk limits to enforce.
        enabled: Whether the risk engine is active.  When False, all
            orders pass without evaluation.
        fail_fast: If True, stop at first rejection.  If False, evaluate
            all rules and collect all violations.
    """

    limits: RiskLimits = field(default_factory=RiskLimits)
    enabled: bool = True
    fail_fast: bool = True
