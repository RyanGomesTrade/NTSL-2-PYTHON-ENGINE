"""Position sizing strategies for the risk engine.

Position sizers compute the optimal number of contracts for a new order
based on risk parameters, account equity, and market conditions.  They
are used both by Python strategies and by the NTSL runtime (via the
integration layer) to ensure consistent sizing logic across all
strategy types.

Architecture::

    PositionSizer (ABC)
        ├─ ATRPositionSizer
        ├─ KellyPositionSizer
        ├─ FixedFractionalSizer
        ├─ FixedRiskSizer
        └─ VolatilitySizer

Each sizer implements :meth:`calculate_size` which returns the
recommended position size in contracts (as a Decimal, rounded down
to the nearest integer).
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from decimal import Decimal, DivisionByZero, InvalidOperation
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class SizingContext:
    """Context for position sizing calculations.

    Encapsulates all inputs needed by position sizers.

    Attributes:
        equity: Current account equity.
        risk_per_trade: Risk per trade as a fraction of equity
            (e.g., 0.01 = 1%).  Used by FixedFractional and Kelly.
        entry_price: Entry price of the instrument.
        stop_loss_price: Stop-loss price (for risk-based sizing).
        atr: Current Average True Range value (for ATR sizing).
        contract_size: Multiplier per contract (e.g., 1 for mini,
            5 for full-sized index futures).
        volatility: Current volatility as a fraction (e.g., 0.02 = 2%).
            Used by VolatilitySizer.
        win_rate: Historical win rate (0-1).  Used by Kelly.
        avg_win: Average win in currency.  Used by Kelly.
        avg_loss: Average loss in currency (positive value).  Used by Kelly.
        max_size: Maximum position size cap (contracts).  All sizers
            respect this limit.
        min_size: Minimum position size (contracts).  Defaults to 1.
    """

    equity: Decimal = Decimal("100000")
    risk_per_trade: Decimal = Decimal("0.01")
    entry_price: Decimal = Decimal("0")
    stop_loss_price: Decimal = Decimal("0")
    atr: Decimal = Decimal("0")
    contract_size: Decimal = Decimal("1")
    volatility: Decimal = Decimal("0")
    win_rate: Decimal = Decimal("0")
    avg_win: Decimal = Decimal("0")
    avg_loss: Decimal = Decimal("0")
    max_size: Decimal = Decimal("100")
    min_size: Decimal = Decimal("1")


class PositionSizer(ABC):
    """Abstract base class for position sizing strategies.

    Subclasses implement :meth:`calculate_size` to compute the
    recommended position size in contracts.

    All sizers return an integer-like Decimal (rounded down) that is
    clamped to [min_size, max_size].
    """

    def __init__(self, name: str) -> None:
        """Initialize the sizer.

        Args:
            name: Human-readable sizer name.
        """
        self._name = name

    @property
    def name(self) -> str:
        """Return the sizer name."""
        return self._name

    @abstractmethod
    def calculate_size(self, ctx: SizingContext) -> Decimal:
        """Calculate the recommended position size.

        Args:
            ctx: Sizing context with account and market data.

        Returns:
            Position size in contracts (Decimal, clamped to
            [min_size, max_size]).
        """
        ...

    @staticmethod
    def _clamp(
        size: Decimal,
        ctx: SizingContext,
    ) -> Decimal:
        """Clamp the computed size to [min_size, max_size].

        Also rounds down to the nearest integer and ensures the result
        is non-negative.

        Args:
            size: Raw computed size.
            ctx: Sizing context with min/max bounds.

        Returns:
            Clamped, floored size as Decimal.
        """
        if size < Decimal("0"):
            size = Decimal("0")
        # Floor to integer
        floored = size.to_integral_value(rounding="ROUND_DOWN")
        if floored < ctx.min_size:
            return ctx.min_size
        if floored > ctx.max_size:
            return ctx.max_size
        return floored


class ATRPositionSizer(PositionSizer):
    """Size positions based on Average True Range (ATR).

    The ATR sizer computes position size as:

        size = (equity * risk_per_trade) / (atr * contract_size)

    This ensures that each trade risks a fixed fraction of equity,
    with the stop distance derived from ATR.

    Example::

        sizer = ATRPositionSizer()
        ctx = SizingContext(
            equity=Decimal("100000"),
            risk_per_trade=Decimal("0.01"),
            atr=Decimal("500"),
            contract_size=Decimal("1"),
        )
        size = sizer.calculate_size(ctx)  # 2 contracts
    """

    def __init__(self) -> None:
        super().__init__("atr_sizer")

    def calculate_size(self, ctx: SizingContext) -> Decimal:
        """Calculate position size using ATR-based risk."""
        if ctx.atr <= Decimal("0") or ctx.contract_size <= Decimal("0"):
            logger.warning("ATR sizer: atr and contract_size must be > 0")
            return ctx.min_size

        risk_amount = ctx.equity * ctx.risk_per_trade
        risk_per_contract = ctx.atr * ctx.contract_size

        try:
            size = risk_amount / risk_per_contract
        except (DivisionByZero, InvalidOperation):
            return ctx.min_size

        return self._clamp(size, ctx)


class KellyPositionSizer(PositionSizer):
    """Size positions using the Kelly Criterion.

    The Kelly fraction is:

        f* = (win_rate * avg_win - (1 - win_rate) * avg_loss) / avg_win

    Position size:

        size = (equity * f * risk_per_trade) / (avg_loss * contract_size)

    A Kelly fraction cap (default 0.25 = quarter-Kelly) is applied to
    avoid over-leverage in practice.

    Example::

        sizer = KellyPositionSizer(kelly_cap=Decimal("0.25"))
        ctx = SizingContext(
            equity=Decimal("100000"),
            win_rate=Decimal("0.55"),
            avg_win=Decimal("800"),
            avg_loss=Decimal("400"),
            contract_size=Decimal("1"),
        )
        size = sizer.calculate_size(ctx)
    """

    def __init__(self, kelly_cap: Decimal = Decimal("0.25")) -> None:
        """Initialize with a Kelly fraction cap.

        Args:
            kelly_cap: Maximum Kelly fraction (e.g., 0.25 = quarter-Kelly).
        """
        super().__init__("kelly_sizer")
        self._kelly_cap = kelly_cap

    def calculate_size(self, ctx: SizingContext) -> Decimal:
        """Calculate position size using Kelly Criterion."""
        if (
            ctx.avg_win <= Decimal("0")
            or ctx.avg_loss <= Decimal("0")
            or ctx.win_rate <= Decimal("0")
            or ctx.win_rate >= Decimal("1")
        ):
            logger.warning("Kelly sizer: insufficient or invalid statistics")
            return ctx.min_size

        loss_rate = Decimal("1") - ctx.win_rate
        try:
            kelly_f = (
                ctx.win_rate * ctx.avg_win - loss_rate * ctx.avg_loss
            ) / ctx.avg_win
        except (DivisionByZero, InvalidOperation):
            return ctx.min_size

        # Apply Kelly cap
        if kelly_f > self._kelly_cap:
            kelly_f = self._kelly_cap
        if kelly_f <= Decimal("0"):
            return ctx.min_size

        # Size = fraction of equity, risking avg_loss per contract
        risk_amount = ctx.equity * kelly_f * ctx.risk_per_trade
        try:
            size = risk_amount / ctx.avg_loss
        except (DivisionByZero, InvalidOperation):
            return ctx.min_size

        return self._clamp(size, ctx)


class FixedFractionalSizer(PositionSizer):
    """Size positions using fixed fractional risk.

    Each trade risks a fixed fraction of equity, with the stop distance
    defined by entry and stop-loss prices:

        size = (equity * risk_per_trade) / (risk_per_contract)

    where ``risk_per_contract = |entry - stop| * contract_size``.

    Example::

        sizer = FixedFractionalSizer()
        ctx = SizingContext(
            equity=Decimal("100000"),
            risk_per_trade=Decimal("0.01"),
            entry_price=Decimal("105000"),
            stop_loss_price=Decimal("104000"),
            contract_size=Decimal("1"),
        )
        size = sizer.calculate_size(ctx)  # 1 contract
    """

    def __init__(self) -> None:
        super().__init__("fixed_fractional_sizer")

    def calculate_size(self, ctx: SizingContext) -> Decimal:
        """Calculate position size using fixed fractional risk."""
        if ctx.entry_price <= Decimal("0") or ctx.stop_loss_price <= Decimal("0"):
            logger.warning("FixedFractional sizer: entry and stop prices required")
            return ctx.min_size

        risk_per_contract = abs(
            ctx.entry_price - ctx.stop_loss_price
        ) * ctx.contract_size

        if risk_per_contract <= Decimal("0"):
            return ctx.min_size

        risk_amount = ctx.equity * ctx.risk_per_trade

        try:
            size = risk_amount / risk_per_contract
        except (DivisionByZero, InvalidOperation):
            return ctx.min_size

        return self._clamp(size, ctx)


class FixedRiskSizer(PositionSizer):
    """Size positions using a fixed dollar risk amount.

    Unlike FixedFractional (which risks a percentage of equity),
    FixedRisk uses a fixed currency amount per trade:

        size = fixed_risk / (|entry - stop| * contract_size)

    Example::

        sizer = FixedRiskSizer(fixed_risk=Decimal("500"))
        ctx = SizingContext(
            entry_price=Decimal("105000"),
            stop_loss_price=Decimal("104000"),
            contract_size=Decimal("1"),
        )
        size = sizer.calculate_size(ctx)  # 0 → clamped to min_size
    """

    def __init__(self, fixed_risk: Decimal = Decimal("500")) -> None:
        """Initialize with a fixed risk amount per trade.

        Args:
            fixed_risk: Fixed risk per trade in currency units.
        """
        super().__init__("fixed_risk_sizer")
        self._fixed_risk = fixed_risk

    def calculate_size(self, ctx: SizingContext) -> Decimal:
        """Calculate position size using fixed dollar risk."""
        if ctx.entry_price <= Decimal("0") or ctx.stop_loss_price <= Decimal("0"):
            logger.warning("FixedRisk sizer: entry and stop prices required")
            return ctx.min_size

        risk_per_contract = abs(
            ctx.entry_price - ctx.stop_loss_price
        ) * ctx.contract_size

        if risk_per_contract <= Decimal("0"):
            return ctx.min_size

        try:
            size = self._fixed_risk / risk_per_contract
        except (DivisionByZero, InvalidOperation):
            return ctx.min_size

        return self._clamp(size, ctx)


class VolatilitySizer(PositionSizer):
    """Size positions inversely proportional to market volatility.

    Higher volatility → smaller position; lower volatility → larger
    position.  The size is computed as:

        size = (equity * risk_per_trade) / (volatility * entry_price * contract_size)

    This normalizes risk across different volatility regimes.

    Example::

        sizer = VolatilitySizer()
        ctx = SizingContext(
            equity=Decimal("100000"),
            risk_per_trade=Decimal("0.01"),
            volatility=Decimal("0.02"),  # 2% daily vol
            entry_price=Decimal("105000"),
            contract_size=Decimal("1"),
        )
        size = sizer.calculate_size(ctx)  # ~0 contracts → clamped to min
    """

    def __init__(self) -> None:
        super().__init__("volatility_sizer")

    def calculate_size(self, ctx: SizingContext) -> Decimal:
        """Calculate position size using volatility-based sizing."""
        if (
            ctx.volatility <= Decimal("0")
            or ctx.entry_price <= Decimal("0")
            or ctx.contract_size <= Decimal("0")
        ):
            logger.warning("Volatility sizer: volatility, entry_price, and contract_size required")
            return ctx.min_size

        vol_dollar = ctx.volatility * ctx.entry_price * ctx.contract_size
        risk_amount = ctx.equity * ctx.risk_per_trade

        try:
            size = risk_amount / vol_dollar
        except (DivisionByZero, InvalidOperation):
            return ctx.min_size

        return self._clamp(size, ctx)
