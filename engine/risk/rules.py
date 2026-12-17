"""Risk rules for pre-trade validation.

Each rule is a callable that receives a :class:`RiskContext` and returns a
:class:`RiskCheckResult` indicating whether the order is allowed or rejected.

Rules are designed to be composable: the :class:`RiskEngine` evaluates them
in sequence and short-circuits on the first rejection.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from decimal import Decimal, DivisionByZero, InvalidOperation
from enum import Enum
from typing import Any, Dict, Optional

from ..execution.orders import Order, OrderSide

logger = logging.getLogger(__name__)


class RiskLevel(Enum):
    """Severity level for a risk rule violation.

    - INFO: Informational (always passes).
    - WARNING: Warning condition (order allowed but flagged).
    - REJECT: Hard rejection (order blocked).
    """

    INFO = "info"
    WARNING = "warning"
    REJECT = "reject"


@dataclass
class RiskCheckResult:
    """Result of a single risk rule evaluation.

    Attributes:
        rule_name: Name of the rule that produced this result.
        passed: True if the order passed the check.
        level: Severity level if not passed.
        message: Human-readable explanation.
        current_value: The metric value that was checked.
        limit_value: The limit/threshold that was applied.
    """

    rule_name: str
    passed: bool
    level: RiskLevel = RiskLevel.INFO
    message: str = ""
    current_value: Decimal = Decimal("0")
    limit_value: Decimal = Decimal("0")


@dataclass
class RiskContext:
    """Context passed to each risk rule for evaluation.

    Encapsulates the state of the portfolio at the moment a new order
    is submitted, so rules can evaluate exposure, drawdown, and
    concentration without coupling to the Portfolio class.

    Attributes:
        order: The order being validated.
        current_equity: Current portfolio equity (cash + positions).
        start_equity: Equity at the start of the session/day.
        cash: Available cash.
        current_position_value: Absolute market value of open positions.
        current_position_qty: Absolute quantity of open positions for
            the order's symbol (before this order fills).
        current_exposure: Gross exposure (sum of |position_value|).
        symbol_contracts: Current contracts held in the order's symbol.
        total_contracts: Total contracts across all symbols.
        max_contracts_single: Current max contracts in any single symbol.
        peak_equity: Highest equity reached in the session (for drawdown).
        daily_start_equity: Equity at start of day.
        realized_pnl_today: Realized P&L since start of day.
        reduces_position: True if the order only reduces or fully closes
            the existing position for its symbol (quantity does not
            exceed the current holding), so it can only release cash/
            margin, never require more of it.
    """

    order: Order
    current_equity: Decimal = Decimal("0")
    start_equity: Decimal = Decimal("0")
    cash: Decimal = Decimal("0")
    current_position_value: Decimal = Decimal("0")
    current_position_qty: Decimal = Decimal("0")
    reduces_position: bool = False
    current_exposure: Decimal = Decimal("0")
    symbol_contracts: Decimal = Decimal("0")
    total_contracts: Decimal = Decimal("0")
    max_contracts_single: Decimal = Decimal("0")
    peak_equity: Decimal = Decimal("0")
    daily_start_equity: Decimal = Decimal("0")
    realized_pnl_today: Decimal = Decimal("0")
    # Extended fields for advanced risk rules
    current_volatility: Decimal = Decimal("0")
    open_positions_count: int = 0
    order_price: Decimal = Decimal("0")


class RiskRule(ABC):
    """Abstract base class for pre-trade risk rules.

    Subclasses implement :meth:`evaluate` with the specific logic.
    """

    def __init__(self, name: str) -> None:
        """Initialize the rule.

        Args:
            name: Human-readable rule name (used in results and logs).
        """
        self._name = name

    @property
    def name(self) -> str:
        """Return the rule name."""
        return self._name

    @abstractmethod
    def evaluate(self, ctx: RiskContext) -> RiskCheckResult:
        """Evaluate the rule against the given context.

        Args:
            ctx: The risk context with portfolio state.

        Returns:
            :class:`RiskCheckResult` with pass/fail and details.
        """
        ...


class MaxPositionSizeRule(RiskRule):
    """Reject orders that exceed the maximum position size (in contracts).

    Example::

        rule = MaxPositionSizeRule(max_size=Decimal("10"))
        result = rule.evaluate(ctx)
    """

    def __init__(self, max_size: Decimal = Decimal("100")) -> None:
        """Initialize with the max allowed position size.

        Args:
            max_size: Maximum number of contracts allowed per symbol.
        """
        super().__init__("max_position_size")
        self._max_size = max_size

    def evaluate(self, ctx: RiskContext) -> RiskCheckResult:
        """Check if the order would exceed the max position size."""
        order_qty = ctx.order.quantity
        existing = ctx.symbol_contracts
        # If buying and already long, or selling and already short,
        # the order adds to the position.
        is_flat = ctx.current_position_qty == Decimal("0")
        new_total = (order_qty if is_flat
                     else order_qty + existing)

        # If the order reduces/closes the position, always allow
        is_reducing = (
            (ctx.order.side == OrderSide.SELL and ctx.symbol_contracts > 0)
            or (ctx.order.side == OrderSide.BUY and ctx.symbol_contracts < 0)
        ) if not is_flat else False

        if is_reducing:
            new_total = max(existing - order_qty, Decimal("0"))

        if new_total > self._max_size:
            return RiskCheckResult(
                rule_name=self._name,
                passed=False,
                level=RiskLevel.REJECT,
                message=(
                    f"Position size {new_total} exceeds max {self._max_size}"
                ),
                current_value=new_total,
                limit_value=self._max_size,
            )
        return RiskCheckResult(
            rule_name=self._name,
            passed=True,
            current_value=new_total,
            limit_value=self._max_size,
        )


class MaxExposureRule(RiskRule):
    """Reject orders that would push gross exposure above a fraction of equity.

    Example::

        rule = MaxExposureRule(max_pct=Decimal("2.0"))  # 200% of equity
    """

    def __init__(self, max_pct: Decimal = Decimal("2.0")) -> None:
        """Initialize with max exposure as fraction of equity.

        Args:
            max_pct: Maximum gross exposure as percentage of equity
                (e.g., 2.0 = 200% of equity).
        """
        super().__init__("max_exposure")
        self._max_pct = max_pct

    def evaluate(self, ctx: RiskContext) -> RiskCheckResult:
        """Check if the order would push exposure above the limit."""
        # Use order notional value (quantity * price) for proper exposure.
        # Fall back to quantity if order_price is not set (backward compat).
        if ctx.order_price > Decimal("0"):
            order_notional = ctx.order.quantity * ctx.order_price
        else:
            order_notional = ctx.order.quantity

        new_exposure = ctx.current_exposure + order_notional
        if ctx.current_equity <= Decimal("0"):
            return RiskCheckResult(
                rule_name=self._name,
                passed=False,
                level=RiskLevel.REJECT,
                message="Equity is zero or negative",
                current_value=new_exposure,
                limit_value=self._max_pct,
            )

        exposure_pct = (new_exposure / ctx.current_equity) * Decimal("100")
        max_pct = self._max_pct * Decimal("100")

        if exposure_pct > max_pct:
            return RiskCheckResult(
                rule_name=self._name,
                passed=False,
                level=RiskLevel.REJECT,
                message=(
                    f"Exposure {exposure_pct:.2f}% exceeds max {max_pct:.2f}%"
                ),
                current_value=exposure_pct,
                limit_value=max_pct,
            )
        return RiskCheckResult(
            rule_name=self._name,
            passed=True,
            current_value=exposure_pct,
            limit_value=max_pct,
        )


class MaxDrawdownRule(RiskRule):
    """Reject orders when current drawdown exceeds the maximum allowed.

    Drawdown is measured from the peak equity to current equity.

    Example::

        rule = MaxDrawdownRule(max_drawdown_pct=Decimal("20"))  # 20%
    """

    def __init__(self, max_drawdown_pct: Decimal = Decimal("20")) -> None:
        """Initialize with max drawdown percentage.

        Args:
            max_drawdown_pct: Maximum allowed drawdown as percentage
                (e.g., 20 = 20%).
        """
        super().__init__("max_drawdown")
        self._max_dd_pct = max_drawdown_pct

    def evaluate(self, ctx: RiskContext) -> RiskCheckResult:
        """Check if current drawdown exceeds the limit."""
        if ctx.peak_equity <= Decimal("0"):
            return RiskCheckResult(
                rule_name=self._name,
                passed=True,
                current_value=Decimal("0"),
                limit_value=self._max_dd_pct,
            )

        try:
            dd_pct = (
                (ctx.peak_equity - ctx.current_equity)
                / ctx.peak_equity
                * Decimal("100")
            )
        except (DivisionByZero, InvalidOperation):
            dd_pct = Decimal("0")

        if dd_pct >= self._max_dd_pct:
            return RiskCheckResult(
                rule_name=self._name,
                passed=False,
                level=RiskLevel.REJECT,
                message=(
                    f"Drawdown {dd_pct:.2f}% exceeds max {self._max_dd_pct:.2f}%"
                ),
                current_value=dd_pct,
                limit_value=self._max_dd_pct,
            )
        return RiskCheckResult(
            rule_name=self._name,
            passed=True,
            current_value=dd_pct,
            limit_value=self._max_dd_pct,
        )


class DailyLossLimitRule(RiskRule):
    """Reject orders when daily realized loss exceeds the limit.

    Example::

        rule = DailyLossLimitRule(max_daily_loss_pct=Decimal("5"))  # 5% of start
    """

    def __init__(self, max_daily_loss_pct: Decimal = Decimal("5")) -> None:
        """Initialize with max daily loss as percentage of start-of-day equity.

        Args:
            max_daily_loss_pct: Maximum daily loss as percentage of
                daily_start_equity (e.g., 5 = 5%).
        """
        super().__init__("daily_loss_limit")
        self._max_loss_pct = max_daily_loss_pct

    def evaluate(self, ctx: RiskContext) -> RiskCheckResult:
        """Check if daily realized loss exceeds the limit."""
        if ctx.daily_start_equity <= Decimal("0"):
            return RiskCheckResult(
                rule_name=self._name,
                passed=True,
                current_value=Decimal("0"),
                limit_value=self._max_loss_pct,
            )

        daily_pnl = ctx.realized_pnl_today
        # Loss is negative pnl
        if daily_pnl >= Decimal("0"):
            return RiskCheckResult(
                rule_name=self._name,
                passed=True,
                current_value=Decimal("0"),
                limit_value=self._max_loss_pct,
            )

        loss_pct = abs(daily_pnl) / ctx.daily_start_equity * Decimal("100")
        if loss_pct >= self._max_loss_pct:
            return RiskCheckResult(
                rule_name=self._name,
                passed=False,
                level=RiskLevel.REJECT,
                message=(
                    f"Daily loss {loss_pct:.2f}% exceeds max "
                    f"{self._max_loss_pct:.2f}%"
                ),
                current_value=loss_pct,
                limit_value=self._max_loss_pct,
            )
        return RiskCheckResult(
            rule_name=self._name,
            passed=True,
            current_value=loss_pct,
            limit_value=self._max_loss_pct,
        )


class MinCashRule(RiskRule):
    """Reject orders when available cash is below minimum threshold.

    Example::

        rule = MinCashRule(min_cash=Decimal("1000"))
    """

    def __init__(self, min_cash: Decimal = Decimal("0")) -> None:
        """Initialize with minimum cash requirement.

        Args:
            min_cash: Minimum cash that must remain after the order.
        """
        super().__init__("min_cash")
        self._min_cash = min_cash

    def evaluate(self, ctx: RiskContext) -> RiskCheckResult:
        """Check if cash remains above the threshold."""
        if ctx.reduces_position:
            return RiskCheckResult(
                rule_name=self._name,
                passed=True,
                current_value=ctx.cash,
                limit_value=self._min_cash,
            )
        if ctx.cash < self._min_cash:
            return RiskCheckResult(
                rule_name=self._name,
                passed=False,
                level=RiskLevel.REJECT,
                message=(
                    f"Cash {ctx.cash} below minimum {self._min_cash}"
                ),
                current_value=ctx.cash,
                limit_value=self._min_cash,
            )
        return RiskCheckResult(
            rule_name=self._name,
            passed=True,
            current_value=ctx.cash,
            limit_value=self._min_cash,
        )


class MaxContractsPerSymbolRule(RiskRule):
    """Reject orders that exceed max contracts per single symbol.

    Similar to :class:`MaxPositionSizeRule` but evaluates total
    contracts across all symbols.
    """

    def __init__(self, max_contracts: Decimal = Decimal("50")) -> None:
        """Initialize with max total contracts across all symbols.

        Args:
            max_contracts: Maximum total contracts allowed.
        """
        super().__init__("max_total_contracts")
        self._max_contracts = max_contracts

    def evaluate(self, ctx: RiskContext) -> RiskCheckResult:
        """Check if total contracts exceed the limit."""
        new_total = ctx.total_contracts + ctx.order.quantity
        if new_total > self._max_contracts:
            return RiskCheckResult(
                rule_name=self._name,
                passed=False,
                level=RiskLevel.REJECT,
                message=(
                    f"Total contracts {new_total} exceeds max "
                    f"{self._max_contracts}"
                ),
                current_value=new_total,
                limit_value=self._max_contracts,
            )
        return RiskCheckResult(
            rule_name=self._name,
            passed=True,
            current_value=new_total,
            limit_value=self._max_contracts,
        )


class MaxOpenPositionsRule(RiskRule):
    """Reject orders that would open a new position when too many are open.

    Unlike ``MaxContractsPerSymbolRule`` (which sums contract counts),
    this rule counts the number of *distinct symbols* with non-zero
    positions and blocks new entries once the limit is reached.

    Closing an existing position is always allowed.
    """

    def __init__(self, max_open_positions: int = 5) -> None:
        """Initialize with max number of simultaneously open positions.

        Args:
            max_open_positions: Maximum distinct symbols with open positions.
        """
        super().__init__("max_open_positions")
        self._max_positions = max_open_positions

    def evaluate(self, ctx: RiskContext) -> RiskCheckResult:
        """Check if opening a new position would exceed the limit."""
        # If we already hold the symbol, this order adjusts/closes — allow.
        if ctx.symbol_contracts > Decimal("0"):
            return RiskCheckResult(
                rule_name=self._name,
                passed=True,
                current_value=Decimal(ctx.open_positions_count),
                limit_value=Decimal(self._max_positions),
            )

        # Use the explicit open_positions_count from RiskContext
        # (set by RiskEngine._build_context), not a heuristic.
        open_positions = ctx.open_positions_count

        if open_positions + 1 > self._max_positions:
            return RiskCheckResult(
                rule_name=self._name,
                passed=False,
                level=RiskLevel.REJECT,
                message=(
                    f"Open positions {open_positions + 1} would exceed "
                    f"max {self._max_positions}"
                ),
                current_value=Decimal(open_positions + 1),
                limit_value=Decimal(self._max_positions),
            )
        return RiskCheckResult(
            rule_name=self._name,
            passed=True,
            current_value=Decimal(open_positions),
            limit_value=Decimal(self._max_positions),
        )


class VolatilityFilterRule(RiskRule):
    """Reject orders when current market volatility is outside acceptable range.

    Uses a simple range-based proxy: (High - Low) / Close of the most
    recent bar.  The rule blocks new entries when volatility exceeds
    ``max_volatility`` (e.g., 0.03 = 3%) or falls below
    ``min_volatility`` (e.g., 0.001 = 0.1%).

    When ``current_volatility`` is not provided in the context (i.e.,
    zero), the rule passes silently (no data to evaluate).
    """

    def __init__(
        self,
        max_volatility: Decimal = Decimal("0.03"),
        min_volatility: Decimal = Decimal("0"),
    ) -> None:
        """Initialize with volatility bounds.

        Args:
            max_volatility: Maximum acceptable volatility (fraction, e.g., 0.03 = 3%).
            min_volatility: Minimum acceptable volatility (fraction, 0 = disabled).
        """
        super().__init__("volatility_filter")
        self._max_vol = max_volatility
        self._min_vol = min_volatility

    def evaluate(self, ctx: RiskContext) -> RiskCheckResult:
        """Check if current volatility is within bounds."""
        vol: Decimal = ctx.current_volatility
        if vol <= Decimal("0"):
            # No volatility data — allow by default.
            return RiskCheckResult(
                rule_name=self._name,
                passed=True,
                current_value=Decimal("0"),
                limit_value=self._max_vol,
            )

        if vol > self._max_vol:
            return RiskCheckResult(
                rule_name=self._name,
                passed=False,
                level=RiskLevel.REJECT,
                message=(
                    f"Volatility {vol:.4f} exceeds max {self._max_vol:.4f}"
                ),
                current_value=vol,
                limit_value=self._max_vol,
            )

        if vol < self._min_vol:
            return RiskCheckResult(
                rule_name=self._name,
                passed=False,
                level=RiskLevel.REJECT,
                message=(
                    f"Volatility {vol:.4f} below min {self._min_vol:.4f}"
                ),
                current_value=vol,
                limit_value=self._min_vol,
            )

        return RiskCheckResult(
            rule_name=self._name,
            passed=True,
            current_value=vol,
            limit_value=self._max_vol,
        )


class PortfolioHeatRule(RiskRule):
    """Reject orders when portfolio heat exceeds the maximum allowed.

    Portfolio heat is the sum of |unrealized P&L| / equity across all
    open positions, expressed as a percentage.  It measures how much
    capital is "at risk" at the moment.

    Example::

        rule = PortfolioHeatRule(max_heat_pct=Decimal("30"))  # 30% of equity
    """

    def __init__(self, max_heat_pct: Decimal = Decimal("30")) -> None:
        """Initialize with max portfolio heat percentage.

        Args:
            max_heat_pct: Maximum acceptable portfolio heat (e.g., 30 = 30%).
        """
        super().__init__("portfolio_heat")
        self._max_heat = max_heat_pct

    def evaluate(self, ctx: RiskContext) -> RiskCheckResult:
        """Check if portfolio heat exceeds the limit."""
        if ctx.current_equity <= Decimal("0"):
            return RiskCheckResult(
                rule_name=self._name,
                passed=False,
                level=RiskLevel.REJECT,
                message="Equity is zero or negative",
                current_value=Decimal("0"),
                limit_value=self._max_heat,
            )

        # ``current_position_value`` in RiskContext is the absolute
        # market value of open positions.  Heat = position_value / equity * 100.
        heat_pct = (ctx.current_position_value / ctx.current_equity) * Decimal("100")

        if heat_pct > self._max_heat:
            return RiskCheckResult(
                rule_name=self._name,
                passed=False,
                level=RiskLevel.REJECT,
                message=(
                    f"Portfolio heat {heat_pct:.2f}% exceeds max "
                    f"{self._max_heat:.2f}%"
                ),
                current_value=heat_pct,
                limit_value=self._max_heat,
            )
        return RiskCheckResult(
            rule_name=self._name,
            passed=True,
            current_value=heat_pct,
            limit_value=self._max_heat,
        )


class CircuitBreakerRule(RiskRule):
    """Halt all trading when cumulative losses trigger a circuit breaker.

    The circuit breaker triggers when the total drawdown from peak
    equity exceeds ``halt_drawdown_pct``.  Once triggered, ALL orders
    are rejected until the breaker is explicitly reset.

    Example::

        rule = CircuitBreakerRule(halt_drawdown_pct=Decimal("25"))
        # After 25% drawdown, all trading stops.
    """

    def __init__(self, halt_drawdown_pct: Decimal = Decimal("25")) -> None:
        """Initialize with the drawdown threshold for halting.

        Args:
            halt_drawdown_pct: Drawdown percentage that triggers the
                circuit breaker (e.g., 25 = 25%).
        """
        super().__init__("circuit_breaker")
        self._halt_dd = halt_drawdown_pct
        self._tripped = False

    @property
    def is_tripped(self) -> bool:
        """True if the circuit breaker has been triggered."""
        return self._tripped

    def reset(self) -> None:
        """Reset the circuit breaker (allow trading again)."""
        self._tripped = False
        logger.info("Circuit breaker reset")

    def evaluate(self, ctx: RiskContext) -> RiskCheckResult:
        """Check if the circuit breaker should trip or is already tripped."""
        if self._tripped:
            return RiskCheckResult(
                rule_name=self._name,
                passed=False,
                level=RiskLevel.REJECT,
                message="Circuit breaker tripped — all trading halted",
                current_value=Decimal("0"),
                limit_value=self._halt_dd,
            )

        if ctx.peak_equity <= Decimal("0"):
            return RiskCheckResult(
                rule_name=self._name,
                passed=True,
                current_value=Decimal("0"),
                limit_value=self._halt_dd,
            )

        try:
            dd_pct = (
                (ctx.peak_equity - ctx.current_equity)
                / ctx.peak_equity
                * Decimal("100")
            )
        except (DivisionByZero, InvalidOperation):
            dd_pct = Decimal("0")

        if dd_pct >= self._halt_dd:
            self._tripped = True
            logger.critical(
                "Circuit breaker TRIPPED: drawdown %.2f%% >= %.2f%%",
                dd_pct, self._halt_dd,
            )
            return RiskCheckResult(
                rule_name=self._name,
                passed=False,
                level=RiskLevel.REJECT,
                message=(
                    f"Circuit breaker tripped: drawdown {dd_pct:.2f}% "
                    f">= {self._halt_dd:.2f}%"
                ),
                current_value=dd_pct,
                limit_value=self._halt_dd,
            )

        return RiskCheckResult(
            rule_name=self._name,
            passed=True,
            current_value=dd_pct,
            limit_value=self._halt_dd,
        )


class CorrelationLimitRule(RiskRule):
    """Reject new positions that are too correlated with existing ones.

    When a new order would open a position in a symbol that has
    historically high correlation (above ``max_correlation``) with an
    already-held symbol, the order is rejected to avoid concentrated
    risk.

    The correlation matrix is provided externally (as a dict of
    symbol pairs to correlation values) — the rule does not compute
    correlations itself.

    Example::

        correlations = {
            ("WDO", "WIN"): Decimal("0.85"),
            ("WDO", "WSP"): Decimal("0.30"),
        }
        rule = CorrelationLimitRule(
            max_correlation=Decimal("0.70"),
            correlations=correlations,
        )
    """

    def __init__(
        self,
        max_correlation: Decimal = Decimal("0.70"),
        correlations: Optional[dict] = None,
    ) -> None:
        """Initialize with max acceptable correlation and a matrix.

        Args:
            max_correlation: Maximum acceptable correlation between
                the new symbol and any existing position.
            correlations: Dict mapping (symbol_a, symbol_b) tuples to
                Decimal correlation values in [-1, 1].
        """
        super().__init__("correlation_limit")
        self._max_corr = max_correlation
        self._correlations = correlations or {}

    def evaluate(self, ctx: RiskContext) -> RiskCheckResult:
        """Check if the new symbol is too correlated with existing positions."""
        # If no existing positions, allow
        if ctx.total_contracts <= Decimal("0"):
            return RiskCheckResult(
                rule_name=self._name,
                passed=True,
                current_value=Decimal("0"),
                limit_value=self._max_corr,
            )

        # If we already hold this symbol, it's an adjust/close — allow
        if ctx.symbol_contracts > Decimal("0"):
            return RiskCheckResult(
                rule_name=self._name,
                passed=True,
                current_value=Decimal("0"),
                limit_value=self._max_corr,
            )

        new_symbol = ctx.order.symbol
        max_found = Decimal("0")

        # Check correlation against all known pairs
        for (sym_a, sym_b), corr in self._correlations.items():
            if sym_a == new_symbol or sym_b == new_symbol:
                other = sym_b if sym_a == new_symbol else sym_a
                # Only matters if we hold the 'other' symbol
                # (we check symbol_contracts, but we'd need per-symbol
                # position data — approximate by checking total_contracts > 0)
                if ctx.total_contracts > Decimal("0"):
                    abs_corr = abs(corr)
                    if abs_corr > max_found:
                        max_found = abs_corr

        if max_found > self._max_corr:
            return RiskCheckResult(
                rule_name=self._name,
                passed=False,
                level=RiskLevel.REJECT,
                message=(
                    f"Correlation {max_found:.2f} exceeds max "
                    f"{self._max_corr:.2f}"
                ),
                current_value=max_found,
                limit_value=self._max_corr,
            )

        return RiskCheckResult(
            rule_name=self._name,
            passed=True,
            current_value=max_found,
            limit_value=self._max_corr,
        )