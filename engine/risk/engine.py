"""Risk engine for pre-trade order validation.

Evaluates incoming orders against a set of :class:`RiskRule` instances
before they reach the execution engine.  Short-circuits on the first
rejection (configurable via ``fail_fast``).

Architecture::

    Order ──► RiskEngine.validate(order, portfolio) ──► RiskCheckResult
                                                         ├─ OK: forward to ExecutionEngine
                                                         └─ REJECT: block + log
"""
from __future__ import annotations

import logging
from decimal import Decimal
from typing import List, Optional

from ..execution.orders import Order, OrderSide
from ..execution.portfolio import Portfolio
from .config import RiskEngineConfig, RiskLimits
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

logger = logging.getLogger(__name__)


class RiskEngine:
    """Pre-trade risk validation engine.

    Holds a list of risk rules and evaluates each one against the
    portfolio state before an order is sent to the execution engine.

    Example::

        from engine.risk import RiskEngine, RiskEngineConfig, RiskLimits
        from decimal import Decimal

        limits = RiskLimits(
            max_position_size=Decimal("10"),
            max_drawdown_pct=Decimal("15"),
        )
        config = RiskEngineConfig(limits=limits)
        risk = RiskEngine(config)

        result = risk.validate(order, portfolio)
        if result.passed:
            execution_engine.submit_order(order)
        else:
            logger.warning(f"Order rejected: {result}")
    """

    def __init__(self, config: Optional[RiskEngineConfig] = None) -> None:
        """Initialize the risk engine with rules derived from config.

        Args:
            config: Risk engine configuration.  If None, default limits
                are used.
        """
        self._config = config or RiskEngineConfig()
        self._rules: List[RiskRule] = self._build_rules()

    @property
    def config(self) -> RiskEngineConfig:
        """Return the risk engine configuration."""
        return self._config

    @property
    def rules(self) -> List[RiskRule]:
        """Return the list of registered risk rules."""
        return list(self._rules)

    def add_rule(self, rule: RiskRule) -> None:
        """Append a custom risk rule to the engine.

        Args:
            rule: The risk rule to add (after the built-in rules).
        """
        self._rules.append(rule)

    def _build_rules(self) -> List[RiskRule]:
        """Build the default rule set from the configured limits."""
        limits: RiskLimits = self._config.limits
        rules: List[RiskRule] = [
            MaxPositionSizeRule(max_size=limits.max_position_size),
            MaxContractsPerSymbolRule(max_contracts=limits.max_total_contracts),
            MaxExposureRule(max_pct=limits.max_exposure_pct),
            MaxDrawdownRule(max_drawdown_pct=limits.max_drawdown_pct),
            DailyLossLimitRule(max_daily_loss_pct=limits.max_daily_loss_pct),
            MinCashRule(min_cash=limits.min_cash),
            MaxOpenPositionsRule(max_open_positions=limits.max_open_positions),
            PortfolioHeatRule(max_heat_pct=limits.max_portfolio_heat_pct),
            VolatilityFilterRule(
                max_volatility=limits.max_volatility,
                min_volatility=limits.min_volatility,
            ),
        ]

        # Circuit breaker (optional — only if threshold > 0)
        if limits.circuit_breaker_dd_pct > Decimal("0"):
            rules.append(
                CircuitBreakerRule(halt_drawdown_pct=limits.circuit_breaker_dd_pct)
            )

        # Correlation limit (optional — only if correlation matrix provided)
        if limits.correlations:
            rules.append(
                CorrelationLimitRule(
                    max_correlation=limits.max_correlation,
                    correlations=limits.correlations,
                )
            )

        return rules

    def validate(self, order: Order, portfolio: Portfolio) -> RiskCheckResult:
        """Validate an order against all risk rules.

        Args:
            order: The order to validate.
            portfolio: Current portfolio state.

        Returns:
            :class:`RiskCheckResult` for the overall evaluation.  If
            ``fail_fast`` is True, returns the first failure.  If all
            rules pass, returns a single positive result.  If
            ``fail_fast`` is False and multiple rules fail, returns the
            first failure (most severe).
        """
        if not self._config.enabled:
            return RiskCheckResult(
                rule_name="risk_engine",
                passed=True,
                level=RiskLevel.INFO,
                message="Risk engine disabled",
            )

        ctx = self._build_context(order, portfolio)

        first_failure: Optional[RiskCheckResult] = None

        for rule in self._rules:
            result = rule.evaluate(ctx)
            if not result.passed:
                logger.warning(
                    "Risk rule %s rejected order: %s",
                    rule.name, result.message,
                )
                if first_failure is None:
                    first_failure = result
                if self._config.fail_fast:
                    return result

        if first_failure is not None:
            return first_failure

        return RiskCheckResult(
            rule_name="risk_engine",
            passed=True,
            level=RiskLevel.INFO,
            message="All risk checks passed",
        )

    @staticmethod
    def _build_context(order: Order, portfolio: Portfolio) -> RiskContext:
        """Build a :class:`RiskContext` from the portfolio state.

        Args:
            order: The order being validated.
            portfolio: Current portfolio.

        Returns:
            RiskContext populated with current portfolio metrics.
        """
        equity = portfolio.equity
        cash = portfolio._cash

        # Get positions
        positions = list(portfolio.position_manager.get_all_positions().values())

        total_contracts = Decimal("0")
        symbol_contracts = Decimal("0")
        max_contracts_single = Decimal("0")
        current_exposure = Decimal("0")
        current_position_value = Decimal("0")
        open_positions_count = 0

        for pos in positions:
            qty_abs = abs(pos.quantity)
            total_contracts += qty_abs
            if pos.symbol == order.symbol:
                symbol_contracts = pos.quantity  # signed
            if qty_abs > 0:
                open_positions_count += 1
            if qty_abs > max_contracts_single:
                max_contracts_single = qty_abs
            # Use notional value for exposure (|qty| * price)
            if hasattr(pos, 'entry_price') and pos.entry_price:
                current_exposure += qty_abs * pos.entry_price
            else:
                current_exposure += qty_abs
            if pos.unrealized_pnl:
                current_position_value += abs(pos.unrealized_pnl)

        # Peak equity for drawdown (use start equity as initial peak)
        start_equity = portfolio.initial_cash
        peak_equity = max(start_equity, equity)

        # Order price (for exposure calculation)
        order_price = Decimal("0")
        if hasattr(order, 'price') and order.price:
            order_price = order.price
        elif hasattr(order, 'limit_price') and order.limit_price:
            order_price = order.limit_price

        # Does this order only reduce/close the existing position (never
        # increase net exposure)? symbol_contracts is signed here (before
        # being stored abs() below), so this must be computed now.
        reduces_position = (
            (symbol_contracts > 0 and order.side == OrderSide.SELL and order.quantity <= symbol_contracts)
            or (symbol_contracts < 0 and order.side == OrderSide.BUY and order.quantity <= abs(symbol_contracts))
        )

        return RiskContext(
            order=order,
            current_equity=equity,
            start_equity=start_equity,
            cash=cash,
            current_position_value=current_position_value,
            current_position_qty=abs(symbol_contracts),
            reduces_position=reduces_position,
            current_exposure=current_exposure,
            symbol_contracts=abs(symbol_contracts),
            total_contracts=total_contracts,
            max_contracts_single=max_contracts_single,
            peak_equity=peak_equity,
            daily_start_equity=start_equity,
            realized_pnl_today=portfolio.realized_pnl if hasattr(portfolio, 'realized_pnl') else Decimal("0"),
            open_positions_count=open_positions_count,
            order_price=order_price,
        )
