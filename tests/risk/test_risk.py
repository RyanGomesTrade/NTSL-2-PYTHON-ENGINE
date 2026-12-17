"""Tests for the risk engine package.

Covers individual risk rules, config validation, and the risk engine
end-to-end with a real Portfolio.
"""
from __future__ import annotations

from decimal import Decimal
from unittest.mock import MagicMock

import pytest

from engine.risk import (
    DailyLossLimitRule,
    MaxContractsPerSymbolRule,
    MaxDrawdownRule,
    MaxExposureRule,
    MaxPositionSizeRule,
    MinCashRule,
    RiskCheckResult,
    RiskContext,
    RiskEngine,
    RiskEngineConfig,
    RiskLevel,
    RiskLimits,
    RiskRule,
)
from engine.execution.orders import Order, OrderSide, OrderType
from engine.execution.portfolio import Portfolio


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_order(
    symbol: str = "WDO",
    side: OrderSide = OrderSide.BUY,
    qty: Decimal = Decimal("1"),
) -> Order:
    """Create a minimal valid order."""
    return Order(
        symbol=symbol,
        side=side,
        order_type=OrderType.MARKET,
        quantity=qty,
    )


def _make_ctx(**overrides) -> RiskContext:
    """Create a RiskContext with defaults."""
    defaults = dict(
        order=_make_order(),
        current_equity=Decimal("100000"),
        start_equity=Decimal("100000"),
        cash=Decimal("100000"),
        current_position_value=Decimal("0"),
        current_position_qty=Decimal("0"),
        current_exposure=Decimal("0"),
        symbol_contracts=Decimal("0"),
        total_contracts=Decimal("0"),
        max_contracts_single=Decimal("0"),
        peak_equity=Decimal("100000"),
        daily_start_equity=Decimal("100000"),
        realized_pnl_today=Decimal("0"),
    )
    defaults.update(overrides)
    return RiskContext(**defaults)


# ---------------------------------------------------------------------------
# RiskLimits / RiskEngineConfig tests
# ---------------------------------------------------------------------------

class TestRiskLimits:
    """Tests for RiskLimits validation."""

    def test_valid_limits(self) -> None:
        """Valid limits create without error."""
        limits = RiskLimits()
        assert limits.max_position_size == Decimal("100")

    def test_negative_position_size(self) -> None:
        """Negative max_position_size raises."""
        with pytest.raises(ValueError, match="max_position_size"):
            RiskLimits(max_position_size=Decimal("-1"))

    def test_negative_daily_loss(self) -> None:
        """Negative max_daily_loss_pct raises."""
        with pytest.raises(ValueError, match="max_daily_loss_pct"):
            RiskLimits(max_daily_loss_pct=Decimal("-5"))


# ---------------------------------------------------------------------------
# Rule tests
# ---------------------------------------------------------------------------

class TestMaxPositionSizeRule:
    """Tests for MaxPositionSizeRule."""

    def test_order_within_limit(self) -> None:
        """Order within max position size passes."""
        rule = MaxPositionSizeRule(max_size=Decimal("10"))
        ctx = _make_ctx(order=_make_order(qty=Decimal("5")))
        result = rule.evaluate(ctx)
        assert result.passed
        assert result.rule_name == "max_position_size"

    def test_order_exceeds_limit(self) -> None:
        """Order exceeding max position size is rejected."""
        rule = MaxPositionSizeRule(max_size=Decimal("10"))
        ctx = _make_ctx(order=_make_order(qty=Decimal("15")))
        result = rule.evaluate(ctx)
        assert not result.passed
        assert result.level == RiskLevel.REJECT
        assert "exceeds max" in result.message

    def test_order_adds_to_existing(self) -> None:
        """Order on top of existing position that exceeds limit rejected."""
        rule = MaxPositionSizeRule(max_size=Decimal("10"))
        ctx = _make_ctx(
            order=_make_order(qty=Decimal("8")),
            symbol_contracts=Decimal("5"),
            current_position_qty=Decimal("5"),
        )
        result = rule.evaluate(ctx)
        assert not result.passed
        assert result.current_value == Decimal("13")

    def test_reducing_position_allowed(self) -> None:
        """Order that reduces position is always allowed."""
        rule = MaxPositionSizeRule(max_size=Decimal("5"))
        from engine.execution.orders import OrderSide
        ctx = _make_ctx(
            order=_make_order(side=OrderSide.SELL, qty=Decimal("3")),
            symbol_contracts=Decimal("5"),
            current_position_qty=Decimal("5"),
        )
        result = rule.evaluate(ctx)
        assert result.passed


class TestMaxExposureRule:
    """Tests for MaxExposureRule."""

    def test_within_limit(self) -> None:
        """Exposure within limit passes."""
        rule = MaxExposureRule(max_pct=Decimal("2.0"))
        ctx = _make_ctx(
            order=_make_order(qty=Decimal("10")),
            current_exposure=Decimal("0"),
            current_equity=Decimal("100000"),
        )
        result = rule.evaluate(ctx)
        assert result.passed

    def test_exceeds_limit(self) -> None:
        """Exposure above limit is rejected."""
        rule = MaxExposureRule(max_pct=Decimal("0.1"))  # 10% of equity
        ctx = _make_ctx(
            order=_make_order(qty=Decimal("50000")),
            current_exposure=Decimal("50000"),
            current_equity=Decimal("100000"),
        )
        result = rule.evaluate(ctx)
        assert not result.passed

    def test_zero_equity_rejected(self) -> None:
        """Zero equity is rejected."""
        rule = MaxExposureRule()
        ctx = _make_ctx(current_equity=Decimal("0"))
        result = rule.evaluate(ctx)
        assert not result.passed


class TestMaxDrawdownRule:
    """Tests for MaxDrawdownRule."""

    def test_no_drawdown(self) -> None:
        """No drawdown passes."""
        rule = MaxDrawdownRule(max_drawdown_pct=Decimal("20"))
        ctx = _make_ctx(
            peak_equity=Decimal("100000"),
            current_equity=Decimal("100000"),
        )
        result = rule.evaluate(ctx)
        assert result.passed

    def test_drawdown_exceeds_limit(self) -> None:
        """Drawdown exceeding limit is rejected."""
        rule = MaxDrawdownRule(max_drawdown_pct=Decimal("15"))
        ctx = _make_ctx(
            peak_equity=Decimal("100000"),
            current_equity=Decimal("80000"),  # 20% drawdown
        )
        result = rule.evaluate(ctx)
        assert not result.passed
        assert result.level == RiskLevel.REJECT

    def test_zero_peak_passes(self) -> None:
        """Zero peak equity passes (no drawdown baseline)."""
        rule = MaxDrawdownRule()
        ctx = _make_ctx(peak_equity=Decimal("0"))
        result = rule.evaluate(ctx)
        assert result.passed


class TestDailyLossLimitRule:
    """Tests for DailyLossLimitRule."""

    def test_no_loss(self) -> None:
        """No daily loss passes."""
        rule = DailyLossLimitRule(max_daily_loss_pct=Decimal("5"))
        ctx = _make_ctx(realized_pnl_today=Decimal("0"))
        result = rule.evaluate(ctx)
        assert result.passed

    def test_loss_within_limit(self) -> None:
        """Small loss within limit passes."""
        rule = DailyLossLimitRule(max_daily_loss_pct=Decimal("5"))
        ctx = _make_ctx(
            daily_start_equity=Decimal("100000"),
            realized_pnl_today=Decimal("-2000"),  # 2% loss
        )
        result = rule.evaluate(ctx)
        assert result.passed

    def test_loss_exceeds_limit(self) -> None:
        """Loss exceeding limit is rejected."""
        rule = DailyLossLimitRule(max_daily_loss_pct=Decimal("5"))
        ctx = _make_ctx(
            daily_start_equity=Decimal("100000"),
            realized_pnl_today=Decimal("-6000"),  # 6% loss
        )
        result = rule.evaluate(ctx)
        assert not result.passed

    def test_profit_always_passes(self) -> None:
        """Profit always passes."""
        rule = DailyLossLimitRule(max_daily_loss_pct=Decimal("1"))
        ctx = _make_ctx(realized_pnl_today=Decimal("5000"))
        result = rule.evaluate(ctx)
        assert result.passed


class TestMinCashRule:
    """Tests for MinCashRule."""

    def test_sufficient_cash(self) -> None:
        """Cash above threshold passes."""
        rule = MinCashRule(min_cash=Decimal("1000"))
        ctx = _make_ctx(cash=Decimal("5000"))
        result = rule.evaluate(ctx)
        assert result.passed

    def test_insufficient_cash(self) -> None:
        """Cash below threshold is rejected."""
        rule = MinCashRule(min_cash=Decimal("5000"))
        ctx = _make_ctx(cash=Decimal("1000"))
        result = rule.evaluate(ctx)
        assert not result.passed
        assert "below minimum" in result.message


class TestMaxContractsPerSymbolRule:
    """Tests for MaxContractsPerSymbolRule."""

    def test_within_limit(self) -> None:
        """Total contracts within limit passes."""
        rule = MaxContractsPerSymbolRule(max_contracts=Decimal("50"))
        ctx = _make_ctx(
            total_contracts=Decimal("10"),
            order=_make_order(qty=Decimal("5")),
        )
        result = rule.evaluate(ctx)
        assert result.passed

    def test_exceeds_limit(self) -> None:
        """Total contracts exceeding limit is rejected."""
        rule = MaxContractsPerSymbolRule(max_contracts=Decimal("20"))
        ctx = _make_ctx(
            total_contracts=Decimal("15"),
            order=_make_order(qty=Decimal("10")),
        )
        result = rule.evaluate(ctx)
        assert not result.passed


# ---------------------------------------------------------------------------
# RiskEngine tests
# ---------------------------------------------------------------------------

class TestRiskEngine:
    """Tests for the risk engine."""

    def test_all_rules_pass(self) -> None:
        """Order within all limits passes."""
        limits = RiskLimits()
        config = RiskEngineConfig(limits=limits)
        engine = RiskEngine(config)

        portfolio = Portfolio(initial_cash=Decimal("100000"))
        order = _make_order(symbol="WDO", qty=Decimal("1"))

        result = engine.validate(order, portfolio)
        assert result.passed

    def test_position_size_rejection(self) -> None:
        """Order exceeding position size is rejected."""
        limits = RiskLimits(max_position_size=Decimal("2"))
        config = RiskEngineConfig(limits=limits)
        engine = RiskEngine(config)

        portfolio = Portfolio(initial_cash=Decimal("100000"))
        order = _make_order(qty=Decimal("5"))

        result = engine.validate(order, portfolio)
        assert not result.passed
        assert "max_position_size" in (result.rule_name + result.message)

    def test_drawdown_rejection(self) -> None:
        """Order rejected when drawdown exceeds limit."""
        limits = RiskLimits(max_drawdown_pct=Decimal("10"))
        config = RiskEngineConfig(limits=limits)
        engine = RiskEngine(config)

        portfolio = Portfolio(initial_cash=Decimal("100000"))
        # Simulate a drawdown by adding a realized loss
        portfolio.add_realized_pnl(Decimal("-15000"))  # 15% loss
        order = _make_order(qty=Decimal("1"))

        result = engine.validate(order, portfolio)
        assert not result.passed

    def test_disabled_engine_passes_all(self) -> None:
        """Disabled risk engine passes everything."""
        limits = RiskLimits(max_position_size=Decimal("0"))
        config = RiskEngineConfig(limits=limits, enabled=False)
        engine = RiskEngine(config)

        portfolio = Portfolio(initial_cash=Decimal("100000"))
        order = _make_order(qty=Decimal("999999"))

        result = engine.validate(order, portfolio)
        assert result.passed
        assert "disabled" in result.message.lower()

    def test_fail_fast_true(self) -> None:
        """fail_fast returns first violation."""
        limits = RiskLimits(
            max_position_size=Decimal("0"),
            max_total_contracts=Decimal("0"),
        )
        config = RiskEngineConfig(limits=limits, fail_fast=True)
        engine = RiskEngine(config)

        portfolio = Portfolio(initial_cash=Decimal("100000"))
        order = _make_order(qty=Decimal("1"))

        result = engine.validate(order, portfolio)
        assert not result.passed

    def test_add_custom_rule(self) -> None:
        """Custom rule is appended and evaluated."""
        config = RiskEngineConfig()
        engine = RiskEngine(config)

        class AlwaysReject(RiskRule):
            def __init__(self) -> None:
                super().__init__("always_reject")

            def evaluate(self, ctx: RiskContext) -> RiskCheckResult:
                return RiskCheckResult(
                    rule_name="always_reject",
                    passed=False,
                    level=RiskLevel.REJECT,
                    message="Custom rule rejection",
                )

        engine.add_rule(AlwaysReject())
        assert len(engine.rules) > 6  # built-in + custom

        portfolio = Portfolio(initial_cash=Decimal("100000"))
        order = _make_order(qty=Decimal("1"))

        result = engine.validate(order, portfolio)
        # fail_fast=True means first rejection wins (position size with 1
        # contract should pass since default max is 100; custom rule
        # should catch it)
        assert not result.passed

    def test_rules_property(self) -> None:
        """rules property returns the rule list."""
        engine = RiskEngine()
        rules = engine.rules
        assert len(rules) >= 6
        assert any(r.name == "max_position_size" for r in rules)
