"""Tests for the Risk Engine (rules, sizers, config).

Covers:
- Position sizing (ATR, Kelly, FixedFractional, FixedRisk, Volatility).
- Risk rules (MaxExposure, CircuitBreaker, CorrelationLimit, etc.).
- RiskEngine config and rule building.
- RiskContext extended fields.
"""
from __future__ import annotations

import sys
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from engine.risk import (
    ATRPositionSizer,
    FixedFractionalSizer,
    FixedRiskSizer,
    KellyPositionSizer,
    RiskEngine,
    RiskEngineConfig,
    RiskLimits,
    VolatilitySizer,
)
from engine.risk.rules import (
    CircuitBreakerRule,
    CorrelationLimitRule,
    MaxExposureRule,
    MaxOpenPositionsRule,
    PortfolioHeatRule,
    RiskCheckResult,
    RiskContext,
    RiskLevel,
    VolatilityFilterRule,
)
from engine.risk.sizing import PositionSizer, SizingContext
from engine.execution.orders import Order, OrderSide, OrderType


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def make_order(
    symbol: str = "WIN",
    quantity: Decimal = Decimal("1"),
    side: OrderSide = OrderSide.BUY,
    limit_price: Decimal = Decimal("100000"),
) -> Order:
    """Create a minimal order for testing."""
    return Order(
        symbol=symbol,
        quantity=quantity,
        side=side,
        order_type=OrderType.MARKET,
        limit_price=limit_price,
    )


def make_ctx(**kwargs) -> RiskContext:
    """Create a RiskContext with defaults for testing."""
    defaults = dict(
        order=make_order(),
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
        current_volatility=Decimal("0"),
        open_positions_count=0,
        order_price=Decimal("100000"),
    )
    defaults.update(kwargs)
    return RiskContext(**defaults)


# --------------------------------------------------------------------------- #
# Position Sizer tests
# --------------------------------------------------------------------------- #

class TestATRPositionSizer:
    """Test ATR-based position sizing."""

    def test_basic_sizing(self):
        """1% risk with ATR 500 and equity 100k = 2 contracts."""
        sizer = ATRPositionSizer()
        ctx = SizingContext(
            equity=Decimal("100000"),
            risk_per_trade=Decimal("0.01"),
            atr=Decimal("500"),
            contract_size=Decimal("1"),
        )
        assert sizer.calculate_size(ctx) == Decimal("2")

    def test_zero_atr_returns_min(self):
        """Zero ATR should return min_size."""
        sizer = ATRPositionSizer()
        ctx = SizingContext(atr=Decimal("0"))
        assert sizer.calculate_size(ctx) == Decimal("1")

    def test_respects_max_size(self):
        """Size should be clamped to max_size."""
        sizer = ATRPositionSizer()
        ctx = SizingContext(
            equity=Decimal("1000000"),
            risk_per_trade=Decimal("0.10"),
            atr=Decimal("10"),
            contract_size=Decimal("1"),
            max_size=Decimal("50"),
        )
        assert sizer.calculate_size(ctx) == Decimal("50")


class TestKellyPositionSizer:
    """Test Kelly Criterion sizing."""

    def test_basic_kelly(self):
        """Kelly with 55% win rate, avg_win 800, avg_loss 400."""
        sizer = KellyPositionSizer(kelly_cap=Decimal("1.0"))  # full Kelly
        ctx = SizingContext(
            equity=Decimal("100000"),
            risk_per_trade=Decimal("0.01"),
            win_rate=Decimal("0.55"),
            avg_win=Decimal("800"),
            avg_loss=Decimal("400"),
            contract_size=Decimal("1"),
        )
        size = sizer.calculate_size(ctx)
        assert size >= Decimal("1")

    def test_zero_win_rate_returns_min(self):
        """Zero win rate should return min_size."""
        sizer = KellyPositionSizer()
        ctx = SizingContext(win_rate=Decimal("0"))
        assert sizer.calculate_size(ctx) == Decimal("1")

    def test_negative_kelly_returns_min(self):
        """Negative Kelly (losing system) should return min_size."""
        sizer = KellyPositionSizer()
        ctx = SizingContext(
            win_rate=Decimal("0.30"),
            avg_win=Decimal("100"),
            avg_loss=Decimal("400"),
        )
        assert sizer.calculate_size(ctx) == Decimal("1")


class TestFixedFractionalSizer:
    """Test fixed fractional sizing."""

    def test_basic_sizing(self):
        """1% of 100k / 1000 risk per contract = 1 contract."""
        sizer = FixedFractionalSizer()
        ctx = SizingContext(
            equity=Decimal("100000"),
            risk_per_trade=Decimal("0.01"),
            entry_price=Decimal("105000"),
            stop_loss_price=Decimal("104000"),
            contract_size=Decimal("1"),
        )
        assert sizer.calculate_size(ctx) == Decimal("1")

    def test_zero_stop_distance_returns_min(self):
        """Entry == stop should return min_size."""
        sizer = FixedFractionalSizer()
        ctx = SizingContext(
            entry_price=Decimal("100000"),
            stop_loss_price=Decimal("100000"),
        )
        assert sizer.calculate_size(ctx) == Decimal("1")


class TestFixedRiskSizer:
    """Test fixed dollar risk sizing."""

    def test_basic_sizing(self):
        """Risk 1000, stop distance 1000 = 1 contract."""
        sizer = FixedRiskSizer(fixed_risk=Decimal("1000"))
        ctx = SizingContext(
            entry_price=Decimal("105000"),
            stop_loss_price=Decimal("104000"),
            contract_size=Decimal("1"),
        )
        assert sizer.calculate_size(ctx) == Decimal("1")

    def test_large_risk(self):
        """Risk 10000, stop distance 1000 = 10 contracts."""
        sizer = FixedRiskSizer(fixed_risk=Decimal("10000"))
        ctx = SizingContext(
            entry_price=Decimal("105000"),
            stop_loss_price=Decimal("104000"),
            contract_size=Decimal("1"),
            max_size=Decimal("100"),
        )
        assert sizer.calculate_size(ctx) == Decimal("10")


class TestVolatilitySizer:
    """Test volatility-based sizing."""

    def test_basic_sizing(self):
        """2% vol, 100k equity, 1% risk → need calculation."""
        sizer = VolatilitySizer()
        ctx = SizingContext(
            equity=Decimal("100000"),
            risk_per_trade=Decimal("0.01"),
            volatility=Decimal("0.02"),
            entry_price=Decimal("105000"),
            contract_size=Decimal("1"),
            max_size=Decimal("100"),
        )
        size = sizer.calculate_size(ctx)
        assert size >= Decimal("1")

    def test_zero_volatility_returns_min(self):
        """Zero volatility should return min_size."""
        sizer = VolatilitySizer()
        ctx = SizingContext(volatility=Decimal("0"))
        assert sizer.calculate_size(ctx) == Decimal("1")


# --------------------------------------------------------------------------- #
# Risk Rule tests
# --------------------------------------------------------------------------- #

class TestMaxExposureRule:
    """Test MaxExposureRule with order_price."""

    def test_passes_when_within_limit(self):
        """Exposure within limit should pass."""
        rule = MaxExposureRule(max_pct=Decimal("2.0"))
        ctx = make_ctx(
            current_exposure=Decimal("0"),
            order_price=Decimal("100000"),
            order=make_order(quantity=Decimal("1")),
        )
        result = rule.evaluate(ctx)
        assert result.passed is True

    def test_rejects_when_over_limit(self):
        """Exposure over 200% of equity should reject."""
        rule = MaxExposureRule(max_pct=Decimal("0.5"))  # 50%
        ctx = make_ctx(
            current_equity=Decimal("100000"),
            current_exposure=Decimal("0"),
            order_price=Decimal("100000"),
            order=make_order(quantity=Decimal("1")),
        )
        result = rule.evaluate(ctx)
        assert result.passed is False
        assert result.level == RiskLevel.REJECT

    def test_falls_back_to_quantity_without_price(self):
        """When order_price is 0, uses quantity as fallback."""
        rule = MaxExposureRule(max_pct=Decimal("2.0"))
        ctx = make_ctx(
            order_price=Decimal("0"),
            order=make_order(quantity=Decimal("5")),
            current_exposure=Decimal("0"),
        )
        result = rule.evaluate(ctx)
        assert result.passed is True


class TestCircuitBreakerRule:
    """Test CircuitBreakerRule."""

    def test_passes_when_drawdown_below_threshold(self):
        """Drawdown below threshold should pass."""
        rule = CircuitBreakerRule(halt_drawdown_pct=Decimal("25"))
        ctx = make_ctx(
            peak_equity=Decimal("100000"),
            current_equity=Decimal("95000"),  # 5% drawdown
        )
        result = rule.evaluate(ctx)
        assert result.passed is True
        assert rule.is_tripped is False

    def test_trips_at_threshold(self):
        """Drawdown at threshold should trip the breaker."""
        rule = CircuitBreakerRule(halt_drawdown_pct=Decimal("25"))
        ctx = make_ctx(
            peak_equity=Decimal("100000"),
            current_equity=Decimal("70000"),  # 30% drawdown
        )
        result = rule.evaluate(ctx)
        assert result.passed is False
        assert rule.is_tripped is True

    def test_rejects_all_after_tripped(self):
        """After tripping, all orders should be rejected."""
        rule = CircuitBreakerRule(halt_drawdown_pct=Decimal("25"))
        rule._tripped = True
        ctx = make_ctx()
        result = rule.evaluate(ctx)
        assert result.passed is False
        assert "halted" in result.message.lower()

    def test_reset_allows_trading(self):
        """Reset should allow trading again."""
        rule = CircuitBreakerRule(halt_drawdown_pct=Decimal("25"))
        rule._tripped = True
        rule.reset()
        assert rule.is_tripped is False
        ctx = make_ctx(
            peak_equity=Decimal("100000"),
            current_equity=Decimal("95000"),
        )
        result = rule.evaluate(ctx)
        assert result.passed is True

class TestCorrelationLimitRule:
    """Test CorrelationLimitRule."""

    def test_passes_when_no_existing_positions(self):
        """No existing positions → always pass."""
        rule = CorrelationLimitRule(
            max_correlation=Decimal("0.70"),
            correlations={("WDO", "WIN"): Decimal("0.85")},
        )
        ctx = make_ctx(total_contracts=Decimal("0"))
        result = rule.evaluate(ctx)
        assert result.passed is True

    def test_rejects_high_correlation(self):
        """High correlation with existing position → reject."""
        rule = CorrelationLimitRule(
            max_correlation=Decimal("0.70"),
            correlations={("WDO", "WIN"): Decimal("0.85")},
        )
        ctx = make_ctx(
            symbol_contracts=Decimal("0"),  # not holding the new symbol
            total_contracts=Decimal("5"),  # holding something
            order=make_order(symbol="WIN"),
        )
        result = rule.evaluate(ctx)
        assert result.passed is False
        assert "0.85" in result.message

    def test_allows_low_correlation(self):
        """Low correlation → pass."""
        rule = CorrelationLimitRule(
            max_correlation=Decimal("0.70"),
            correlations={("WDO", "WIN"): Decimal("0.30")},
        )
        ctx = make_ctx(
            total_contracts=Decimal("5"),
            order=make_order(symbol="WIN"),
        )
        result = rule.evaluate(ctx)
        assert result.passed is True


class TestVolatilityFilterRule:
    """Test VolatilityFilterRule with RiskContext field."""

    def test_passes_when_no_volatility_data(self):
        """Zero volatility → pass (no data)."""
        rule = VolatilityFilterRule()
        ctx = make_ctx(current_volatility=Decimal("0"))
        result = rule.evaluate(ctx)
        assert result.passed is True

    def test_rejects_high_volatility(self):
        """Volatility above max → reject."""
        rule = VolatilityFilterRule(max_volatility=Decimal("0.03"))
        ctx = make_ctx(current_volatility=Decimal("0.05"))
        result = rule.evaluate(ctx)
        assert result.passed is False

    def test_passes_within_bounds(self):
        """Volatility within bounds → pass."""
        rule = VolatilityFilterRule(
            max_volatility=Decimal("0.03"),
            min_volatility=Decimal("0.001"),
        )
        ctx = make_ctx(current_volatility=Decimal("0.02"))
        result = rule.evaluate(ctx)
        assert result.passed is True


# --------------------------------------------------------------------------- #
# RiskEngine config and rule building tests
# --------------------------------------------------------------------------- #

class TestRiskEngineConfig:
    """Test RiskEngine configuration with new limits."""

    def test_default_config_has_9_rules(self):
        """Default config (no circuit breaker, no correlations) = 9 rules."""
        config = RiskEngineConfig()
        engine = RiskEngine(config)
        assert len(engine.rules) == 9

    def test_circuit_breaker_adds_rule(self):
        """Setting circuit_breaker_dd_pct > 0 adds a rule."""
        limits = RiskLimits(circuit_breaker_dd_pct=Decimal("25"))
        config = RiskEngineConfig(limits=limits)
        engine = RiskEngine(config)
        assert len(engine.rules) == 10
        assert any(r.name == "circuit_breaker" for r in engine.rules)

    def test_correlations_add_rule(self):
        """Setting correlations adds a correlation limit rule."""
        limits = RiskLimits(
            correlations={("WDO", "WIN"): Decimal("0.85")},
        )
        config = RiskEngineConfig(limits=limits)
        engine = RiskEngine(config)
        assert len(engine.rules) == 10
        assert any(r.name == "correlation_limit" for r in engine.rules)

    def test_disabled_engine_passes_all(self):
        """Disabled risk engine should always pass."""
        config = RiskEngineConfig(enabled=False)
        engine = RiskEngine(config)
        order = make_order()
        portfolio = MagicMock()
        result = engine.validate(order, portfolio)
        assert result.passed is True
        assert "disabled" in result.message.lower()

    def test_invalid_max_correlation_raises(self):
        """max_correlation outside [-1, 1] should raise ValueError."""
        with pytest.raises(ValueError, match="max_correlation"):
            RiskLimits(max_correlation=Decimal("1.5"))

    def test_invalid_max_open_positions_raises(self):
        """max_open_positions < 1 should raise ValueError."""
        with pytest.raises(ValueError, match="max_open_positions"):
            RiskLimits(max_open_positions=0)
