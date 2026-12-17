"""Tests for NTSLStrategy adapter **params parameter injection.

These tests verify that the NTSLStrategy adapter accepts ``**params``
keyword arguments and correctly forwards them as ``input_overrides``
to the NTSLRuntime.  This is the interface the Optimization Engine uses
when it calls ``strategy_factory(Periodo=21, StopLoss=3.5)``.

Covers:
- Adapter accepts **params without error
- Params are forwarded as input_overrides to the runtime
- Params override NTSL Input declarations
- Case-insensitive matching
- Nonexistent input names silently ignored
- No params → original defaults (backward compat)
- Adapter works as a strategy_factory for the Optimization Engine
"""
from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from engine.execution.models import Candle, CandleTimeframe
from engine.strategy.ntsl_strategy import NTSLStrategy, NTSLStrategyConfig
from engine.strategy.strategy_base import Strategy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_candles(n: int = 5, price: float = 10.0) -> list[Candle]:
    """Create n candles at the given price."""
    candles: list[Candle] = []
    for i in range(n):
        candles.append(Candle(
            symbol="TEST",
            timeframe=CandleTimeframe.M5,
            timestamp=datetime(2026, 1, 1, 9, 0) + timedelta(minutes=5 * i),
            open=Decimal(str(price)),
            high=Decimal(str(price + 1)),
            low=Decimal(str(price - 1)),
            close=Decimal(str(price)),
            volume=Decimal("100"),
            trades=10,
        ))
    return candles


SIMPLE_NTSL = """
input Periodo(14);
StopLoss(2.0);

var x : Float;

begin
    x := Periodo + StopLoss;
end
"""


# ---------------------------------------------------------------------------
# Constructor tests
# ---------------------------------------------------------------------------

class TestNTSLStrategyParams:
    """Tests for NTSLStrategy **params parameter injection."""

    def test_accepts_params_without_error(self) -> None:
        """Adapter accepts **params without raising."""
        strategy = NTSLStrategy(
            ntsl_source=SIMPLE_NTSL,
            Periodo=21,
            StopLoss=5.0,
        )
        assert isinstance(strategy, Strategy)

    def test_no_params_backward_compat(self) -> None:
        """Adapter works without any params (backward compat)."""
        strategy = NTSLStrategy(ntsl_source=SIMPLE_NTSL)
        assert isinstance(strategy, Strategy)

    def test_params_stored_as_input_overrides(self) -> None:
        """Params are stored internally as input_overrides dict."""
        strategy = NTSLStrategy(
            ntsl_source=SIMPLE_NTSL,
            Periodo=21,
            StopLoss=5.0,
        )
        assert strategy._input_overrides == {"Periodo": 21, "StopLoss": 5.0}

    def test_empty_params_dict(self) -> None:
        """No params means empty input_overrides dict."""
        strategy = NTSLStrategy(ntsl_source=SIMPLE_NTSL)
        assert strategy._input_overrides == {}

    def test_is_strategy_subclass(self) -> None:
        """NTSLStrategy is a Strategy subclass."""
        strategy = NTSLStrategy(ntsl_source=SIMPLE_NTSL)
        assert isinstance(strategy, Strategy)

    def test_params_forwarded_to_runtime(self) -> None:
        """Params are forwarded as input_overrides when runtime is created."""
        strategy = NTSLStrategy(
            ntsl_source=SIMPLE_NTSL,
            Periodo=30,
        )

        # Initialize the strategy — this creates the NTSLRuntime
        strategy.initialize()

        # Check the runtime has the overrides applied
        runtime = strategy._ntsl_runtime
        assert runtime is not None
        assert runtime.env.lookup("Periodo") == Decimal("30")
        assert runtime.env.lookup("StopLoss") == Decimal("2")  # default

    def test_case_insensitive_param_names(self) -> None:
        """Param names are matched case-insensitively to Input declarations."""
        strategy = NTSLStrategy(
            ntsl_source=SIMPLE_NTSL,
            periodo=42,  # lowercase, input is "Periodo"
            stoploss=8,   # lowercase, input is "StopLoss"
        )
        strategy.initialize()
        runtime = strategy._ntsl_runtime
        assert runtime.env.lookup("Periodo") == Decimal("42")
        assert runtime.env.lookup("StopLoss") == Decimal("8")

    def test_nonexistent_param_ignored(self) -> None:
        """Param not matching any Input declaration is silently ignored."""
        strategy = NTSLStrategy(
            ntsl_source=SIMPLE_NTSL,
            Periodo=21,
            NonexistentParam=999,  # not an input — ignored
        )
        strategy.initialize()
        runtime = strategy._ntsl_runtime
        assert runtime.env.lookup("Periodo") == Decimal("21")
        # NonexistentParam should not appear in the environment
        assert runtime.env.lookup("NonexistentParam") is None

    def test_decimal_param_value(self) -> None:
        """Decimal param values are preserved exactly."""
        strategy = NTSLStrategy(
            ntsl_source=SIMPLE_NTSL,
            StopLoss=Decimal("3.14"),
        )
        strategy.initialize()
        assert strategy._ntsl_runtime.env.lookup("StopLoss") == Decimal("3.14")

    def test_int_param_value(self) -> None:
        """Int param values are auto-converted to Decimal."""
        strategy = NTSLStrategy(
            ntsl_source=SIMPLE_NTSL,
            Periodo=42,
        )
        strategy.initialize()
        assert strategy._ntsl_runtime.env.lookup("Periodo") == Decimal("42")

    def test_override_used_in_ntsl_logic(self) -> None:
        """Override value is used in NTSL computation (end-to-end)."""
        source = """
        input Factor(1.0);
        var result : Float;
        begin
            result := Factor * 10;
        end
        """
        candles = _make_candles(1)

        # Default: Factor=1.0 → result = 10
        s1 = NTSLStrategy(ntsl_source=source)
        s1.initialize()
        s1.on_bar(candles[0])
        assert s1._ntsl_runtime.env.lookup("result") == Decimal("10")

        # Override: Factor=5.0 → result = 50
        s2 = NTSLStrategy(ntsl_source=source, Factor=5)
        s2.initialize()
        s2.on_bar(candles[0])
        assert s2._ntsl_runtime.env.lookup("result") == Decimal("50")


# ---------------------------------------------------------------------------
# Optimization Engine integration pattern
# ---------------------------------------------------------------------------

class TestOptimizationEngineIntegration:
    """Tests simulating how the Optimization Engine uses NTSLStrategy."""

    def test_strategy_factory_pattern(self) -> None:
        """NTSLStrategy works as a strategy_factory with lambda wrapper.

        The Optimization Engine calls strategy_factory(**params).
        For NTSL, the factory is:
            lambda **kw: NTSLStrategy(ntsl_source=source, **kw)
        """
        source = """
        input Periodo(14);
        var x : Float;
        begin
            x := Periodo;
        end
        """
        candles = _make_candles(1)

        # This is the exact pattern the Optimization Engine would use
        def factory(**params: Any) -> NTSLStrategy:
            return NTSLStrategy(ntsl_source=source, **params)

        # Simulate two different parameter combinations
        s1 = factory(Periodo=10)
        s1.initialize()
        s1.on_bar(candles[0])
        assert s1._ntsl_runtime.env.lookup("x") == Decimal("10")

        s2 = factory(Periodo=25)
        s2.initialize()
        s2.on_bar(candles[0])
        assert s2._ntsl_runtime.env.lookup("x") == Decimal("25")

    def test_multiple_params_simultaneously(self) -> None:
        """Multiple params are injected simultaneously via factory."""
        source = """
        input FastPeriod(9);
        SlowPeriod(21);
        StopLoss(2.0);
        var total : Float;
        begin
            total := FastPeriod + SlowPeriod + StopLoss;
        end
        """
        candles = _make_candles(1)

        def factory(**params: Any) -> NTSLStrategy:
            return NTSLStrategy(ntsl_source=source, **params)

        s = factory(FastPeriod=5, SlowPeriod=15, StopLoss=3)
        s.initialize()
        s.on_bar(candles[0])
        # 5 + 15 + 3 = 23
        assert s._ntsl_runtime.env.lookup("total") == Decimal("23")

    def test_factory_with_no_params(self) -> None:
        """Factory called with no params uses NTSL defaults."""
        source = """
        input Periodo(14);
        var x : Float;
        begin
            x := Periodo;
        end
        """
        candles = _make_candles(1)

        def factory(**params: Any) -> NTSLStrategy:
            return NTSLStrategy(ntsl_source=source, **params)

        s = factory()
        s.initialize()
        s.on_bar(candles[0])
        assert s._ntsl_runtime.env.lookup("x") == Decimal("14")
