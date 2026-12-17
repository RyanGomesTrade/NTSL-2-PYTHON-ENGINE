"""Validacao cruzada do motor de backtesting.

Objetivo:
- Verificar que o motor South Krenak produz resultados consistentes
- Detectar bugs de lookahead, preenchimento, order execution

Estrategias de validacao:
1. Compra na primeira barra, vende na ultima (1 trade)
2. SMA crossover (multiplos trades)
3. RSI < 30 compra, RSI > 70 vende
4. Sem indicadores, compra a cada X barras
5. Stop loss / take profit
"""
from __future__ import annotations

import pytest
from decimal import Decimal
from datetime import datetime, timedelta
from typing import List
import numpy as np

from engine.backtest import BacktestEngine, BacktestConfig, BacktestResult
from engine.execution.models import Candle, CandleTimeframe
from engine.strategy.strategy_base import Strategy


# ============================================================================
# Test data fixtures
# ============================================================================

def create_trending_candles(
    count: int = 100,
    start_price: Decimal = Decimal("100000"),
    trend: Decimal = Decimal("10"),
    noise: Decimal = Decimal("15"),
) -> List[Candle]:
    """Create trending candles for deterministic testing."""
    rng = np.random.RandomState(42)
    candles = []
    base_time = datetime(2024, 1, 15, 10, 0)

    for i in range(count):
        base = start_price + trend * Decimal(i)
        noise_val = Decimal(str(round(rng.uniform(-float(noise), float(noise)), 2)))
        close = base + noise_val

        noise_open = Decimal(str(round(rng.uniform(-float(noise * 2), float(noise * 2)), 2)))
        open_ = base + noise_open
        high = max(open_, close) + Decimal(str(round(abs(rng.randn()) * float(noise), 2)))
        low = min(open_, close) - Decimal(str(round(abs(rng.randn()) * float(noise), 2)))

        candles.append(Candle(
            symbol="WDO",
            timeframe=CandleTimeframe.M5,
            timestamp=base_time + timedelta(minutes=i * 5),
            open=open_,
            high=high,
            low=low,
            close=close,
            volume=Decimal(str(rng.randint(1000, 5000))),
            trades=10,
        ))
    return candles


def create_uptrend_candles(count: int = 100, start_price: Decimal = Decimal("100000")) -> List[Candle]:
    """Simple upward trend without noise - fully deterministic."""
    candles = []
    base_time = datetime(2024, 1, 15, 10, 0)
    for i in range(count):
        price = start_price + Decimal(i * 10)
        candles.append(Candle(
            symbol="WDO",
            timeframe=CandleTimeframe.M5,
            timestamp=base_time + timedelta(minutes=i * 5),
            open=price,
            high=price + Decimal("10"),
            low=price - Decimal("5"),
            close=price + Decimal("3"),
            volume=Decimal("1000"),
            trades=10,
        ))
    return candles


def create_oscillating_candles(count: int = 100) -> List[Candle]:
    """Create oscillating data that produces SMA crossovers."""
    rng = np.random.RandomState(42)
    candles = []
    base_time = datetime(2024, 1, 15, 10, 0)

    for i in range(count):
        if i < 30:
            base = Decimal("100000")  # flat
        elif i < 60:
            base = Decimal("100000") + Decimal(20 * (i - 30))  # up
        else:
            base = Decimal("100000") + Decimal(600) - Decimal(15 * (i - 60))  # down

        noise = Decimal(str(round(rng.uniform(-5, 5), 2)))
        close = base + noise

        open_noise = Decimal(str(round(rng.uniform(-3, 3), 2)))
        open_ = base + open_noise

        candles.append(Candle(
            symbol="WDO",
            timeframe=CandleTimeframe.M5,
            timestamp=base_time + timedelta(minutes=i * 5),
            open=open_,
            high=max(open_, close) + Decimal("5"),
            low=min(open_, close) - Decimal("5"),
            close=close,
            volume=Decimal("1000"),
            trades=10,
        ))
    return candles


# ============================================================================
# Validation Strategy 1: Buy first bar, sell after N bars
# ============================================================================

class BuyHoldStrategy(Strategy):
    """Buy on first bar, sell on last bar. Should produce exactly 1 trade."""

    def __init__(self):
        super().__init__()
        self.bars_seen = 0

    def initialize(self):
        self.bars_seen = 0

    def on_bar(self, bar):
        self.bars_seen += 1
        if self.bars_seen == 1:
            self.buy("WDO", Decimal("1"))
        elif self.bars_seen >= 20 and self.get_position("WDO").quantity > Decimal("0"):
            self.sell("WDO", Decimal("1"))


class NoTradeStrategy(Strategy):
    """Never trades. Should produce 0 trades, flat equity."""

    def initialize(self):
        pass

    def on_bar(self, bar):
        pass


class SMACrossStrategy(Strategy):
    """SMA crossover: 5-period SMA crosses above/below 20-period SMA."""

    def __init__(self):
        super().__init__()
        self.bars_seen = 0
        self.closes: List[Decimal] = []

    def initialize(self):
        self.bars_seen = 0
        self.closes = []

    def on_bar(self, bar):
        self.bars_seen += 1
        self.closes.append(bar.close)

        if len(self.closes) < 20:
            return

        fast = sum(self.closes[-5:]) / Decimal("5")
        slow = sum(self.closes[-20:]) / Decimal("20")

        pos = self.get_position("WDO")

        if fast > slow and pos.quantity == Decimal("0"):
            self.buy("WDO", Decimal("1"))
        elif fast < slow and pos.quantity > Decimal("0"):
            self.sell("WDO", Decimal("1"))


def make_engine(strategy, **kwargs) -> BacktestEngine:
    """Helper: create BacktestEngine with risk checks disabled by default."""
    config = {
        'initial_cash': Decimal("100000"),
        'warmup_bars': 2,
        'slippage_ticks': 0,
        'commission_rate': Decimal("0"),
        'enable_risk_checks': False,
    }
    config.update(kwargs)
    return BacktestEngine(strategy=strategy, **config)


# ============================================================================
# Tests
# ============================================================================

class TestBuyHoldValidation:
    """Validate buy-hold strategy produces exactly 1 trade with correct P&L."""

    def test_buy_hold_produces_one_trade(self):
        """Buy on bar 0, sell on bar 20 -> exactly 1 round-trip trade."""
        candles = create_uptrend_candles(30)
        engine = make_engine(BuyHoldStrategy())
        result = engine.run(candles)
        assert result.total_trades == 1, f"Expected 1 trade, got {result.total_trades}"

    def test_buy_hold_pnl_correct(self):
        """P&L from a single buy-hold should equal exit_price - entry_price."""
        candles = create_uptrend_candles(30)

        engine = make_engine(BuyHoldStrategy())
        result = engine.run(candles)

        # Next-bar open fill:
        #   buy signal at bar 1 (first non-warmup bar)
        #   buy fill at next bar's open = candle[3].open = 100030
        #   sell signal at bar 20 (bars_seen=20)
        #   sell fill at next bar's open = candle[22].open = 100220
        #   P&L = 100220 - 100030 = 190
        expected_buy = candles[3].open  # 100030
        expected_sell = candles[22].open  # 100220
        expected_pnl = (expected_sell - expected_buy) * Decimal("1")

        assert abs(result.total_net_pnl - expected_pnl) < Decimal("1"), (
            f"Expected P&L ~{expected_pnl}, got {result.total_net_pnl}"
        )

    def test_buy_hold_win_rate(self):
        """In an uptrend, buy-hold should be a winning trade (win_rate = 100%)."""
        candles = create_uptrend_candles(30)
        engine = make_engine(BuyHoldStrategy())
        result = engine.run(candles)
        assert result.win_rate == Decimal("100"), (
            f"Expected 100% win rate, got {result.win_rate}"
        )


class TestNoTradeValidation:
    """Strategy that never trades should keep initial equity."""

    def test_no_trades(self):
        candles = create_trending_candles(50)
        engine = make_engine(NoTradeStrategy())
        result = engine.run(candles)
        assert result.total_trades == 0
        assert result.final_equity == Decimal("100000")
        assert result.total_net_pnl == Decimal("0")


class TestSMACrossValidation:
    """Validate SMA crossover strategy produces reasonable results."""

    def test_sma_cross_produces_trades(self):
        """SMA cross should generate at least 2 trades on oscillating data."""
        candles = create_oscillating_candles(100)
        engine = make_engine(SMACrossStrategy())
        result = engine.run(candles)
        assert result.total_trades >= 2, (
            f"SMA cross should generate at least 2 trades, got {result.total_trades}"
        )

    def test_sma_cross_total_bars(self):
        """Total bars should match input count."""
        candles = create_oscillating_candles(50)
        engine = make_engine(SMACrossStrategy())
        result = engine.run(candles)
        assert result.total_bars == 50


class TestCommissionValidation:
    """Validate commission is correctly applied."""

    def test_commission_reduces_pnl(self):
        """Commission should reduce net P&L compared to no commission."""
        candles = create_uptrend_candles(30)

        engine_no_comm = make_engine(BuyHoldStrategy(), commission_rate=Decimal("0"))
        result_no_comm = engine_no_comm.run(candles)

        engine_with_comm = make_engine(BuyHoldStrategy(), commission_rate=Decimal("1"))
        result_with_comm = engine_with_comm.run(candles)

        assert result_with_comm.total_net_pnl < result_no_comm.total_net_pnl, (
            "Commission should reduce net P&L"
        )
        assert result_with_comm.total_commission > Decimal("0"), (
            "Commission should be > 0"
        )
        assert result_with_comm.total_commission == Decimal("2"), (
            f"Expected commission=2 (buy+sell x 1), got {result_with_comm.total_commission}"
        )


class TestSlippageValidation:
    """Validate slippage is correctly applied."""

    def test_slippage_reduces_pnl(self):
        """Slippage should reduce net P&L."""
        candles = create_uptrend_candles(30)

        engine_no_slip = make_engine(BuyHoldStrategy(), slippage_ticks=0)
        result_no_slip = engine_no_slip.run(candles)

        engine_with_slip = make_engine(BuyHoldStrategy(), slippage_ticks=2)
        result_with_slip = engine_with_slip.run(candles)

        assert result_with_slip.total_net_pnl <= result_no_slip.total_net_pnl, (
            "Slippage should not increase net P&L"
        )


class TestEquityTracking:
    """Validate equity and drawdown tracking."""

    def test_initial_equity(self):
        engine = BacktestEngine(
            strategy=NoTradeStrategy(),
            initial_cash=Decimal("50000"),
            enable_risk_checks=False,
        )
        assert engine.current_equity == Decimal("50000")

    def test_final_equity_no_trades(self):
        candles = create_trending_candles(20)
        engine = make_engine(NoTradeStrategy())
        result = engine.run(candles)
        assert result.final_equity == Decimal("100000")

    def test_equity_increases_with_profit(self):
        candles = create_uptrend_candles(30)
        engine = make_engine(BuyHoldStrategy(), initial_cash=Decimal("200000"))
        result = engine.run(candles)
        assert result.final_equity > Decimal("200000"), (
            f"Expected final equity > 200000, got {result.final_equity}"
        )
        assert result.return_pct > Decimal("0"), (
            f"Expected positive return, got {result.return_pct}"
        )

    def test_drawdown_tracked(self):
        candles = create_oscillating_candles(50)
        engine = make_engine(SMACrossStrategy(), initial_cash=Decimal("200000"))
        result = engine.run(candles)
        assert result.max_drawdown >= Decimal("0")
        assert result.max_drawdown_pct >= Decimal("0")


class TestBacktestResultMetrics:
    """Validate individual metrics in BacktestResult."""

    def test_total_bars_counted(self):
        candles = create_trending_candles(30)
        engine = make_engine(NoTradeStrategy())
        result = engine.run(candles)
        assert result.total_bars == len(candles)

    def test_date_range(self):
        candles = create_trending_candles(30)
        engine = make_engine(NoTradeStrategy())
        result = engine.run(candles)
        assert result.start_date == candles[0].timestamp
        assert result.end_date == candles[-1].timestamp

    def test_return_percentage_calculation(self):
        candles = create_uptrend_candles(30)
        engine = make_engine(BuyHoldStrategy(), initial_cash=Decimal("50000"))
        result = engine.run(candles)
        expected_return = (
            (result.final_equity - Decimal("50000")) / Decimal("50000") * Decimal("100")
        )
        assert abs(result.return_pct - expected_return) < Decimal("1"), (
            f"Return pct mismatch: expected ~{expected_return}, got {result.return_pct}"
        )


class TestOrderExecutionValidation:
    """Validate orders are filled at correct prices and times."""

    def test_market_order_fills_at_next_open(self):
        """Market order submitted on bar N should fill at bar N+1's open."""
        candles = create_uptrend_candles(20)

        class BuyDayOne(Strategy):
            def initialize(self):
                self._done = False
            def on_bar(self, bar):
                if not self._done:
                    self.buy("WDO", Decimal("1"))
                    self._done = True

        engine = make_engine(BuyDayOne(), initial_cash=Decimal("200000"))
        engine.run(candles)

        fills = engine._execution_engine._fills_by_symbol.get("WDO", [])
        buy_fills = [f for f in fills if f.side == "buy"]
        assert len(buy_fills) == 1
        # Buy signal at bar 1 (first non-warmup bar = candle[2]),
        # Fill at candle[3].open = 100030
        expected_price = candles[3].open  # 100030
        assert abs(buy_fills[0].price - expected_price) < Decimal("1"), (
            f"Expected buy fill ~{expected_price}, got {buy_fills[0].price}"
        )


class TestCommissionScenarios:
    """Validate commission produces exactly correct results."""

    def test_zero_commission(self):
        """commission=0: gross == net, commission == 0, fills have comm=0."""
        candles = create_uptrend_candles(30)
        engine = make_engine(BuyHoldStrategy(), commission_rate=Decimal("0"))
        result = engine.run(candles)

        assert result.total_gross_pnl == result.total_net_pnl, (
            f"Gross {result.total_gross_pnl} != Net {result.total_net_pnl}"
        )
        assert result.total_commission == Decimal("0")
        for flist in engine._execution_engine._fills_by_symbol.values():
            for f in flist:
                assert f.commission == Decimal("0")

    def test_fixed_commission_per_trade(self):
        """commission=5: net = gross - 10 (buy+sell), fills have comm=5 each."""
        candles = create_uptrend_candles(30)
        engine = make_engine(BuyHoldStrategy(), commission_rate=Decimal("5"))
        result = engine.run(candles)

        assert result.total_gross_pnl == Decimal("190"), (
            f"Expected gross=190, got {result.total_gross_pnl}"
        )
        assert result.total_commission == Decimal("10"), (
            f"Expected commission=10 (5+5), got {result.total_commission}"
        )
        assert result.total_net_pnl == Decimal("180"), (
            f"Expected net=180 (190-10), got {result.total_net_pnl}"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-x", "--tb=short"])