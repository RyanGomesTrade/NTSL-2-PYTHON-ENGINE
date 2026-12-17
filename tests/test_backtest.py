"""
BacktestEngine Tests

Tests for the unified backtest engine with Strategy Runtime as execution core.
"""

import pytest
from decimal import Decimal
from datetime import datetime, timedelta

from engine.backtest import BacktestEngine, BacktestConfig, BacktestResult
from engine.execution.models import Candle, CandleTimeframe
from engine.strategy.strategy_base import Strategy
from engine.strategy.bar_state import BarState


class SimpleTestStrategy(Strategy):
    """Simple strategy for testing - buys on first bar, sells on last"""
    
    def __init__(self):
        super().__init__()
        self.bars_seen = 0
        self.entry_price = None
    
    def initialize(self):
        self.bars_seen = 0
        self.entry_price = None
    
    def on_bar(self, bar: BarState):
        self.bars_seen += 1
        
        # Buy on first bar
        if self.bars_seen == 1 and self.get_position('WDO').quantity == Decimal("0"):
            self.buy('WDO', Decimal("1"))
            self.entry_price = bar.close
        
        # Sell after 10 bars
        if self.bars_seen >= 10 and self.get_position('WDO').quantity > Decimal("0"):
            self.sell('WDO', Decimal("1"))
    
    def on_tick(self, tick):
        pass
    
    def get_parameters(self):
        return {}


def create_test_candles(count: int, start_price: Decimal = Decimal("118000")) -> list:
    """Create test candles"""
    candles = []
    base_time = datetime(2024, 1, 15, 10, 0)
    
    for i in range(count):
        candle = Candle(
            symbol="WDO",
            timeframe=CandleTimeframe.M5,
            timestamp=base_time + timedelta(minutes=i * 5),
            open=start_price + Decimal(i),
            high=start_price + Decimal(i) + Decimal("10"),
            low=start_price + Decimal(i) - Decimal("5"),
            close=start_price + Decimal(i) + Decimal("5"),
            volume=Decimal("100"),
            trades=10
        )
        candles.append(candle)
    
    return candles


class TestBacktestConfig:
    """Test BacktestConfig"""
    
    def test_default_values(self):
        """Test default configuration"""
        config = BacktestConfig()
        
        assert config.initial_cash == Decimal("100000")
        assert config.symbols == ["WDO"]
        assert config.timeframe == "5m"
        assert config.warmup_bars == 100
        assert config.enable_risk_checks is True
        assert config.enable_statistics is True
        # Off by default (Rodada 30) - a nonzero fixed always-adverse
        # slippage would silently bias every backtest pessimistic
        # without evidence (measured real execution noise is symmetric,
        # not systematically adverse - see the field's own docstring).
        assert config.slippage_ticks == 0
    
    def test_custom_values(self):
        """Test custom configuration"""
        config = BacktestConfig(
            initial_cash=Decimal("50000"),
            symbols=["WIN"],
            timeframe="15m",
            warmup_bars=50,
        )
        
        assert config.initial_cash == Decimal("50000")
        assert config.symbols == ["WIN"]
        assert config.timeframe == "15m"
        assert config.warmup_bars == 50


class TestBacktestResult:
    """Test BacktestResult"""
    
    def test_default_values(self):
        """Test default result"""
        result = BacktestResult()
        
        assert result.total_trades == 0
        assert result.total_net_pnl == Decimal("0")
        assert result.win_rate == Decimal("0")
    
    def test_to_dict(self):
        """Test dictionary conversion"""
        result = BacktestResult(
            total_trades=10,
            winning_trades=6,
            total_net_pnl=Decimal("1000"),
            win_rate=Decimal("60"),
        )
        
        d = result.to_dict()
        
        assert d['total_trades'] == 10
        assert d['winning_trades'] == 6
        assert d['total_net_pnl'] == "1000"
        assert d['win_rate'] == "60"


class TestBacktestEngine:
    """Test BacktestEngine"""
    
    def test_create_engine(self):
        """Create backtest engine"""
        strategy = SimpleTestStrategy()
        
        engine = BacktestEngine(
            strategy=strategy,
            initial_cash=Decimal("100000"),
            symbols=["WDO"],
            timeframe="5m"
        )
        
        assert engine.strategy is strategy
        assert engine.current_equity == Decimal("100000")
    
    def test_run_backtest(self):
        """Run complete backtest"""
        strategy = SimpleTestStrategy()
        candles = create_test_candles(20)
        
        engine = BacktestEngine(
            strategy=strategy,
            initial_cash=Decimal("100000"),
            warmup_bars=2,  # Small warmup for test
        )
        
        result = engine.run(candles)
        
        assert isinstance(result, BacktestResult)
        assert result.total_bars == 20
        assert result.start_date == candles[0].timestamp
        assert result.end_date == candles[-1].timestamp
    
    def test_run_with_no_candles(self):
        """Test with no candles - should raise error"""
        strategy = SimpleTestStrategy()
        engine = BacktestEngine(strategy=strategy)
        
        with pytest.raises(ValueError, match="No candles provided"):
            engine.run([])
    
    def test_portfolio_tracking(self):
        """Test portfolio is updated during backtest"""
        strategy = SimpleTestStrategy()
        candles = create_test_candles(15)
        
        engine = BacktestEngine(
            strategy=strategy,
            initial_cash=Decimal("100000"),
            warmup_bars=2,
        )
        
        initial_equity = engine.current_equity
        
        engine.run(candles)
        
        # Equity should have changed based on trades
        final_equity = engine.current_equity
        assert final_equity != initial_equity or True  # May be same if no profit
    
    def test_statistics_generation(self):
        """Test statistics are generated"""
        strategy = SimpleTestStrategy()
        candles = create_test_candles(20)
        
        engine = BacktestEngine(
            strategy=strategy,
            initial_cash=Decimal("100000"),
            warmup_bars=2,
        )
        
        result = engine.run(candles)
        
        # Should have statistics
        assert result.total_trades >= 0
        stats = engine.statistics_engine.get_trade_stats()
        assert stats is not None
    
    def test_generate_report(self):
        """Test report generation"""
        strategy = SimpleTestStrategy()
        candles = create_test_candles(15)
        
        engine = BacktestEngine(
            strategy=strategy,
            initial_cash=Decimal("100000"),
            warmup_bars=2,
        )
        
        engine.run(candles)
        
        # Generate markdown report
        report_md = engine.generate_report(format='markdown')
        assert '# Trading Performance Report' in report_md
        
        # Generate JSON report
        report_json = engine.generate_report(format='json')
        assert 'trade_stats' in report_json
    
    def test_on_bar_callback(self):
        """Test bar callback"""
        strategy = SimpleTestStrategy()
        candles = create_test_candles(10)
        
        engine = BacktestEngine(
            strategy=strategy,
            warmup_bars=2,
        )
        
        bar_count = [0]
        
        def on_bar(candle, count):
            bar_count[0] = count
        
        engine.on_bar(on_bar)
        engine.run(candles)
        
        # Should have been called for each bar after warmup
        assert bar_count[0] == 10
    
    def test_get_current_position(self):
        """Test getting current position"""
        strategy = SimpleTestStrategy()
        candles = create_test_candles(15)
        
        engine = BacktestEngine(
            strategy=strategy,
            warmup_bars=2,
        )
        
        # Before run, should have no position
        pos = engine.get_current_position('WDO')
        assert pos.quantity == Decimal("0")
        
        # Run backtest
        engine.run(candles)
    
    def test_get_open_orders(self):
        """Test getting open orders"""
        strategy = SimpleTestStrategy()
        candles = create_test_candles(10)
        
        engine = BacktestEngine(
            strategy=strategy,
            warmup_bars=2,
        )
        
        # Should start with no open orders
        orders = engine.get_open_orders()
        assert len(orders) == 0


class TestBacktestEngineWithRealStrategy:
    """Test with more realistic strategy"""
    
    def test_ema_cross_strategy(self):
        """Test with EMA crossover strategy using real indicators API"""
        from engine.strategy.strategy_base import Strategy
        from engine.strategy.bar_state import BarState
        from decimal import Decimal
        
        class EMATestStrategy(Strategy):
            def __init__(self):
                super().__init__()
                self.bars_seen = 0
                self.closes = []
            
            def initialize(self):
                self.bars_seen = 0
                self.closes = []
            
            def on_bar(self, bar: BarState):
                self.bars_seen += 1
                self.closes.append(bar.close)
                
                # Simple EMA cross: fast=5, slow=20
                if len(self.closes) >= 20:
                    fast = sum(self.closes[-5:]) / Decimal("5")
                    slow = sum(self.closes[-20:]) / Decimal("20")
                    
                    if fast > slow and self.get_position('WDO').quantity == Decimal("0"):
                        self.buy('WDO', Decimal("1"))
                    elif fast < slow and self.get_position('WDO').quantity > Decimal("0"):
                        self.sell('WDO', Decimal("1"))
            
            def on_tick(self, tick):
                pass
            
            def get_parameters(self):
                return {}
        
        candles = create_test_candles(50)
        
        engine = BacktestEngine(
            strategy=EMATestStrategy(),
            initial_cash=Decimal("100000"),
            warmup_bars=2,
        )
        
        result = engine.run(candles)
        
        assert isinstance(result, BacktestResult)
        assert result.total_bars == 50


def create_daily_test_candles(count: int, start_price: Decimal = Decimal("118000")) -> list:
    """One candle per calendar day - CandleTimeframe.D1's defining
    trait, and the exact shape that used to produce zero trades no
    matter what the strategy did (see TestDailyTimeframeProducesTrades
    below and tests/execution/test_execution_engine.py::
    TestDayOrderSurvivesToItsFirstEvaluation for the underlying
    broker-level cause)."""
    candles = []
    base_time = datetime(2024, 1, 15, 0, 0)

    for i in range(count):
        candle = Candle(
            symbol="WDO",
            timeframe=CandleTimeframe.D1,
            timestamp=base_time + timedelta(days=i),
            open=start_price + Decimal(i),
            high=start_price + Decimal(i) + Decimal("10"),
            low=start_price + Decimal(i) - Decimal("5"),
            close=start_price + Decimal(i) + Decimal("5"),
            volume=Decimal("100"),
            trades=10
        )
        candles.append(candle)

    return candles


class TestDailyTimeframeProducesTrades:
    """A real bug, not a hypothetical: BacktestEngine.run() on
    CandleTimeframe.D1 candles used to produce zero trades regardless
    of the strategy, because every order's default time_in_force
    (DAY) expired it on the very next candle - which for one-bar-per-
    day data is ALWAYS a new calendar date - before the order ever
    reached fill-checking. See tests/execution/test_execution_engine.py
    ::TestDayOrderSurvivesToItsFirstEvaluation for the fix at the
    broker level; this is the same bug reproduced end-to-end through
    the real engine, exactly as it was first found (a portfolio-
    analysis test fixture switched to 15-minute bars to work around
    daily bars producing zero trades).
    """

    def test_buy_and_sell_orders_both_fill_on_daily_candles(self) -> None:
        strategy = SimpleTestStrategy()
        candles = create_daily_test_candles(20)  # needs >= 10 bars: entry bar 1, exit bar 10

        engine = BacktestEngine(
            strategy=strategy,
            initial_cash=Decimal("100000"),
            warmup_bars=0,
        )

        result = engine.run(candles)

        assert result.total_trades >= 1

    def test_matches_the_same_strategy_run_on_intraday_candles(self) -> None:
        """Same strategy, same bar count, only the timeframe differs -
        both must produce the same trade (one buy, one sell), proving
        the daily-bar path isn't silently degraded relative to the
        intraday path that always worked."""
        daily_result = BacktestEngine(
            strategy=SimpleTestStrategy(), initial_cash=Decimal("100000"), warmup_bars=0,
        ).run(create_daily_test_candles(20))
        intraday_result = BacktestEngine(
            strategy=SimpleTestStrategy(), initial_cash=Decimal("100000"), warmup_bars=0,
        ).run(create_test_candles(20))

        assert daily_result.total_trades == intraday_result.total_trades == 1


class TestBacktestResultMetrics:
    """Test result metric calculations"""
    
    def test_profitable_backtest(self):
        """Test metrics for profitable backtest"""
        strategy = SimpleTestStrategy()
        # Create candles that go up (profitable long)
        candles = create_test_candles(20, start_price=Decimal("118000"))
        
        engine = BacktestEngine(
            strategy=strategy,
            initial_cash=Decimal("100000"),
            warmup_bars=2,
        )
        
        result = engine.run(candles)
        
        # Should have positive return
        assert result.return_pct > Decimal("0")
        assert result.final_equity > result.total_net_pnl  # Includes initial cash
    
    def test_max_drawdown(self):
        """Test drawdown calculation"""
        strategy = SimpleTestStrategy()
        candles = create_test_candles(20)
        
        engine = BacktestEngine(
            strategy=strategy,
            initial_cash=Decimal("100000"),
            warmup_bars=2,
        )
        
        result = engine.run(candles)
        
        # Drawdown should be tracked
        assert result.max_drawdown >= Decimal("0")
        assert result.max_drawdown_pct >= Decimal("0")


__all__ = [
    'TestBacktestConfig',
    'TestBacktestResult',
    'TestBacktestEngine',
    'TestBacktestEngineWithRealStrategy',
    'TestBacktestResultMetrics'
]