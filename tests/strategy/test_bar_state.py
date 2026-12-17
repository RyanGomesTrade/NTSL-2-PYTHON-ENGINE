"""
Tests for Bar State and Natural Indicator Access

Tests for BarState, IndicatorWrapper, Signal, TradingSession, StrategyContextInterface.
"""
import pytest
from decimal import Decimal
from datetime import datetime

from engine.strategy.bar_state import (
    BarState,
    HistoricalBar,
    IndicatorWrapper,
    Signal,
    SignalType,
    SignalStrength,
    TradingSession,
    StrategyContextInterface
)


class MockIndicator:
    """Mock indicator for testing"""
    def __init__(self, values):
        self._values = values
    
    @property
    def values(self):
        return self._values
    
    @property
    def last_value(self):
        return self._values[-1] if self._values else None


# ============================================================================
# BAR STATE TESTS
# ============================================================================

class TestBarState:
    """Test BarState dataclass"""
    
    def test_default_values(self):
        """Default BarState values"""
        bar = BarState()
        assert bar.symbol == ""
        assert bar.open == Decimal("0")
        assert bar.close == Decimal("0")
        assert bar.volume == Decimal("0")
    
    def test_bullish_bar(self):
        """Bullish bar detection"""
        bar = BarState(
            symbol="WDO",
            open=Decimal("118000"),
            high=Decimal("118500"),
            low=Decimal("117900"),
            close=Decimal("118400"),
            volume=Decimal("1000"),
            timestamp=datetime.now()
        )
        
        assert bar.is_bullish is True
        assert bar.is_bearish is False
        assert bar.range == Decimal("600")
        assert bar.body == Decimal("400")
        assert bar.upper_shadow == Decimal("100")
        assert bar.lower_shadow == Decimal("100")
    
    def test_bearish_bar(self):
        """Bearish bar detection"""
        bar = BarState(
            open=Decimal("118500"),
            close=Decimal("118000"),
            high=Decimal("118600"),
            low=Decimal("117900")
        )
        
        assert bar.is_bullish is False
        assert bar.is_bearish is True
        assert bar.range == Decimal("700")
        assert bar.body == Decimal("500")
    
    def test_doji_bar(self):
        """Doji bar (open == close)"""
        bar = BarState(
            open=Decimal("118000"),
            close=Decimal("118000"),
            high=Decimal("118500"),
            low=Decimal("117500")
        )
        
        assert bar.is_bullish is False
        assert bar.is_bearish is False
        assert bar.body == Decimal("0")
        assert bar.upper_shadow == Decimal("500")
        assert bar.lower_shadow == Decimal("500")


# ============================================================================
# INDICATOR WRAPPER TESTS
# ============================================================================

class TestIndicatorWrapper:
    """Test IndicatorWrapper for natural access"""
    
    def test_value_access(self):
        """Access indicator value"""
        indicator = MockIndicator([Decimal("10"), Decimal("20"), Decimal("30")])
        wrapper = IndicatorWrapper(indicator, "test")
        
        assert wrapper.value == Decimal("30")
        assert wrapper.values == [Decimal("10"), Decimal("20"), Decimal("30")]
    
    def test_last_values(self):
        """Get last n values"""
        indicator = MockIndicator([Decimal("1"), Decimal("2"), Decimal("3"), Decimal("4"), Decimal("5")])
        wrapper = IndicatorWrapper(indicator, "test")
        
        assert wrapper.last(1) == [Decimal("5")]
        assert wrapper.last(2) == [Decimal("4"), Decimal("5")]
        assert wrapper.last(3) == [Decimal("3"), Decimal("4"), Decimal("5")]
    
    def test_is_rising(self):
        """Detect rising indicator"""
        indicator = MockIndicator([Decimal("10"), Decimal("20"), Decimal("30")])
        wrapper = IndicatorWrapper(indicator, "test")
        
        # Update previous value
        wrapper._prev_value = Decimal("20")
        
        assert wrapper.is_rising is True
        assert wrapper.is_falling is False
    
    def test_is_falling(self):
        """Detect falling indicator"""
        indicator = MockIndicator([Decimal("30"), Decimal("20"), Decimal("10")], )
        wrapper = IndicatorWrapper(indicator, "test")
        
        wrapper._prev_value = Decimal("20")
        
        assert wrapper.is_rising is False
        assert wrapper.is_falling is True
    
    def test_crossed_above(self):
        """Detect crossover above"""
        ind1 = MockIndicator([Decimal("10"), Decimal("20")])
        ind2 = MockIndicator([Decimal("25"), Decimal("15")])
        
        wrap1 = IndicatorWrapper(ind1, "fast")
        wrap2 = IndicatorWrapper(ind2, "slow")
        
        wrap1._prev_value = Decimal("10")
        wrap2._prev_value = Decimal("25")
        
        assert wrap1.crossed_above(wrap2) is True
    
    def test_crossed_below(self):
        """Detect crossover below"""
        ind1 = MockIndicator([Decimal("25"), Decimal("15")])
        ind2 = MockIndicator([Decimal("10"), Decimal("20")])
        
        wrap1 = IndicatorWrapper(ind1, "fast")
        wrap2 = IndicatorWrapper(ind2, "slow")
        
        wrap1._prev_value = Decimal("25")
        wrap2._prev_value = Decimal("10")
        
        assert wrap1.crossed_below(wrap2) is True
    
    def test_string_representation(self):
        """String representation"""
        indicator = MockIndicator([Decimal("50")])
        wrapper = IndicatorWrapper(indicator, "RSI")
        
        assert str(wrapper) == "RSI(50)"


# ============================================================================
# SIGNAL TESTS
# ============================================================================

class TestSignal:
    """Test Signal object"""
    
    def test_default_signal(self):
        """Default signal is NONE"""
        signal = Signal()
        assert signal.signal_type == SignalType.NONE
        assert signal.is_valid is False
    
    def test_buy_signal(self):
        """BUY signal"""
        signal = Signal(
            signal_type=SignalType.BUY,
            symbol="WDO",
            strength=SignalStrength.STRONG,
            price=Decimal("118500"),
            quantity=Decimal("1")
        )
        
        assert signal.signal_type == SignalType.BUY
        assert signal.is_valid is True
        assert signal.has_stop_loss is False
        assert signal.has_take_profit is False
    
    def test_signal_with_stop_loss(self):
        """Signal with stop loss"""
        signal = Signal(
            signal_type=SignalType.BUY,
            symbol="WDO",
            quantity=Decimal("1"),
            stop_loss=Decimal("118000"),
            take_profit=Decimal("119000")
        )
        
        assert signal.has_stop_loss is True
        assert signal.has_take_profit is True
        assert signal.stop_loss == Decimal("118000")
        assert signal.take_profit == Decimal("119000")
    
    def test_invalid_signal_no_quantity(self):
        """Invalid signal - no quantity"""
        signal = Signal(
            signal_type=SignalType.BUY,
            symbol="WDO",
            quantity=Decimal("0")
        )
        
        assert signal.is_valid is False
    
    def test_exit_signal(self):
        """EXIT signal"""
        signal = Signal(
            signal_type=SignalType.EXIT,
            symbol="WDO",
            quantity=Decimal("1")
        )
        
        assert signal.signal_type == SignalType.EXIT
        assert signal.is_valid is True


# ============================================================================
# TRADING SESSION TESTS
# ============================================================================

class TestTradingSession:
    """Test TradingSession"""
    
    def test_session_not_open(self):
        """Session not open"""
        session = TradingSession(is_open=False)
        assert session.is_open is False
        assert session.is_last_bar is False
    
    def test_session_open(self):
        """Session open"""
        session = TradingSession(
            is_open=True,
            current_bar=50,
            bars_remaining=10
        )
        
        assert session.is_open is True
        assert session.current_bar == 50
        assert session.bars_remaining == 10
        assert session.is_last_bar is False
    
    def test_last_bar(self):
        """Last bar of session"""
        session = TradingSession(
            is_open=True,
            current_bar=59,
            bars_remaining=1
        )
        
        assert session.is_last_bar is True
    
    def test_bar_percent(self):
        """Session completion percentage"""
        session = TradingSession(
            current_bar=50,
            bars_remaining=50
        )
        
        assert session.bar_percent == 50.0
        
        session.current_bar = 75
        session.bars_remaining = 25
        
        assert session.bar_percent == 75.0


# ============================================================================
# STRATEGY CONTEXT INTERFACE TESTS
# ============================================================================

class TestStrategyContextInterface:
    """Test StrategyContextInterface"""
    
    def test_register_indicator(self):
        """Register indicator for natural access"""
        ctx = StrategyContextInterface()
        indicator = MockIndicator([Decimal("50")])
        
        ctx.register_indicator("rsi", indicator)
        
        assert "rsi" in ctx._indicators
        assert ctx.rsi.value == Decimal("50")
    
    def test_natural_indicator_access(self):
        """Natural indicator access: self.ema20.value"""
        ctx = StrategyContextInterface()
        
        ema20 = MockIndicator([Decimal("118000"), Decimal("118100"), Decimal("118200")])
        ema200 = MockIndicator([Decimal("117000"), Decimal("117100"), Decimal("117200")])
        
        ctx.register_indicator("ema20", ema20)
        ctx.register_indicator("ema200", ema200)
        
        # Natural access
        assert ctx.ema20.value == Decimal("118200")
        assert ctx.ema200.value == Decimal("117200")
        assert ctx.ema20.value > ctx.ema200.value
    
    def test_indicator_crossover(self):
        """Detect indicator crossover"""
        ctx = StrategyContextInterface()
        
        fast = MockIndicator([Decimal("100"), Decimal("110")])
        slow = MockIndicator([Decimal("120"), Decimal("105")])
        
        ctx.register_indicator("fast", fast)
        ctx.register_indicator("slow", slow)
        
        # Set previous values
        ctx._indicators["fast"]._prev_value = Decimal("100")
        ctx._indicators["slow"]._prev_value = Decimal("120")
        
        # Check crossover
        assert ctx.fast.crossed_above(ctx.slow) is True
    
    def test_update_bar(self):
        """Update current bar"""
        ctx = StrategyContextInterface()
        
        ctx.update_bar({
            'symbol': 'WDO',
            'open': '118000',
            'high': '118500',
            'low': '117900',
            'close': '118400',
            'volume': '1000',
            'timestamp': datetime.now()
        })
        
        assert ctx.bar is not None
        assert ctx.bar.symbol == "WDO"
        assert ctx.bar.close == Decimal("118400")
        assert ctx.bar.is_bullish is True
    
    def test_attribute_error_for_unknown_indicator(self):
        """AttributeError for unknown indicator"""
        ctx = StrategyContextInterface()
        
        with pytest.raises(AttributeError):
            _ = ctx.unknown_indicator


# ============================================================================
# INTEGRATION TESTS
# ============================================================================

class TestNaturalIndicatorAccess:
    """Integration tests for natural indicator access pattern"""
    
    def test_complete_workflow(self):
        """Complete workflow with natural indicator access"""
        # Setup
        ctx = StrategyContextInterface()
        
        # Register indicators with more history
        ema20_vals = [Decimal("117800"), Decimal("118000"), Decimal("118200")]
        ema200_vals = [Decimal("116800"), Decimal("117000"), Decimal("117200")]
        rsi_vals = [Decimal("55"), Decimal("60"), Decimal("65")]
        
        ctx.register_indicator("ema20", MockIndicator(ema20_vals))
        ctx.register_indicator("ema200", MockIndicator(ema200_vals))
        ctx.register_indicator("rsi", MockIndicator(rsi_vals))
        
        # Set previous values (second-to-last)
        ctx._indicators["ema20"]._prev_value = Decimal("118000")
        ctx._indicators["ema200"]._prev_value = Decimal("117000")
        ctx._indicators["rsi"]._prev_value = Decimal("60")
        
        # Update bar
        ctx.update_bar({
            'symbol': 'WDO',
            'open': '118100',
            'high': '118400',
            'low': '118000',
            'close': '118300',
            'volume': '1000'
        })
        
        # Strategy logic - verify values
        assert ctx.ema20.value == Decimal("118200")
        assert ctx.ema200.value == Decimal("117200")
        assert ctx.ema20.value > ctx.ema200.value
        
        # Check momentum
        assert ctx.rsi.value == Decimal("65")
        
        # Check bar
        assert ctx.bar.is_bullish
        
        # Golden cross detection with new indicators
        fast = MockIndicator([Decimal("116900"), Decimal("118200")])
        slow = MockIndicator([Decimal("117100"), Decimal("117200")])
        ctx.register_indicator("fast", fast)
        ctx.register_indicator("slow", slow)
        ctx._indicators["fast"]._prev_value = Decimal("116900")
        ctx._indicators["slow"]._prev_value = Decimal("117100")
        
        assert ctx.fast.crossed_above(ctx.slow) is True


__all__ = [
    'TestBarState',
    'TestIndicatorWrapper',
    'TestSignal',
    'TestTradingSession',
    'TestStrategyContextInterface',
    'TestNaturalIndicatorAccess'
]