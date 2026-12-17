"""
Tests for Strategy Base Class

Tests for the Strategy abstract base class and lifecycle hooks.
"""
import pytest
from decimal import Decimal
from datetime import datetime

from engine.strategy.strategy_base import Strategy, StrategyMetadata
from engine.strategy.context import StrategyContext
from engine.strategy.state import StrategyState


class TestStrategyMetadata:
    """Test StrategyMetadata dataclass"""

    def test_default_values(self):
        """Default metadata values"""
        meta = StrategyMetadata()
        assert meta.name == "Unnamed Strategy"
        assert meta.version == "1.0.0"
        assert meta.author == ""
        assert meta.description == ""
        assert meta.timeframe == "5m"
        assert meta.instruments == []
        assert meta.tags == []

    def test_custom_values(self):
        """Custom metadata values"""
        meta = StrategyMetadata(
            name="Test Strategy",
            version="2.0.0",
            author="Test Author",
            description="A test strategy",
            timeframe="1h",
            instruments=["WDO", "WIN"],
            tags=["momentum", "trend"]
        )
        assert meta.name == "Test Strategy"
        assert meta.version == "2.0.0"
        assert meta.author == "Test Author"
        assert meta.description == "A test strategy"
        assert meta.timeframe == "1h"
        assert meta.instruments == ["WDO", "WIN"]
        assert meta.tags == ["momentum", "trend"]


class MockStrategy(Strategy):
    """Mock strategy for testing"""
    metadata = StrategyMetadata(
        name="Mock Strategy",
        version="1.0.0"
    )


class TestStrategyCreation:
    """Test Strategy creation and initialization"""

    def test_create_strategy(self):
        """Create strategy instance"""
        strategy = MockStrategy()
        assert strategy is not None
        assert strategy.metadata.name == "Mock Strategy"
        assert strategy.metadata.version == "1.0.0"
        assert strategy.is_initialized is False

    def test_strategy_with_context(self):
        """Create strategy with context"""
        context = StrategyContext.create(
            symbols=["WDO"],
            initial_capital=Decimal("100000")
        )
        strategy = MockStrategy(context)
        assert strategy.context == context
        assert isinstance(strategy.state, StrategyState)

    def test_abstract_methods_can_be_overridden(self):
        """Lifecycle hooks can be overridden"""
        class TestStrategy(Strategy):
            def initialize(self):
                self.initialized = True
            
            def on_start(self):
                self.started = True
            
            def on_bar(self, bar):
                self.bar_received = True
        
        strategy = TestStrategy()
        assert hasattr(strategy, 'initialize')
        assert hasattr(strategy, 'on_start')
        assert hasattr(strategy, 'on_bar')


class TestStrategyLifecycle:
    """Test Strategy lifecycle hooks"""

    def test_initialize_hook(self):
        """initialize() hook"""
        class TestStrategy(Strategy):
            def initialize(self):
                self.setup_complete = True
        
        strategy = TestStrategy()
        assert not hasattr(strategy, 'setup_complete')
        strategy.initialize()
        assert strategy.setup_complete is True

    def test_on_start_hook(self):
        """on_start() hook"""
        class TestStrategy(Strategy):
            def on_start(self):
                self.started_at = datetime.now()
        
        strategy = TestStrategy()
        assert not hasattr(strategy, 'started_at')
        strategy.on_start()
        assert hasattr(strategy, 'started_at')

    def test_on_bar_hook(self):
        """on_bar() hook"""
        class TestStrategy(Strategy):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.bars_processed = 0
            
            def on_bar(self, bar):
                self.bars_processed += 1
        
        strategy = TestStrategy()
        assert strategy.bars_processed == 0
        strategy.on_bar({"symbol": "WDO", "close": Decimal("118500")})
        assert strategy.bars_processed == 1

    def test_on_tick_hook(self):
        """on_tick() hook"""
        class TestStrategy(Strategy):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.ticks_processed = 0
            
            def on_tick(self, tick):
                self.ticks_processed += 1
        
        strategy = TestStrategy()
        strategy.on_tick({"symbol": "WDO", "last": Decimal("118500")})
        assert strategy.ticks_processed == 1

    def test_on_order_hook(self):
        """on_order() hook"""
        class TestStrategy(Strategy):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.orders = []
            
            def on_order(self, order):
                self.orders.append(order)
        
        strategy = TestStrategy()
        order = {"id": "1", "symbol": "WDO", "side": "buy"}
        strategy.on_order(order)
        assert len(strategy.orders) == 1
        assert strategy.orders[0] == order

    def test_on_fill_hook(self):
        """on_fill() hook"""
        class TestStrategy(Strategy):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.fills = []
            
            def on_fill(self, fill):
                self.fills.append(fill)
        
        strategy = TestStrategy()
        fill = {"order_id": "1", "quantity": Decimal("1"), "price": Decimal("118500")}
        strategy.on_fill(fill)
        assert len(strategy.fills) == 1

    def test_on_position_hook(self):
        """on_position() hook"""
        class TestStrategy(Strategy):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.positions = {}
            
            def on_position(self, position):
                self.positions[position['symbol']] = position
        
        strategy = TestStrategy()
        position = {"symbol": "WDO", "quantity": Decimal("10")}
        strategy.on_position(position)
        assert "WDO" in strategy.positions
        assert strategy.positions["WDO"]["quantity"] == Decimal("10")

    def test_on_stop_hook(self):
        """on_stop() hook"""
        class TestStrategy(Strategy):
            def on_stop(self):
                self.stopped = True
                self.stop_time = datetime.now()
        
        strategy = TestStrategy()
        assert not hasattr(strategy, 'stopped')
        strategy.on_stop()
        assert strategy.stopped is True
        assert hasattr(strategy, 'stop_time')


class TestStrategyHelpers:
    """Test Strategy helper methods"""

    def test_add_indicator(self):
        """add_indicator() method"""
        strategy = MockStrategy()
        
        sma = strategy.add_indicator('sma', period=20)
        assert sma is not None
        assert sma.period == 20
        assert len(strategy._indicators) == 1
        
        ema = strategy.add_indicator('ema', period=9)
        assert ema.period == 9
        assert len(strategy._indicators) == 2

    def test_indicator_value(self):
        """indicator_value() method"""
        strategy = MockStrategy()
        sma = strategy.add_indicator('sma', period=5)
        
        # Update indicator
        for i in range(10):
            sma.update(Decimal(str(118500 + i * 10)), datetime.now())
        
        value = strategy.indicator_value('sma_0')
        assert value is not None
        assert value > Decimal("118500")

    def test_indicator_value_nonexistent(self):
        """indicator_value() with nonexistent indicator"""
        strategy = MockStrategy()
        value = strategy.indicator_value('nonexistent')
        assert value is None

    def test_has_position_false(self):
        """has_position() when no position"""
        strategy = MockStrategy()
        assert strategy.has_position("WDO") is False

    def test_has_position_true(self):
        """has_position() when position exists"""
        strategy = MockStrategy()
        strategy._positions["WDO"] = type('Position', (), {'quantity': Decimal("10")})()
        assert strategy.has_position("WDO") is True

    def test_has_position_zero_quantity(self):
        """has_position() when quantity is zero"""
        strategy = MockStrategy()
        strategy._positions["WDO"] = type('Position', (), {'quantity': Decimal("0")})()
        assert strategy.has_position("WDO") is False

    def test_get_position(self):
        """get_position() method"""
        strategy = MockStrategy()
        position = type('Position', (), {'symbol': 'WDO', 'quantity': Decimal("10")})()
        strategy._positions["WDO"] = position
        
        retrieved = strategy.get_position("WDO")
        assert retrieved is not None
        assert retrieved.quantity == Decimal("10")

    def test_get_position_nonexistent(self):
        """get_position() for nonexistent position returns FLAT position"""
        strategy = MockStrategy()
        pos = strategy.get_position("WDO")
        assert pos is not None
        assert pos.symbol == "WDO"
        assert pos.quantity == Decimal("0")
        assert str(pos.side) == "PositionSide.FLAT"

    def test_log_without_context(self):
        """log() without context (fallback to print)"""
        strategy = MockStrategy()
        # Should not raise
        strategy.log("Test message")

    def test_get_param_default(self):
        """get_param() with default value"""
        strategy = MockStrategy()
        value = strategy.get_param('risk_per_trade', Decimal('0.02'))
        assert value == Decimal('0.02')

    def test_set_state_variable(self):
        """set_state_variable() method"""
        strategy = MockStrategy()
        strategy.set_state_variable('test_var', 'test_value')
        assert strategy._state.custom_variables['test_var'] == 'test_value'

    def test_get_state_variable(self):
        """get_state_variable() method"""
        strategy = MockStrategy()
        strategy.set_state_variable('test_var', 'test_value')
        
        value = strategy.get_state_variable('test_var')
        assert value == 'test_value'
        
        # Nonexistent variable with default
        default = strategy.get_state_variable('nonexistent', 'default')
        assert default == 'default'


class TestStrategyOrderMethods:
    """Test Strategy order submission methods"""
    
    def test_buy_without_context(self):
        """buy() without execution context raises RuntimeError"""
        strategy = MockStrategy()
        with pytest.raises(RuntimeError, match="Execution context not available"):
            strategy.buy("WDO", Decimal("1"))
    
    def test_sell_without_context(self):
        """sell() without execution context raises RuntimeError"""
        strategy = MockStrategy()
        with pytest.raises(RuntimeError, match="Execution context not available"):
            strategy.sell("WDO", Decimal("1"))
    
    def test_close_position_without_context(self):
        """close_position() without execution context raises RuntimeError"""
        strategy = MockStrategy()
        with pytest.raises(RuntimeError, match="Execution context not available"):
            strategy.close_position("WDO")


class TestStrategyFinalization:
    """Test Strategy finalization methods"""

    def test_finalize_initialization(self):
        """_finalize_initialization() method"""
        strategy = MockStrategy()
        assert strategy.is_initialized is False
        assert strategy._state.phase != "ready"
        
        strategy._finalize_initialization()
        
        assert strategy.is_initialized is True
        assert strategy._state.phase == "ready"

    def test_update_state(self):
        """_update_state() method"""
        strategy = MockStrategy()
        initial_bar_count = strategy._state.bar_count
        
        strategy._update_state()
        
        assert strategy._state.last_update is not None
        assert strategy._state.bar_count == initial_bar_count + 1


__all__ = [
    'TestStrategyMetadata',
    'TestStrategyCreation',
    'TestStrategyLifecycle',
    'TestStrategyHelpers',
    'TestStrategyOrderMethods',
    'TestStrategyFinalization'
]