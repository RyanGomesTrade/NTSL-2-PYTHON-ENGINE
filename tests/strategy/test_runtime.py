"""
Tests for Strategy Runtime

Tests for complete lifecycle control:
- Initialize
- Warmup
- Market Open/Close
- Run Loop
- Event System
- Shutdown
"""
import pytest
from decimal import Decimal
from datetime import datetime

from engine.strategy.runtime import StrategyRuntime, RuntimeConfig, RuntimePhase
from engine.strategy.strategy_base import Strategy, StrategyMetadata
from engine.strategy.context import StrategyContext
from engine.strategy.state import StrategyStatus
from engine.strategy.events import EventType


class MockStrategy(Strategy):
    """Mock strategy for testing"""
    metadata = StrategyMetadata(name="Mock Strategy")
    
    def initialize(self):
        self.initialized = True
    
    def on_start(self):
        self.started = True
    
    def on_bar(self, bar):
        if not hasattr(self, 'bars_received'):
            self.bars_received = 0
        self.bars_received += 1
    
    def on_stop(self):
        self.stopped = True


@pytest.fixture
def context():
    """Create test context"""
    return StrategyContext.create(
        symbols=["WDO"],
        initial_capital=Decimal("100000")
    )


@pytest.fixture
def strategy():
    """Create test strategy"""
    return MockStrategy()


@pytest.fixture
def runtime(strategy, context):
    """Create test runtime"""
    config = RuntimeConfig(
        warmup_bars=10,
        log_level="ERROR"
    )
    runtime = StrategyRuntime(strategy, context, config)
    # Pre-inject dependencies to avoid None errors
    runtime._indicators._indicators["WDO"] = {}
    return runtime


class TestRuntimeCreation:
    """Test runtime creation"""
    
    def test_create_runtime(self, runtime):
        """Create runtime"""
        assert runtime is not None
        assert runtime.phase == RuntimePhase.CREATED
    
    def test_runtime_with_default_config(self, strategy, context):
        """Create runtime with default config"""
        runtime = StrategyRuntime(strategy, context)
        assert runtime._config.warmup_bars == 100
        assert runtime._config.max_bars == 0
    
    def test_runtime_with_custom_config(self, strategy, context):
        """Create runtime with custom config"""
        config = RuntimeConfig(
            warmup_bars=50,
            max_bars=1000,
            realtime=True,
            log_level="DEBUG"
        )
        runtime = StrategyRuntime(strategy, context, config)
        assert runtime._config.warmup_bars == 50
        assert runtime._config.max_bars == 1000
        assert runtime._config.realtime is True


class TestRuntimeInitialize:
    """Test runtime initialization"""
    
    def test_initialize(self, runtime):
        """Initialize runtime"""
        assert runtime.phase == RuntimePhase.CREATED
        runtime.initialize()
        assert runtime.phase == RuntimePhase.READY
        assert runtime._strategy.is_initialized is True
    
    def test_initialize_emits_event(self, runtime):
        """Initialize emits OnInitialize event"""
        events_received = []
        
        def on_initialize(event):
            events_received.append(event)
        
        runtime.on(EventType.ON_INITIALIZE, on_initialize)
        runtime.initialize()
        
        assert len(events_received) == 1
        assert events_received[0].event_type == EventType.ON_INITIALIZE
    
    def test_initialize_error(self, context):
        """Initialize with invalid strategy"""
        class BadStrategy(Strategy):
            def initialize(self):
                raise ValueError("Init failed")
        
        runtime = StrategyRuntime(BadStrategy(), context)
        
        with pytest.raises(Exception):
            runtime.initialize()
        
        assert runtime.phase == RuntimePhase.ERROR
        assert runtime.has_errors is True


class TestRuntimeWarmup:
    """Test runtime warmup"""
    
    def test_warmup(self, runtime):
        """Warmup indicators"""
        runtime.initialize()
        
        # Create mock bars
        bars = []
        for i in range(20):
            bar = type('Bar', (), {
                'symbol': 'WDO',
                'open': Decimal(str(118500 + i)),
                'high': Decimal(str(118550 + i)),
                'low': Decimal(str(118450 + i)),
                'close': Decimal(str(118520 + i)),
                'volume': Decimal("1000"),
                'timestamp': datetime.now()
            })()
            bars.append(bar)
        
        runtime.warmup(bars)
        
        assert runtime.phase == RuntimePhase.READY
    
    def test_warmup_emits_event(self, runtime):
        """Warmup emits OnWarmupComplete"""
        runtime.initialize()
        
        events_received = []
        runtime.on(EventType.ON_WARMUP_COMPLETE, lambda e: events_received.append(e))
        
        bars = []
        for i in range(10):
            bar = type('Bar', (), {'close': Decimal(str(118500 + i))})()
            bars.append(bar)
        
        runtime.warmup(bars)
        
        assert len(events_received) == 1
        assert events_received[0].event_type == EventType.ON_WARMUP_COMPLETE


class TestRuntimeMarketOpen:
    """Test market open"""
    
    def test_on_market_open(self, runtime):
        """Market open"""
        runtime.initialize()
        runtime.on_market_open()
        
        assert runtime.phase == RuntimePhase.RUNNING
        assert runtime._strategy.started is True
    
    def test_on_market_open_emits_event(self, runtime):
        """Market open emits event"""
        runtime.initialize()
        
        events_received = []
        runtime.on(EventType.ON_MARKET_OPEN, lambda e: events_received.append(e))
        
        runtime.on_market_open()
        
        assert len(events_received) == 1
        assert events_received[0].event_type == EventType.ON_MARKET_OPEN


class TestRuntimeRunLoop:
    """Test run loop"""
    
    def test_run_loop(self, runtime):
        """Process bars through run loop"""
        runtime.initialize()
        runtime.on_market_open()
        
        # Create mock bars
        bars = []
        for i in range(5):
            bar = type('Bar', (), {
                'symbol': 'WDO',
                'open': Decimal(str(118500 + i * 10)),
                'high': Decimal(str(118550 + i * 10)),
                'low': Decimal(str(118450 + i * 10)),
                'close': Decimal(str(118520 + i * 10)),
                'volume': Decimal("1000"),
                'timestamp': datetime.now()
            })()
            bars.append(bar)
        
        # Add indicator for strategy to use
        runtime._strategy.add_indicator('sma', period=3)
        
        runtime.run_loop(bars)
        
        assert runtime._bars_processed == 5
        assert hasattr(runtime._strategy, 'bars_received')
        assert runtime._strategy.bars_received == 5
    
    def test_run_loop_max_bars(self, runtime):
        """Run loop with max bars limit"""
        runtime.initialize()
        runtime.on_market_open()
        runtime._config.max_bars = 3
        
        bars = []
        for i in range(10):
            bar = type('Bar', (), {'close': Decimal(str(118500 + i))})()
            bars.append(bar)
        
        runtime.run_loop(bars)
        
        assert runtime._bars_processed == 3


class TestRuntimeMarketClose:
    """Test market close"""
    
    def test_on_market_close(self, runtime):
        """Market close"""
        runtime.initialize()
        runtime.on_market_open()
        runtime.on_market_close()
        
        assert runtime.phase == RuntimePhase.STOPPED
        assert runtime._strategy.stopped is True
    
    def test_on_market_close_emits_event(self, runtime):
        """Market close emits event"""
        runtime.initialize()
        runtime.on_market_open()
        
        events_received = []
        runtime.on(EventType.ON_MARKET_CLOSE, lambda e: events_received.append(e))
        
        runtime.on_market_close()
        
        assert len(events_received) == 1
        assert events_received[0].event_type == EventType.ON_MARKET_CLOSE


class TestRuntimeShutdown:
    """Test runtime shutdown"""
    
    def test_shutdown_from_running(self, runtime):
        """Shutdown from running state"""
        runtime.initialize()
        runtime.on_market_open()
        
        events = []
        runtime.on(EventType.ON_MARKET_CLOSE, lambda e: events.append(e))
        runtime.on(EventType.ON_SHUTDOWN, lambda e: events.append(e))
        
        runtime.shutdown()
        
        assert runtime.phase == RuntimePhase.STOPPED
        assert len(events) == 2  # CLOSE + SHUTDOWN
    
    def test_shutdown_from_ready(self, runtime):
        """Shutdown from ready state"""
        runtime.initialize()
        
        events = []
        runtime.on(EventType.ON_SHUTDOWN, lambda e: events.append(e))
        
        runtime.shutdown()
        
        assert runtime.phase == RuntimePhase.STOPPED
        assert len(events) == 1  # SHUTDOWN only (no CLOSE)


class TestRuntimeEvents:
    """Test event system"""
    
    def test_register_handler(self, runtime):
        """Register event handler"""
        handler_called = []
        
        def handler(event):
            handler_called.append(event)
        
        runtime.on(EventType.ON_BAR, handler)
        assert EventType.ON_BAR in runtime._event_handlers
        assert len(runtime._event_handlers[EventType.ON_BAR]) == 1
    
    def test_unregister_handler(self, runtime):
        """Unregister event handler"""
        def handler(event):
            pass
        
        runtime.on(EventType.ON_BAR, handler)
        runtime.off(EventType.ON_BAR, handler)
        
        assert len(runtime._event_handlers[EventType.ON_BAR]) == 0
    
    def test_unregister_all_handlers(self, runtime):
        """Unregister all handlers for event type"""
        def handler1(event): pass
        def handler2(event): pass
        
        runtime.on(EventType.ON_BAR, handler1)
        runtime.on(EventType.ON_BAR, handler2)
        runtime.off(EventType.ON_BAR)
        
        assert len(runtime._event_handlers.get(EventType.ON_BAR, [])) == 0


class TestRuntimeStatistics:
    """Test runtime statistics"""
    
    def test_get_statistics(self, runtime):
        """Get runtime statistics"""
        runtime.initialize()
        runtime.on_market_open()
        
        stats = runtime.get_statistics()
        
        assert 'phase' in stats
        assert 'status' in stats
        assert 'bars_processed' in stats
        assert 'signals_generated' in stats
        assert stats['phase'] == 'RUNNING'
    
    def test_statistics_updated(self, runtime):
        """Statistics updated during run"""
        runtime.initialize()
        runtime.on_market_open()
        
        initial_stats = runtime.get_statistics()
        assert initial_stats['bars_processed'] == 0
        
        # Process bar
        runtime._bars_processed = 5
        runtime._signals_generated = 2
        
        updated_stats = runtime.get_statistics()
        assert updated_stats['bars_processed'] == 5
        assert updated_stats['signals_generated'] == 2


class TestRuntimeProperties:
    """Test runtime properties"""
    
    def test_is_running(self, runtime):
        """is_running property"""
        assert runtime.is_running is False
        
        runtime.initialize()
        runtime.on_market_open()
        
        assert runtime.is_running is True
        
        runtime.on_market_close()
        
        assert runtime.is_running is False
    
    def test_is_ready(self, runtime):
        """is_ready property"""
        assert runtime.is_ready is False
        
        runtime.initialize()
        
        assert runtime.is_ready is True
        
        runtime.on_market_open()
        
        assert runtime.is_ready is False
    
    def test_has_errors(self, runtime):
        """has_errors property"""
        assert runtime.has_errors is False
        
        runtime._state.errors.append("Test error")
        
        assert runtime.has_errors is True


__all__ = [
    'TestRuntimeCreation',
    'TestRuntimeInitialize',
    'TestRuntimeWarmup',
    'TestRuntimeMarketOpen',
    'TestRuntimeRunLoop',
    'TestRuntimeMarketClose',
    'TestRuntimeShutdown',
    'TestRuntimeEvents',
    'TestRuntimeStatistics',
    'TestRuntimeProperties'
]