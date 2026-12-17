"""
Strategy Runtime - Complete Lifecycle Control

The runtime controls the complete strategy lifecycle:
1. Initialize - Create strategy, load config
2. Warmup Indicators - Feed historical data
3. Market Open - Session start
4. Receive Data - Stream bars/ticks
5. Generate Signals - Strategy logic
6. Risk Validation - Pre-trade checks
7. Execution Engine - Order submission
8. Broker - Order matching
9. Fill - Execution details
10. Portfolio Update - P&L, positions
11. Statistics - Performance metrics
12. Next Candle - Continue loop

Event-driven architecture with full lifecycle control.
"""
from datetime import datetime, time
from decimal import Decimal
from typing import Optional, Dict, Any, List, Callable
from dataclasses import dataclass, field
from enum import Enum, auto
import logging

from .strategy_base import Strategy, StrategyMetadata
from .context import StrategyContext
from .state import StrategyState, StrategyStatus, BarState
from .events import (
    StrategyEvent, MarketDataEvent, SignalEvent, 
    OrderEvent, FillEvent, RiskEvent,
    EventType
)
from .exceptions import (
    StrategyError, InitializationError, 
    LifecycleError, DataError
)
from .indicators import Indicator, IndicatorRegistry


class RuntimePhase(Enum):
    """Runtime execution phases"""
    CREATED = auto()
    INITIALIZING = auto()
    WARMUP = auto()
    READY = auto()
    RUNNING = auto()
    PAUSED = auto()
    STOPPING = auto()
    STOPPED = auto()
    ERROR = auto()


@dataclass
class RuntimeConfig:
    """Runtime configuration"""
    warmup_bars: int = 100
    max_bars: int = 0  # 0 = unlimited
    realtime: bool = False
    log_level: str = "INFO"
    step_through: bool = False  # Debug mode
    enable_risk_engine: bool = True


class StrategyRuntime:
    """
    Complete strategy runtime with lifecycle control.
    
    Controls the entire strategy lifecycle from initialization
    to shutdown, managing all events and state transitions.
    
    Lifecycle:
        1. __init__() - Runtime created
        2. initialize() - Setup strategy, context, indicators
        3. warmup() - Feed historical data to indicators
        4. on_market_open() - Session start
        5. run_loop() - Main event loop:
           - receive_bar()
           - generate_signals()
           - validate_risk()
           - submit_orders()
           - process_fills()
           - update_portfolio()
           - calculate_statistics()
        6. on_market_close() - Session end
        7. shutdown() - Cleanup
    
    Example:
        runtime = StrategyRuntime(strategy, context)
        runtime.initialize()
        runtime.warmup(historical_data)
        runtime.on_market_open()
        runtime.run_loop(bars)
        runtime.on_market_close()
        runtime.shutdown()
    """
    
    def __init__(
        self,
        strategy: Strategy,
        context: StrategyContext,
        config: RuntimeConfig = None
    ):
        """
        Initialize runtime.
        
        Args:
            strategy: Strategy instance to run
            context: Strategy context with dependencies
            config: Runtime configuration
        """
        self._strategy = strategy
        self._context = context
        self._config = config or RuntimeConfig()
        self._phase = RuntimePhase.CREATED
        
        self._state = strategy.state
        self._indicators = IndicatorRegistry()
        
        # Event handlers
        self._event_handlers: Dict[EventType, List[Callable]] = {}
        
        # Statistics
        self._bars_processed = 0
        self._signals_generated = 0
        self._orders_submitted = 0
        self._fills_processed = 0
        
        # Logging
        self._setup_logging()
        
        self._log("Runtime created", "debug")
    
    def _setup_logging(self):
        """Setup logging"""
        log_level = getattr(logging, self._config.log_level.upper())
        logger = logging.getLogger('StrategyRuntime')
        if not logger.handlers:
            handler = logging.StreamHandler()
            handler.setLevel(log_level)
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(log_level)
        self._logger = logger
    
    def _log(self, message: str, level: str = "info"):
        """Log message"""
        log_method = getattr(self._logger, level.lower(), self._logger.info)
        log_method(message)
    
    # ========================================================================
    # LIFECYCLE CONTROL
    # ========================================================================
    
    def initialize(self):
            """
            Initialize strategy and runtime.
        
            - Create strategy context
            - Initialize strategy
            - Register indicators
            - Validate configuration
        
            Emits: OnInitialize
            """
            self._log("Initializing runtime...", "info")
            self._phase = RuntimePhase.INITIALIZING
       
            try:
                # Build RiskEngine from context if not already set
                if self._context.risk_engine is None and self._config.enable_risk_engine:
                    self._context.risk_engine = self._context.build_risk_engine()
                    self._log("RiskEngine built from context configuration", "debug")
                elif self._context.risk_engine is None:
                    self._log("RiskEngine disabled by config", "debug")
           
                # Inject context into strategy (enables buy/sell/get_position)
                self._strategy.set_context(self._context)

                # Emit OnInitialize
                self._emit_event(EventType.ON_INITIALIZE, {
                    'strategy': self._strategy.metadata.name,
                    'timestamp': datetime.now()
                })
           
                # Initialize strategy
                self._strategy.initialize()
                self._strategy._finalize_initialization()
           
                # Register indicators
                self._register_indicators()
           
                # Validate
                self._validate_initialization()
           
                self._phase = RuntimePhase.READY
                self._state.status = StrategyStatus.READY
           
                self._log(f"Runtime initialized - {self._strategy.metadata.name}", "info")
           
            except Exception as e:
                self._phase = RuntimePhase.ERROR
                self._state.status = StrategyStatus.ERROR
                self._state.errors.append(f"Initialization failed: {str(e)}")
                self._log(f"Initialization failed: {str(e)}", "error")
                raise InitializationError(f"Failed to initialize: {str(e)}")
    
    def _register_indicators(self):
        """Register all strategy indicators"""
        # Indicators are registered via strategy.add_indicator()
        # Here we just track them in the registry
        symbols = self._context.data.symbols if self._context.data.symbols else ["default"]
        for indicator_id, indicator in self._strategy._indicators.items():
            symbol = symbols[0]
            self._indicators.add(symbol, indicator_id, indicator)
    
    def _validate_initialization(self):
        """Validate initialization"""
        if not self._strategy.is_initialized:
            raise InitializationError("Strategy not initialized")
        
        if not self._context:
            raise InitializationError("Context not configured")
    
    def warmup(self, historical_data: List[Any]):
        """
        Warmup indicators with historical data.
        
        Args:
            historical_data: List of bars for warmup
        
        Emits: OnWarmup
        """
        self._log(f"Warming up indicators with {len(historical_data)} bars...", "info")
        self._phase = RuntimePhase.WARMUP
        
        try:
            for i, bar in enumerate(historical_data):
                self._process_bar_warmup(bar)
                
                if i % 100 == 0:
                    self._log(f"Warmup progress: {i}/{len(historical_data)}", "debug")
            
            self._log(f"Warmup complete - processed {len(historical_data)} bars", "info")
            self._emit_event(EventType.ON_WARMUP_COMPLETE, {
                'bars_processed': len(historical_data),
                'timestamp': datetime.now()
            })
            
            self._phase = RuntimePhase.READY
            
        except Exception as e:
            self._phase = RuntimePhase.ERROR
            self._log(f"Warmup failed: {str(e)}", "error")
            raise DataError(f"Warmup failed: {str(e)}")
    
    def _process_bar_warmup(self, bar: Any):
        """Process bar during warmup (no trading)"""
        symbol = getattr(bar, 'symbol', 'default')

        # Let the strategy itself see the bar, if it keeps state this
        # loop cannot reach. The registry walked below only holds
        # indicators registered through the Python Strategy API; an NTSL
        # script keeps every indicator and Var inside its own
        # NTSLRuntime, so for those strategies this method used to warm
        # absolutely nothing while _run_backtest still skipped the same
        # bars - warmup_bars was a pure data-discard, and the script
        # started COLD `warmup_bars` bars into the series (measured: 200
        # of 300 bars reached on_bar(), first one 100 bars late). See
        # "Rodada 45" in the development history.
        on_warmup_bar = getattr(self._strategy, "on_warmup_bar", None)
        if callable(on_warmup_bar):
            try:
                on_warmup_bar(bar)
            except Exception as e:
                self._log(f"Warmup strategy update error: {str(e)}", "warning")
        
        # Update indicators
        for indicator_name, indicator in self._indicators.get_all(symbol).items():
            if hasattr(indicator, 'update'):
                # Different indicators have different signatures
                try:
                    if hasattr(indicator, 'period') and indicator.name in ['ATR', 'Stochastic', 'WilliamsR', 'CCI', 'ADX']:
                        # OHLC indicators
                        indicator.update(
                            getattr(bar, 'high', Decimal("0")),
                            getattr(bar, 'low', Decimal("0")),
                            getattr(bar, 'close', Decimal("0"))
                        )
                    else:
                        # Price-only indicators
                        indicator.update(getattr(bar, 'close', Decimal("0")))
                except Exception as e:
                    self._log(f"Warmup indicator update error: {str(e)}", "warning")
    
    def on_market_open(self):
        """
        Called at market open ( session start).
        
        - Emit OnMarketOpen
        - Call strategy.on_start()
        - Prepare for trading
        
        Emits: OnMarketOpen
        """
        self._log("Market open - starting trading session", "info")
        self._phase = RuntimePhase.RUNNING
        self._state.status = StrategyStatus.RUNNING
        
        # Emit OnMarketOpen
        self._emit_event(EventType.ON_MARKET_OPEN, {
            'timestamp': datetime.now(),
            'symbols': self._context.data.symbols
        })
        
        # Call strategy on_start
        self._strategy.on_start()
    
    def on_market_close(self):
        """
        Called at market close (session end).
        
        - Emit OnMarketClose
        - Call strategy.on_stop()
        - Finalize statistics
        
        Emits: OnMarketClose
        """
        self._log("Market close - ending trading session", "info")
        self._phase = RuntimePhase.STOPPING
        
        # Emit OnMarketClose
        self._emit_event(EventType.ON_MARKET_CLOSE, {
            'timestamp': datetime.now(),
            'bars_processed': self._bars_processed,
            'signals_generated': self._signals_generated,
            'orders_submitted': self._orders_submitted
        })
        
        # Call strategy on_stop
        self._strategy.on_stop()
        
        self._phase = RuntimePhase.STOPPED
        self._state.status = StrategyStatus.STOPPED
    
    def run_loop(self, bars: List[Any]):
        """
        Main event loop - process bars.
        
        For each bar:
        1. Receive bar
        2. Update indicators
        3. Generate signals (strategy.on_bar)
        4. Validate risk
        5. Submit orders
        6. Process fills
        7. Update portfolio
        8. Calculate statistics
        
        Args:
            bars: List of bars to process
        
        Emits: OnBar (for each bar)
        """
        self._log(f"Starting run loop with {len(bars)} bars", "info")
        
        for i, bar in enumerate(bars):
            if self._config.max_bars > 0 and i >= self._config.max_bars:
                self._log(f"Max bars reached ({self._config.max_bars})", "info")
                break
            
            self._process_bar(bar)
            
            if self._config.step_through:
                input(f"Bar {i+1}/{len(bars)} - Press Enter to continue...")
        
        self._log(f"Run loop complete - processed {self._bars_processed} bars", "info")
    
    def on_bar(self, bar: Any) -> None:
        """
        Process a single bar through the runtime pipeline.

        Compat alias for ``_process_bar`` — allows external callers
        (e.g. ``BacktestEngine``) to feed bars one at a time.

        Args:
            bar: Bar/candle object with OHLCV attributes.
        """
        self._process_bar(bar)

    def _process_bar(self, bar: Any):
        """
        Process single bar through complete pipeline.
        
        Pipeline:
        1. Receive bar
        2. Generate signals
        3. Risk validation
        4. Execution
        5. Fill processing
        6. Portfolio update
        7. Statistics
        """
        self._bars_processed += 1
        symbol = getattr(bar, 'symbol', 'default')
        timestamp = getattr(bar, 'timestamp', datetime.now())
        
        # Create bar state
        bar_state = BarState(
            symbol=symbol,
            timestamp=timestamp,
            open=getattr(bar, 'open', Decimal("0")),
            high=getattr(bar, 'high', Decimal("0")),
            low=getattr(bar, 'low', Decimal("0")),
            close=getattr(bar, 'close', Decimal("0")),
            volume=getattr(bar, 'volume', Decimal("0")),
            status=2  # COMPLETE
        )
        
        # 1. Emit OnBar
        self._emit_event(EventType.ON_BAR, {
            'bar': bar_state,
            'timestamp': timestamp
        })
        
        # 2. Update indicators
        self._update_indicators(bar, symbol)
        
        # 2a. Process pending orders through execution engine
        exec_engine = getattr(self._context, 'execution_engine', None)
        if exec_engine is not None:
            try:
                exec_engine.process_candle(bar)
            except Exception as e:
                self._log(f"Execution engine error: {str(e)}", "error")
        
        # 3. Strategy logic (generate signals)
        self._strategy.on_bar(bar)
        
        # 4-7 handled by strategy via buy/sell/call methods
    
    def _update_indicators(self, bar: Any, symbol: str):
        """Update all indicators for symbol"""
        for indicator_name, indicator in self._indicators.get_all(symbol).items():
            try:
                if indicator.name in ['ATR', 'Stochastic', 'WilliamsR', 'CCI', 'ADX']:
                    indicator.update(
                        getattr(bar, 'high', Decimal("0")),
                        getattr(bar, 'low', Decimal("0")),
                        getattr(bar, 'close', Decimal("0"))
                    )
                else:
                    indicator.update(getattr(bar, 'close', Decimal("0")))
            except Exception as e:
                self._log(f"Indicator update error ({indicator_name}): {str(e)}", "error")
    
    def _emit_event(self, event_type: EventType, data: Dict[str, Any] = None):
        """Emit event to all registered handlers"""
        event = StrategyEvent(
            event_type=event_type,
            timestamp=datetime.now(),
            strategy_id=self._strategy.metadata.name,
            data=data or {}
        )
        
        # Call registered handlers
        handlers = self._event_handlers.get(event_type, [])
        for handler in handlers:
            try:
                handler(event)
            except Exception as e:
                self._log(f"Event handler error ({event_type}): {str(e)}", "error")
        
        # Call strategy event hooks
        self._call_strategy_event_hook(event_type, event)
    
    def _call_strategy_event_hook(self, event_type: EventType, event: StrategyEvent):
        """Call strategy event hook if defined"""
        hook_map = {
            EventType.ON_INITIALIZE: None,
            EventType.ON_START: lambda: self._strategy.on_start(),
            EventType.ON_MARKET_OPEN: None,
            EventType.ON_BAR: lambda: None,  # Already called in _process_bar
            EventType.ON_SIGNAL: None,
            EventType.ON_ORDER: lambda: self._strategy.on_order(event.data.get('order')),
            EventType.ON_FILL: lambda: self._strategy.on_fill(event.data.get('fill')),
            EventType.ON_POSITION: lambda: self._strategy.on_position(event.data.get('position')),
            EventType.ON_MARKET_CLOSE: None,
            EventType.ON_STOP: lambda: self._strategy.on_stop(),
        }
        
        hook = hook_map.get(event_type)
        if hook:
            try:
                hook()
            except Exception as e:
                self._log(f"Strategy event hook error ({event_type}): {str(e)}", "error")
    
    # ========================================================================
    # EVENT REGISTRATION
    # ========================================================================
    
    def on(self, event_type: EventType, handler: Callable):
        """
        Register event handler.
        
        Args:
            event_type: Event type to listen for
            handler: Callback function
        
        Example:
            runtime.on(EventType.ON_FILL, lambda e: print(f"Fill: {e.data}"))
        """
        if event_type not in self._event_handlers:
            self._event_handlers[event_type] = []
        self._event_handlers[event_type].append(handler)
    
    def off(self, event_type: EventType, handler: Callable = None):
        """
        Unregister event handler.
        
        Args:
            event_type: Event type
            handler: Specific handler to remove (None = all)
        """
        if event_type in self._event_handlers:
            if handler:
                self._event_handlers[event_type].remove(handler)
            else:
                self._event_handlers[event_type] = []
    
    # ========================================================================
    # STATISTICS
    # ========================================================================
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get runtime statistics"""
        return {
            'phase': self._phase.name,
            'status': self._state.status.name,
            'bars_processed': self._bars_processed,
            'signals_generated': self._signals_generated,
            'orders_submitted': self._orders_submitted,
            'fills_processed': self._fills_processed,
            'errors': len(self._state.errors),
            'indicators_registered': sum(
                len(self._indicators.get_all(symbol))
                for symbol in self._indicators.symbols()
            )
        }
    
    # ========================================================================
    # SHUTDOWN
    # ========================================================================
    
    def shutdown(self):
        """
        Shutdown runtime.
        
        - Call on_market_close if running
        - Call strategy.on_stop()
        - Emit OnShutdown
        - Cleanup resources
        
        Emits: OnShutdown
        """
        self._log("Shutting down runtime...", "info")
        
        if self._phase == RuntimePhase.RUNNING:
            self.on_market_close()
        
        # Emit OnShutdown
        self._emit_event(EventType.ON_SHUTDOWN, {
            'timestamp': datetime.now(),
            'final_statistics': self.get_statistics()
        })
        
        self._phase = RuntimePhase.STOPPED
        self._state.status = StrategyStatus.STOPPED
        
        self._log("Runtime shutdown complete", "info")
    
    # ========================================================================
    # PROPERTIES
    # ========================================================================
    
    @property
    def phase(self) -> RuntimePhase:
        """Get current phase"""
        return self._phase
    
    @property
    def is_running(self) -> bool:
        """Check if runtime is running"""
        return self._phase == RuntimePhase.RUNNING
    
    @property
    def is_ready(self) -> bool:
        """Check if runtime is ready"""
        return self._phase == RuntimePhase.READY
    
    @property
    def has_errors(self) -> bool:
        """Check if runtime has errors"""
        return self._phase == RuntimePhase.ERROR or len(self._state.errors) > 0


__all__ = [
    'StrategyRuntime',
    'RuntimeConfig',
    'RuntimePhase'
]