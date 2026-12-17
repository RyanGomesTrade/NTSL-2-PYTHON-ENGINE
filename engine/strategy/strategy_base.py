"""
Strategy Base Class

Abstract base class defining the strategy lifecycle interface.
All user strategies must inherit from this class.

Lifecycle hooks:
- initialize(): One-time setup (indicators, parameters)
- on_start(): Called at start of backtest/live trading
- on_bar(): Called on each completed bar
- on_tick(): Called on each tick (if available)
- on_order(): Called on order submission
- on_fill(): Called on order execution
- on_position(): Called on position change
- on_stop(): Called at end of backtest/live trading
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Optional, Dict, Any, List

from .context import StrategyContext
from .state import StrategyState
from .execution_context import ExecutionContext


@dataclass
class StrategyMetadata:
    """Strategy metadata"""
    name: str = "Unnamed Strategy"
    version: str = "1.0.0"
    author: str = ""
    description: str = ""
    timeframe: str = "5m"
    instruments: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)


class Strategy(ABC):
    """
    Abstract base class for all trading strategies.
    
    Defines the lifecycle interface that all strategies must implement.
    The StrategyRuntime calls these methods at appropriate times.
    
    Lifecycle:
        1. __init__() - Strategy instance created
        2. initialize() - One-time setup (indicators, parameters)
        3. on_start() - Called before first bar
        4. on_bar() - Called on each bar (main logic)
        5. on_tick() - Called on each tick (optional, high-frequency)
        6. on_order() - Called on order submission
        7. on_fill() - Called on order execution
        8. on_position() - Called on position change
        9. on_stop() - Called at end
    
    Example:
        class MyMovingAverageStrategy(Strategy):
            metadata = StrategyMetadata(
                name="Moving Average Crossover",
                version="1.0.0",
                description="SMA crossover strategy",
                instruments=["WDO", "WIN"]
            )
            
            def initialize(self):
                self.sma_fast = self.add_indicator('sma', period=9)
                self.sma_slow = self.add_indicator('sma', period=21)
            
            def on_bar(self, bar):
                if self.sma_fast > self.sma_slow:
                    self.buy(symbol=bar.symbol, quantity=1)
                elif self.sma_fast < self.sma_slow:
                    self.sell(symbol=bar.symbol, quantity=1)
    """
    
    # Class-level metadata (override in subclasses)
    metadata: StrategyMetadata = StrategyMetadata()
    
    def __init__(self, context: StrategyContext = None):
        """
        Initialize strategy instance.
        
        Args:
            context: Strategy context with configuration and dependencies
        """
        self._context = context
        self._state = StrategyState()
        self._indicators: Dict[str, Any] = {}
        self._positions: Dict[str, Any] = {}
        self._orders: Dict[str, Any] = {}
        self._initialized = False
        
        # Create execution context if dependencies available
        self._exec_context: Optional[ExecutionContext] = None
        if context and context.execution_engine and context.portfolio:
            self._exec_context = ExecutionContext(
                execution_engine=context.execution_engine,
                portfolio=context.portfolio,
                risk_engine=context.risk_engine,
                strategy_context=context
            )

    def set_context(self, context: StrategyContext) -> None:
        """
        Inject or replace the strategy context after construction.

        This allows the ``StrategyRuntime`` to inject the context
        into strategies that were created without one (e.g. by
        ``BacktestEngine`` when the user passes a bare strategy instance).

        Args:
            context: Strategy context with execution and portfolio deps.
        """
        self._context = context
        if context and context.execution_engine and context.portfolio:
            self._exec_context = ExecutionContext(
                execution_engine=context.execution_engine,
                portfolio=context.portfolio,
                risk_engine=context.risk_engine,
                strategy_context=context
            )
    
    @property
    def context(self) -> Optional[StrategyContext]:
        """Get strategy context"""
        return self._context

    @property
    def exec_context(self) -> Optional[ExecutionContext]:
        """Get execution context - primary interface for trading"""
        return self._exec_context

    @property
    def state(self) -> StrategyState:
        """Get current strategy state"""
        return self._state
    
    @property
    def is_initialized(self) -> bool:
        """Check if strategy is initialized"""
        return self._initialized
    
    # ========================================================================
    # LIFECYCLE HOOKS (Override these in your strategy)
    # ========================================================================
    
    def initialize(self):
        """
        One-time initialization.
        
        Called once after strategy creation. Use this to:
        - Create and register indicators
        - Load external data
        - Set up parameters
        - Initialize state variables
        
        Example:
            def initialize(self):
                # Add indicators
                self.sma_fast = self.add_indicator('sma', period=9)
                self.sma_slow = self.add_indicator('sma', period=21)
                self.rsi = self.add_indicator('rsi', period=14)
                
                # Load parameters
                self.risk_per_trade = self.get_param('risk_per_trade', Decimal('0.02'))
        """
        pass
    
    def on_start(self):
        """
        Called at the start of backtest/live trading.
        
        Called after initialize() but before the first bar.
        Use this to:
        - Log startup messages
        - Perform pre-flight checks
        - Initialize per-session state
        
        Example:
            def on_start(self):
                self.log(f"Starting {self.metadata.name}")
                self.log(f"Initial capital: {self.context.initial_capital}")
        """
        pass
    
    def on_warmup_bar(self, bar: Any):
        """Called once per warmup bar, before trading starts.

        Default: does nothing - a strategy whose indicators are
        registered through this class's own indicator API is warmed by
        StrategyRuntime automatically and needs no hook.

        Override it when the strategy owns state the runtime cannot
        reach (NTSLStrategy does: every indicator and Var lives inside
        its NTSLRuntime). Implementations MUST NOT place orders - the
        broker is not running yet.
        """
        return None

    def on_bar(self, bar: Any):
        """
        Called on each completed bar.
        
        This is the main entry point for strategy logic.
        Called for each symbol the strategy is monitoring.
        
        Args:
            bar: Bar data with OHLCV and timestamp
        
        Example:
            def on_bar(self, bar):
                # Get indicator values
                sma_fast = self.indicator_value('sma_fast', bar.symbol)
                sma_slow = self.indicator_value('sma_slow', bar.symbol)
                
                # Trading logic
                if sma_fast > sma_slow and not self.has_position(bar.symbol):
                    self.buy(symbol=bar.symbol, quantity=1)
                elif sma_fast < sma_slow and self.has_position(bar.symbol):
                    self.sell(symbol=bar.symbol, quantity=1)
        """
        pass
    
    def on_tick(self, tick: Any):
        """
        Called on each tick (if available).
        
        Only called in live trading or high-frequency backtests.
        For most strategies, on_bar() is sufficient.
        
        Args:
            tick: Tick data with bid, ask, last, volume
        
        Example:
            def on_tick(self, tick):
                # Update real-time indicators
                self.update_indicators(tick)
                
                # Check for immediate execution opportunities
                if self.should_execute(tick):
                    self.submit_order(tick)
        """
        pass
    
    def on_order(self, order: Any):
        """
        Called when an order is submitted.
        
        Args:
            order: Order object with details
        
        Example:
            def on_order(self, order):
                self.log(f"Order submitted: {order.side} {order.quantity} @ {order.price}")
                self._orders[order.id] = order
        """
        pass
    
    def on_fill(self, fill: Any):
        """
        Called when an order is executed (filled).
        
        Args:
            fill: Fill object with execution details
        
        Example:
            def on_fill(self, fill):
                self.log(f"Fill: {fill.side} {fill.quantity} @ {fill.price}")
                
                # Update P&L
                pnl = self.calculate_fill_pnl(fill)
                self._state.realized_pnl += pnl
        """
        pass
    
    def on_position(self, position: Any):
        """
        Called when a position changes.
        
        Args:
            position: Position object with current state
        
        Example:
            def on_position(self, position):
                self._positions[position.symbol] = position
                
                # Check for rebalancing
                if position.unrealized_pnl > self.take_profit_threshold:
                    self.close_position(position.symbol)
        """
        pass
    
    def on_stop(self):
        """
        Called at the end of backtest/live trading.
        
        Use this to:
        - Log final statistics
        - Clean up resources
        - Save state for analysis
        
        Example:
            def on_stop(self):
                self.log(f"Final P&L: {self._state.total_pnl}")
                self.log(f"Win rate: {self._state.win_rate}%")
                self.save_results()
        """
        pass
    
    # ========================================================================
    # HELPER METHODS (Available to all strategies)
    # ========================================================================
    
    def add_indicator(self, name: str, **kwargs) -> Any:
        """
        Add an indicator to the strategy.
        
        Args:
            name: Indicator name (sma, ema, rsi, etc.)
            **kwargs: Indicator parameters
        
        Returns:
            Indicator instance
        
        Example:
            sma = self.add_indicator('sma', period=20)
            rsi = self.add_indicator('rsi', period=14)
        """
        from .indicators import IndicatorFactory
        
        indicator = IndicatorFactory.create(name, **kwargs)
        indicator_id = f"{name}_{len(self._indicators)}"
        self._indicators[indicator_id] = indicator
        return indicator
    
    def indicator_value(self, indicator_id: str, symbol: str = None) -> Optional[Decimal]:
        """
        Get current value of an indicator.
        
        Args:
            indicator_id: Indicator identifier
            symbol: Optional symbol (for multi-symbol strategies)
        
        Returns:
            Current indicator value or None
        """
        indicator = self._indicators.get(indicator_id)
        if indicator:
            return indicator.last_value
        return None
    
    def has_position(self, symbol: str) -> bool:
        """
        Check if strategy has a position in a symbol.
        
        Args:
            symbol: Symbol to check
        
        Returns:
            True if position exists and is non-zero
        """
        position = self._positions.get(symbol)
        return position is not None and position.quantity != Decimal("0")
    
    def get_position(self, symbol: str) -> Any:
        """
        Get current position for a symbol.

        Returns an empty (FLAT) Position when no position exists
        for the given symbol — never returns None.

        Args:
            symbol: Symbol to query

        Returns:
            Position object (FLAT if no position exists)
        """
        # Try execution context portfolio first (authoritative)
        if self._exec_context is not None:
            try:
                pos = self._exec_context.get_position(symbol)
                if pos is not None and pos.quantity > Decimal("0"):
                    return pos
            except Exception:
                pass
        # Try to get from execution engine directly via context
        if self._context and self._context.execution_engine:
            try:
                eng_portfolio = self._context.execution_engine.portfolio
                if eng_portfolio:
                    pos = eng_portfolio.get_position(symbol)
                    if pos is not None and not pos.is_flat:
                        return pos
            except Exception:
                pass
        # Fallback to local cache
        position = self._positions.get(symbol)
        if position is None:
            from ..execution.position import Position, PositionSide
            position = Position(symbol=symbol)
        return position
    
    def buy(self, symbol: str, quantity: Decimal, price: Decimal = None, **kwargs):
        """
        Submit a buy order via execution context.
        
        Args:
            symbol: Symbol to buy
            quantity: Order quantity
            price: Limit price (None for market order)
            **kwargs: Additional order parameters
        
        Returns:
            OrderResult from execution context
        """
        if not self._exec_context:
            raise RuntimeError("Execution context not available - strategy not initialized")
        return self._exec_context.buy(symbol, quantity, price)
    
    def sell(self, symbol: str, quantity: Decimal, price: Decimal = None, **kwargs):
        """
        Submit a sell order via execution context.
        
        Args:
            symbol: Symbol to sell
            quantity: Order quantity
            price: Limit price (None for market order)
            **kwargs: Additional order parameters
        
        Returns:
            OrderResult from execution context
        """
        if not self._exec_context:
            raise RuntimeError("Execution context not available - strategy not initialized")
        return self._exec_context.sell(symbol, quantity, price)
    
    def close_position(self, symbol: str):
        """
        Close current position in a symbol via execution context.
        
        Args:
            symbol: Symbol to close
        """
        if not self._exec_context:
            raise RuntimeError("Execution context not available - strategy not initialized")
        self._exec_context.close_position(symbol)
    
    def log(self, message: str, level: str = "info"):
        """
        Log a message.
        
        Args:
            message: Log message
            level: Log level (info, warning, error, debug)
        """
        if self._context and self._context.logger:
            self._context.logger.log(level, message)
        else:
            # Fallback to print
            timestamp = datetime.now().isoformat()
            print(f"[{timestamp}] [{level.upper()}] {message}")
    
    def get_param(self, name: str, default: Any = None) -> Any:
        """
        Get strategy parameter.
        
        Args:
            name: Parameter name
            default: Default value if not found
        
        Returns:
            Parameter value or default
        """
        if self._context and self._context.parameters:
            return self._context.parameters.get(name, default)
        return default
    
    def set_state_variable(self, name: str, value: Any):
        """
        Set a custom state variable.
        
        Args:
            name: Variable name
            value: Variable value
        """
        self._state.custom_variables[name] = value
    
    def get_state_variable(self, name: str, default: Any = None) -> Any:
        """
        Get a custom state variable.
        
        Args:
            name: Variable name
            default: Default value if not found
        
        Returns:
            Variable value or default
        """
        return self._state.custom_variables.get(name, default)
    
    # ========================================================================
    # FINALIZATION
    # ========================================================================
    
    def _finalize_initialization(self):
        """Called by runtime after initialize() completes"""
        self._initialized = True
        self._state.phase = "ready"
    
    def _update_state(self):
        """Update strategy state (called by runtime)"""
        self._state.last_update = datetime.now()
        self._state.bar_count += 1


__all__ = ['Strategy', 'StrategyMetadata']