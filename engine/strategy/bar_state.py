"""
Strategy Context - Complete Bar-State Interface

Provides natural access to:
- Current candle (bar)
- Historical candles
- Indicators (self.ema20.value)
- Portfolio state
- Broker state
- Positions
- Orders
- Time & session
- Risk manager
- Statistics
"""
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Optional, Dict, Any, List, TYPE_CHECKING

if TYPE_CHECKING:
    from ..execution import ExecutionEngine, Portfolio, RiskEngine


# ============================================================================
# BAR STATE - Natural Bar Access
# ============================================================================

@dataclass
class BarState:
    """
    Current bar state with natural property access.
    
    Updated automatically by runtime on each bar.
    
    Properties:
        symbol: Trading symbol
        open: Open price
        high: High price
        low: Low price
        close: Close price
        volume: Volume
        timestamp: Bar timestamp
        
    Example:
        def on_bar(self, bar: BarState):
            print(f"{bar.symbol} closed at {bar.close}")
            if bar.close > bar.open:
                print("Bullish candle")
    """
    symbol: str = ""
    open: Decimal = Decimal("0")
    high: Decimal = Decimal("0")
    low: Decimal = Decimal("0")
    close: Decimal = Decimal("0")
    volume: Decimal = Decimal("0")
    timestamp: Optional[datetime] = None
    
    @property
    def is_bullish(self) -> bool:
        """True if close > open"""
        return self.close > self.open
    
    @property
    def is_bearish(self) -> bool:
        """True if close < open"""
        return self.close < self.open
    
    @property
    def range(self) -> Decimal:
        """High - Low"""
        return self.high - self.low
    
    @property
    def body(self) -> Decimal:
        """Absolute body size |close - open|"""
        return abs(self.close - self.open)
    
    @property
    def upper_shadow(self) -> Decimal:
        """Upper shadow length"""
        return self.high - max(self.open, self.close)
    
    @property
    def lower_shadow(self) -> Decimal:
        """Lower shadow length"""
        return min(self.open, self.close) - self.low


@dataclass
class HistoricalBar:
    """Historical bar for backtesting"""
    symbol: str
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    timestamp: datetime


# ============================================================================
# INDICATOR WRAPPER - Natural Indicator Access
# ============================================================================

class IndicatorWrapper:
    """
    Wrapper for natural indicator access: self.ema20.value
    
    Provides:
        .value - Current indicator value
        .values - List of recent values
        .last(n) - Last n values
        .crossed_above(other) - True if just crossed above
        .crossed_below(other) - True if just crossed below
        .is_rising - True if trending up
        .is_falling - True if trending down
    
    Example:
        # Access value
        if self.rsi.value > Decimal("70"):
            print("Overbought")
        
        # Crossover
        if self.ema20.crossed_above(self.ema200):
            print("Golden cross!")
        
        # Trend
        if self.ema20.is_rising:
            print("Uptrend")
    """
    
    def __init__(self, indicator: Any, name: str):
        """
        Wrap an indicator.
        
        Args:
            indicator: Underlying indicator instance
            name: Indicator name/ID
        """
        self._indicator = indicator
        self._name = name
        self._prev_value: Optional[Decimal] = None
    
    @property
    def value(self) -> Optional[Decimal]:
        """Get current indicator value"""
        if hasattr(self._indicator, 'last_value'):
            return self._indicator.last_value
        return None
    
    @property
    def values(self) -> List[Decimal]:
        """Get list of all values"""
        if hasattr(self._indicator, 'values'):
            return self._indicator.values
        return []
    
    def last(self, n: int = 1) -> List[Decimal]:
        """Get last n values"""
        values = self.values
        if n >= len(values):
            return values
        return values[-n:]
    
    @property
    def is_rising(self) -> bool:
        """True if current value > previous"""
        if self._prev_value is None or self.value is None:
            return False
        return self.value > self._prev_value
    
    @property
    def is_falling(self) -> bool:
        """True if current value < previous"""
        if self._prev_value is None or self.value is None:
            return False
        return self.value < self._prev_value
    
    def crossed_above(self, other: 'IndicatorWrapper') -> bool:
        """True if this indicator just crossed above other"""
        if self.value is None or other.value is None:
            return False
        if self._prev_value is None or other._prev_value is None:
            return False
        
        return (self._prev_value <= other._prev_value and 
                self.value > other.value)
    
    def crossed_below(self, other: 'IndicatorWrapper') -> bool:
        """True if this indicator just crossed below other"""
        if self.value is None or other.value is None:
            return False
        if self._prev_value is None or other._prev_value is None:
            return False
        
        return (self._prev_value >= other._prev_value and 
                self.value < other.value)
    
    def __str__(self) -> str:
        return f"{self._name}({self.value})"
    
    def __repr__(self) -> str:
        return f"IndicatorWrapper({self._name}={self.value})"


# ============================================================================
# SIGNAL SYSTEM
# ============================================================================

from enum import Enum, auto


class SignalType(Enum):
    """
    Signal types for strategy decisions.
    
    Signal values:
        BUY - Open long position
        SELL - Open short position
        EXIT - Close current position
        STOP - Stop loss triggered
        TAKE_PROFIT - Take profit triggered
        NONE - No action
    """
    NONE = auto()
    BUY = auto()
    SELL = auto()
    EXIT = auto()
    STOP = auto()
    TAKE_PROFIT = auto()


@dataclass
class Signal:
    """
    Trading signal object.
    
    Attributes:
        signal_type: Type of signal (BUY, SELL, EXIT, etc.)
        symbol: Trading symbol
        strength: Signal strength (WEAK, NORMAL, STRONG)
        price: Entry/exit price
        quantity: Order quantity
        stop_loss: Optional stop loss price
        take_profit: Optional take profit price
        metadata: Optional signal metadata
    
    Example:
        signal = Signal(
            signal_type=SignalType.BUY,
            symbol="WDO",
            strength=SignalStrength.STRONG,
            price=bar.close,
            quantity=Decimal("1"),
            stop_loss=bar.low * Decimal("0.99"),
            take_profit=bar.close * Decimal("1.02")
        )
    """
    signal_type: SignalType = SignalType.NONE
    symbol: str = ""
    strength: 'SignalStrength' = None
    price: Decimal = Decimal("0")
    quantity: Decimal = Decimal("0")
    stop_loss: Optional[Decimal] = None
    take_profit: Optional[Decimal] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def is_valid(self) -> bool:
        """True if signal is valid (has type, symbol, quantity)"""
        return (self.signal_type != SignalType.NONE and 
                self.symbol and 
                self.quantity > Decimal("0"))
    
    @property
    def has_stop_loss(self) -> bool:
        """True if stop loss is set"""
        return self.stop_loss is not None
    
    @property
    def has_take_profit(self) -> bool:
        """True if take profit is set"""
        return self.take_profit is not None


class SignalStrength(Enum):
    """Signal strength levels"""
    WEAK = "weak"
    NORMAL = "normal"
    STRONG = "strong"


# ============================================================================
# TRADING SESSION
# ============================================================================

@dataclass
class TradingSession:
    """
    Current trading session state.
    
    Properties:
        is_open: True if market is open
        is_pre_market: True if pre-market session
        is_post_market: True if post-market session
        session_start: Session start time
        session_end: Session end time
        bars_remaining: Bars remaining in session
        current_bar: Current bar number in session
    
    Example:
        if ctx.session.is_open:
            print(f"Bar {ctx.session.current_bar} of session")
    """
    is_open: bool = False
    is_pre_market: bool = False
    is_post_market: bool = False
    session_start: Optional[datetime] = None
    session_end: Optional[datetime] = None
    bars_remaining: int = 0
    current_bar: int = 0
    
    @property
    def is_last_bar(self) -> bool:
        """True if this is the last bar of the session"""
        return self.bars_remaining == 1
    
    @property
    def bar_percent(self) -> float:
        """Percentage of session completed"""
        if self.bars_remaining == 0:
            return 100.0
        total = self.current_bar + self.bars_remaining
        return (self.current_bar / total) * 100 if total > 0 else 0.0


# ============================================================================
# COMPLETE CONTEXT INTERFACE
# ============================================================================

class StrategyContextInterface:
    """
    Complete context interface exposed to strategies.
    
    Provides natural access to:
    - bar: Current bar (BarState)
    - bars: Historical bars
    - indicators: Indicator registry with natural access
    - portfolio: Portfolio state
    - broker: Broker state
    - positions: Current positions
    - orders: Pending orders
    - time: Current time
    - session: Trading session
    - risk: Risk manager
    - stats: Statistics
    
    Example:
        class MyStrategy(Strategy):
            def on_bar(self, bar: BarState):
                # Access bar
                print(f"{bar.symbol} @ {bar.close}")
                
                # Access indicators naturally
                if self.ema20.value > self.ema200.value:
                    print("Uptrend")
                
                # Access portfolio
                print(f"Cash: {self.context.portfolio.cash}")
                
                # Access positions
                if "WDO" in self.context.positions:
                    pos = self.context.positions["WDO"]
                    print(f"Position: {pos.quantity}")
                
                # Access broker
                print(f"Pending orders: {len(self.context.broker.pending_orders)}")
                
                # Access session
                if self.context.session.is_last_bar:
                    print("Last bar of session")
                
                # Access risk
                if self.context.risk.can_trade("WDO", Decimal("1")):
                    self.buy("WDO", Decimal("1"))
                
                # Access statistics
                print(f"Win rate: {self.context.stats.win_rate:.2f}")
    """
    
    def __init__(self):
        """Initialize context interface"""
        # Bar state
        self.bar: Optional[BarState] = None
        self.bars: Dict[str, List[HistoricalBar]] = {}
        
        # Indicators (populated by runtime)
        self._indicators: Dict[str, IndicatorWrapper] = {}
        
        # Portfolio & Broker
        self.portfolio: Optional['Portfolio'] = None
        self.broker: Optional[Any] = None
        
        # Positions & Orders
        self.positions: Dict[str, Any] = {}
        self.orders: Dict[str, Any] = {}
        
        # Time & Session
        self.current_time: Optional[datetime] = None
        self.session: Optional[TradingSession] = None
        
        # Risk & Stats
        self.risk: Optional['RiskEngine'] = None
        self.stats: Optional[Any] = None
    
    def __getattr__(self, name: str) -> Any:
        """
        Natural indicator access: self.ema20.value
        """
        if name in self._indicators:
            return self._indicators[name]
        raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")
    
    def register_indicator(self, name: str, indicator: Any):
        """
        Register an indicator for natural access.
        
        Args:
            name: Indicator name (e.g., "ema20")
            indicator: Indicator instance
        """
        self._indicators[name] = IndicatorWrapper(indicator, name)
    
    def update_bar(self, bar_data: Dict[str, Any]):
        """
        Update current bar from bar data.
        
        Called automatically by runtime.
        
        Args:
            bar_data: Dictionary with OHLCV data
        """
        self.bar = BarState(
            symbol=bar_data.get('symbol', ''),
            open=Decimal(str(bar_data.get('open', '0'))),
            high=Decimal(str(bar_data.get('high', '0'))),
            low=Decimal(str(bar_data.get('low', '0'))),
            close=Decimal(str(bar_data.get('close', '0'))),
            volume=Decimal(str(bar_data.get('volume', '0'))),
            timestamp=bar_data.get('timestamp')
        )
        
        # Update previous values for all indicators
        for indicator in self._indicators.values():
            indicator._prev_value = indicator.value


# ============================================================================
# ORDER API - Simple Methods
# ============================================================================

class OrderAPI:
    """
    Simple order API for strategies.
    
    Methods:
        buy(symbol, quantity) - Market buy
        sell(symbol, quantity) - Market sell
        buy_limit(symbol, quantity, price) - Limit buy
        sell_limit(symbol, quantity, price) - Limit sell
        stop_loss(symbol, quantity, stop_price) - Stop order
        take_profit(symbol, quantity, target_price) - Limit order
        close_position(symbol) - Close position
        cancel_order(order_id) - Cancel order
        cancel_all_orders() - Cancel all orders
    
    Example:
        # Market orders
        self.buy("WDO", Decimal("1"))
        self.sell("WDO", Decimal("1"))
        
        # Limit orders
        self.buy_limit("WDO", Decimal("1"), Decimal("118500"))
        self.sell_limit("WDO", Decimal("1"), Decimal("118600"))
        
        # Stop orders
        self.stop_loss("WDO", Decimal("1"), Decimal("118000"))
        self.take_profit("WDO", Decimal("1"), Decimal("119000"))
        
        # Close position
        self.close_position("WDO")
        
        # Cancel orders
        self.cancel_order("MO123")
        self.cancel_all_orders()
    """
    
    def __init__(self, context: StrategyContextInterface):
        self._context = context
    
    def buy(self, symbol: str, quantity: Decimal) -> Any:
        """Submit market buy order"""
        return self._submit_order(symbol, "BUY", quantity, "MARKET")
    
    def sell(self, symbol: str, quantity: Decimal) -> Any:
        """Submit market sell order"""
        return self._submit_order(symbol, "SELL", quantity, "MARKET")
    
    def buy_limit(self, symbol: str, quantity: Decimal, price: Decimal) -> Any:
        """Submit limit buy order"""
        return self._submit_order(symbol, "BUY", quantity, "LIMIT", price)
    
    def sell_limit(self, symbol: str, quantity: Decimal, price: Decimal) -> Any:
        """Submit limit sell order"""
        return self._submit_order(symbol, "SELL", quantity, "LIMIT", price)
    
    def stop_loss(self, symbol: str, quantity: Decimal, stop_price: Decimal) -> Any:
        """Submit stop order (stop loss)"""
        return self._submit_order(symbol, "SELL" if quantity > Decimal("0") else "BUY", 
                                  quantity, "STOP", stop_price)
    
    def take_profit(self, symbol: str, quantity: Decimal, target_price: Decimal) -> Any:
        """Submit limit order (take profit)"""
        return self._submit_order(symbol, "SELL" if quantity > Decimal("0") else "BUY", 
                                  quantity, "LIMIT", target_price)
    
    def close_position(self, symbol: str) -> Any:
        """Close current position in symbol"""
        # Would need position lookup
        pass
    
    def cancel_order(self, order_id: str) -> bool:
        """Cancel order by ID"""
        pass
    
    def cancel_all_orders(self, symbol: Optional[str] = None) -> int:
        """Cancel all pending orders"""
        pass
    
    def _submit_order(self, symbol: str, side: str, quantity: Decimal, 
                     order_type: str, price: Optional[Decimal] = None) -> Any:
        """Internal order submission"""
        pass


__all__ = [
    'BarState',
    'HistoricalBar',
    'IndicatorWrapper',
    'SignalType',
    'Signal',
    'SignalStrength',
    'TradingSession',
    'StrategyContextInterface',
    'OrderAPI'
]