"""
Strategy Runtime Events

Event-driven architecture for strategy execution.
All components communicate through strongly-typed events.
"""
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Optional, Dict, Any, List
from enum import Enum, auto
from uuid import uuid4


class EventType(Enum):
    """
    Event types for strategy runtime.
    
    Events flow through the system:
    ON_INITIALIZE → ON_START → ON_MARKET_OPEN → ON_BAR → ON_SIGNAL → ON_ORDER → ON_FILL → ON_POSITION → ON_STATISTICS_UPDATE → ON_MARKET_CLOSE → ON_SHUTDOWN
    """
    # Lifecycle
    ON_INITIALIZE = auto()
    ON_START = auto()
    ON_STOP = auto()
    ON_SHUTDOWN = auto()
    
    # Market
    ON_MARKET_OPEN = auto()
    ON_MARKET_CLOSE = auto()
    
    # Data
    ON_BAR = auto()
    ON_TICK = auto()
    ON_WARMUP_COMPLETE = auto()
    
    # Trading
    ON_SIGNAL = auto()
    ON_ORDER = auto()
    ON_FILL = auto()
    
    # Position
    ON_POSITION = auto()  # Alias for ON_POSITION_UPDATE
    ON_POSITION_OPENED = auto()
    ON_POSITION_CLOSED = auto()
    ON_POSITION_UPDATE = auto()
    
    # Risk
    ON_STOP_LOSS = auto()
    ON_TAKE_PROFIT = auto()
    ON_RISK_BREACH = auto()
    
    # Performance
    ON_STATISTICS_UPDATE = auto()
    RISK_WARNING = auto()
    
    # Performance
    PERFORMANCE_UPDATE = auto()
    METRIC_CALCULATED = auto()
    
    # Lifecycle
    STRATEGY_STARTED = auto()
    STRATEGY_STOPPED = auto()
    ERROR_OCCURRED = auto()


@dataclass(frozen=True)
class StrategyEvent:
    """
    Base class for all strategy events.
    
    Immutable event with timestamp and metadata.
    """
    event_type: EventType
    timestamp: datetime
    strategy_id: str
    symbol: Optional[str] = None
    data: Dict[str, Any] = field(default_factory=dict)
    event_id: str = field(default_factory=lambda: str(uuid4()))
    
    def __post_init__(self):
        if not isinstance(self.timestamp, datetime):
            object.__setattr__(self, 'timestamp', datetime.now())


@dataclass(frozen=True)
class MarketDataEvent(StrategyEvent):
    """
    Market data update event.
    
    Carries OHLCV data and triggers indicator updates.
    """
    open: Decimal = Decimal("0")
    high: Decimal = Decimal("0")
    low: Decimal = Decimal("0")
    close: Decimal = Decimal("0")
    volume: Decimal = Decimal("0")
    trades: int = 0
    is_bar_complete: bool = False
    
    def __post_init__(self):
        super().__post_init__()
        if self.event_type not in (EventType.MARKET_DATA, EventType.BAR_CLOSE, EventType.BAR_OPEN):
            raise ValueError(f"Invalid event type for MarketDataEvent: {self.event_type}")
    
    @property
    def price_range(self) -> Decimal:
        """High - Low range"""
        return self.high - self.low
    
    @property
    def body_size(self) -> Decimal:
        """Close - Open body size"""
        return abs(self.close - self.open)
    
    @property
    def is_bullish(self) -> bool:
        """Check if bar is bullish"""
        return self.close > self.open
    
    @property
    def is_bearish(self) -> bool:
        """Check if bar is bearish"""
        return self.close < self.open


@dataclass(frozen=True)
class SignalEvent(StrategyEvent):
    """
    Signal generation event.
    
    Carries trading signal with strength and metadata.
    """
    signal_type: str = "LONG"  # LONG, SHORT, CLOSE
    strength: Decimal = Decimal("0")
    entry_price: Optional[Decimal] = None
    stop_loss: Optional[Decimal] = None
    take_profit: Optional[Decimal] = None
    quantity: Optional[Decimal] = None
    reason: str = ""
    indicators: Dict[str, Decimal] = field(default_factory=dict)
    
    def __post_init__(self):
        super().__post_init__()
        if self.event_type != EventType.SIGNAL_GENERATED:
            raise ValueError(f"Invalid event type for SignalEvent: {self.event_type}")
    
    @property
    def is_valid(self) -> bool:
        """Check if signal has minimum required data"""
        return (
            self.signal_type in ("LONG", "SHORT", "CLOSE") and
            self.strength > Decimal("0") and
            self.entry_price is not None
        )
    
    @property
    def risk_reward_ratio(self) -> Optional[Decimal]:
        """Calculate R:R ratio if stop and target are set"""
        if self.stop_loss is None or self.take_profit is None:
            return None
        
        if self.signal_type == "LONG":
            risk = self.entry_price - self.stop_loss
            reward = self.take_profit - self.entry_price
        else:  # SHORT
            risk = self.stop_loss - self.entry_price
            reward = self.entry_price - self.take_profit
        
        if risk <= Decimal("0"):
            return None
        
        return abs(reward / risk)


@dataclass(frozen=True)
class OrderEvent(StrategyEvent):
    """
    Order submission event.
    
    Carries order details for execution engine.
    """
    order_type: str = "MARKET"  # MARKET, LIMIT, STOP, STOP_LIMIT
    side: str = "BUY"  # BUY, SELL
    quantity: Decimal = Decimal("0")
    limit_price: Optional[Decimal] = None
    stop_price: Optional[Decimal] = None
    time_in_force: str = "DAY"  # DAY, GTC, IOC, FOK
    signal_event_id: Optional[str] = None
    
    def __post_init__(self):
        super().__post_init__()
        if self.event_type not in (EventType.ORDER_SUBMITTED,):
            raise ValueError(f"Invalid event type for OrderEvent: {self.event_type}")
    
    @property
    def is_market_order(self) -> bool:
        return self.order_type == "MARKET"
    
    @property
    def is_limit_order(self) -> bool:
        return self.order_type == "LIMIT"
    
    @property
    def is_stop_order(self) -> bool:
        return self.order_type in ("STOP", "STOP_LIMIT")


@dataclass(frozen=True)
class FillEvent(StrategyEvent):
    """
    Order fill event.
    
    Carries execution details from broker.
    """
    fill_id: str = ""
    order_id: str = ""
    fill_price: Decimal = Decimal("0")
    fill_quantity: Decimal = Decimal("0")
    commission: Decimal = Decimal("0")
    slippage: Decimal = Decimal("0")
    liquidity: str = "TAKER"  # MAKER, TAKER
    
    def __post_init__(self):
        super().__post_init__()
        if self.event_type != EventType.ORDER_FILLED:
            raise ValueError(f"Invalid event type for FillEvent: {self.event_type}")
    
    @property
    def notional_value(self) -> Decimal:
        """Fill quantity * price"""
        return self.fill_quantity * self.fill_price
    
    @property
    def total_cost(self) -> Decimal:
        """Notional + commission + slippage cost"""
        slippage_cost = self.slippage * self.fill_quantity
        return self.notional_value + self.commission + slippage_cost


@dataclass(frozen=True)
class RiskEvent(StrategyEvent):
    """
    Risk management event.
    
    Carries risk check results and warnings.
    """
    check_type: str = ""  # POSITION_SIZE, DAILY_LOSS, EXPOSURE, MARGIN
    is_breach: bool = False
    limit: Decimal = Decimal("0")
    current: Decimal = Decimal("0")
    message: str = ""
    action: str = "WARN"  # WARN, REJECT_ORDER, CLOSE_POSITION
    
    def __post_init__(self):
        super().__post_init__()
        if self.event_type not in (EventType.RISK_CHECK, EventType.RISK_BREACH, EventType.RISK_WARNING):
            raise ValueError(f"Invalid event type for RiskEvent: {self.event_type}")
    
    @property
    def utilization_pct(self) -> Decimal:
        """Current / Limit as percentage"""
        if self.limit <= Decimal("0"):
            return Decimal("0")
        return (self.current / self.limit) * Decimal("100")


@dataclass(frozen=True)
class PerformanceEvent(StrategyEvent):
    """
    Performance metrics update event.
    
    Carries calculated performance statistics.
    """
    total_return: Decimal = Decimal("0")
    total_return_pct: Decimal = Decimal("0")
    realized_pnl: Decimal = Decimal("0")
    unrealized_pnl: Decimal = Decimal("0")
    win_rate: Decimal = Decimal("0")
    profit_factor: Decimal = Decimal("0")
    sharpe_ratio: Decimal = Decimal("0")
    max_drawdown: Decimal = Decimal("0")
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    
    def __post_init__(self):
        super().__post_init__()
        if self.event_type != EventType.PERFORMANCE_UPDATE:
            raise ValueError(f"Invalid event type for PerformanceEvent: {self.event_type}")