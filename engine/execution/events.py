"""
Market Events

Event types for the execution engine event-driven architecture.
Events are emitted by the execution engine and can be consumed by strategies.
"""

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Optional, List, Dict, Any
from enum import Enum


class EventType(Enum):
    """Types of events in the execution system"""
    MARKET = "market"
    ORDER = "order"
    FILL = "fill"
    POSITION = "position"
    PORTFOLIO = "portfolio"
    ERROR = "error"


@dataclass
class MarketEvent:
    """
    Market data update event.
    
    Emitted when new candle/bar data is available.
    The execution engine processes orders against this data.
    
    Attributes:
        timestamp: Event timestamp
        symbol: Asset symbol
        event_type: Always EventType.MARKET
        open: Candle open price
        high: Candle high price
        low: Candle low price
        close: Candle close price
        volume: Candle volume
        candle_start: Start of candle period
        candle_end: End of candle period
        data: Additional candle data (e.g., trades count)
    """
    
    timestamp: datetime = field(default_factory=datetime.now)
    symbol: str = ""
    event_type: EventType = EventType.MARKET
    open: Decimal = Decimal("0")
    high: Decimal = Decimal("0")
    low: Decimal = Decimal("0")
    close: Decimal = Decimal("0")
    volume: Decimal = Decimal("0")
    candle_start: Optional[datetime] = None
    candle_end: Optional[datetime] = None
    data: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def price_range(self) -> Decimal:
        """High - Low"""
        return self.high - self.low
    
    @property
    def price_change(self) -> Decimal:
        """Close - Open"""
        return self.close - self.open
    
    def to_dict(self) -> dict:
        """Serialize to dictionary"""
        return {
            "timestamp": self.timestamp.isoformat(),
            "symbol": self.symbol,
            "event_type": self.event_type.value,
            "open": float(self.open),
            "high": float(self.high),
            "low": float(self.low),
            "close": float(self.close),
            "volume": float(self.volume),
            "candle_start": self.candle_start.isoformat() if self.candle_start else None,
            "candle_end": self.candle_end.isoformat() if self.candle_end else None,
            "price_range": float(self.price_range),
            "price_change": float(self.price_change),
            **self.data,
        }


@dataclass
class OrderEvent:
    """
    Order lifecycle event.
    
    Emitted when an order is created, updated, or terminated.
    
    Attributes:
        timestamp: Event timestamp
        event_type: Always EventType.ORDER
        order_id: Order identifier
        symbol: Asset symbol
        action: Order action (submitted, modified, cancelled, filled, rejected)
        reason: Reason for the action
        order_data: Serialized order data
    """
    
    timestamp: datetime = field(default_factory=datetime.now)
    event_type: EventType = EventType.ORDER
    order_id: str = ""
    symbol: str = ""
    action: str = "submitted"  # submitted, modified, cancelled, filled, rejected
    reason: str = ""
    order_data: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        """Serialize to dictionary"""
        return {
            "timestamp": self.timestamp.isoformat(),
            "event_type": self.event_type.value,
            "order_id": self.order_id,
            "symbol": self.symbol,
            "action": self.action,
            "reason": self.reason,
            "order_data": self.order_data,
        }


@dataclass
class FillEvent:
    """
    Fill execution event.
    
    Emitted when an order is partially or fully filled.
    
    Attributes:
        timestamp: Event timestamp
        event_type: Always EventType.FILL
        fill_id: Fill identifier
        order_id: Parent order ID
        symbol: Asset symbol
        side: Buy or Sell
        quantity: Filled quantity
        price: Fill price
        commission: Commission paid
        slippage: Slippage cost
        fill_data: Serialized fill data
    """
    
    timestamp: datetime = field(default_factory=datetime.now)
    event_type: EventType = EventType.FILL
    fill_id: str = ""
    order_id: str = ""
    symbol: str = ""
    side: str = ""
    quantity: Decimal = Decimal("0")
    price: Decimal = Decimal("0")
    commission: Decimal = Decimal("0")
    slippage: Decimal = Decimal("0")
    fill_data: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def notional_value(self) -> Decimal:
        """Quantity * Price"""
        return self.quantity * self.price
    
    def to_dict(self) -> dict:
        """Serialize to dictionary"""
        return {
            "timestamp": self.timestamp.isoformat(),
            "event_type": self.event_type.value,
            "fill_id": self.fill_id,
            "order_id": self.order_id,
            "symbol": self.symbol,
            "side": self.side,
            "quantity": float(self.quantity),
            "price": float(self.price),
            "commission": float(self.commission),
            "slippage": float(self.slippage),
            "notional_value": float(self.notional_value),
            "fill_data": self.fill_data,
        }


@dataclass
class PositionEvent:
    """
    Position change event.
    
    Emitted when a position is opened, modified, or closed.
    
    Attributes:
        timestamp: Event timestamp
        event_type: Always EventType.POSITION
        symbol: Asset symbol
        action: Position action (opened, increased, decreased, closed, flipped)
        quantity: Current position quantity
        avg_price: Average entry price
        unrealized_pnl: Unrealized P&L
        realized_pnl: Realized P&L from this event
        market_price: Current market price
    """
    
    timestamp: datetime = field(default_factory=datetime.now)
    event_type: EventType = EventType.POSITION
    symbol: str = ""
    action: str = "opened"
    quantity: Decimal = Decimal("0")
    avg_price: Decimal = Decimal("0")
    unrealized_pnl: Decimal = Decimal("0")
    realized_pnl: Decimal = Decimal("0")
    market_price: Decimal = Decimal("0")
    
    def to_dict(self) -> dict:
        """Serialize to dictionary"""
        return {
            "timestamp": self.timestamp.isoformat(),
            "event_type": self.event_type.value,
            "symbol": self.symbol,
            "action": self.action,
            "quantity": float(self.quantity),
            "avg_price": float(self.avg_price),
            "unrealized_pnl": float(self.unrealized_pnl),
            "realized_pnl": float(self.realized_pnl),
            "market_price": float(self.market_price),
        }


@dataclass
class PortfolioEvent:
    """
    Portfolio update event.
    
    Emitted when portfolio state changes (cash, equity, margin).
    
    Attributes:
        timestamp: Event timestamp
        event_type: Always EventType.PORTFOLIO
        cash: Current cash balance
        equity: Total portfolio equity
        margin_used: Margin currently in use
        margin_available: Available margin
        open_positions: Number of open positions
        open_orders: Number of open orders
    """
    
    timestamp: datetime = field(default_factory=datetime.now)
    event_type: EventType = EventType.PORTFOLIO
    cash: Decimal = Decimal("0")
    equity: Decimal = Decimal("0")
    margin_used: Decimal = Decimal("0")
    margin_available: Decimal = Decimal("0")
    open_positions: int = 0
    open_orders: int = 0
    
    @property
    def margin_utilization(self) -> Decimal:
        """Percentage of margin used (0.0 to 1.0)"""
        total_margin = self.margin_used + self.margin_available
        if total_margin == 0:
            return Decimal("0")
        return self.margin_used / total_margin
    
    def to_dict(self) -> dict:
        """Serialize to dictionary"""
        return {
            "timestamp": self.timestamp.isoformat(),
            "event_type": self.event_type.value,
            "cash": float(self.cash),
            "equity": float(self.equity),
            "margin_used": float(self.margin_used),
            "margin_available": float(self.margin_available),
            "open_positions": self.open_positions,
            "open_orders": self.open_orders,
            "margin_utilization": float(self.margin_utilization),
        }


@dataclass
class ErrorEvent:
    """
    Error event.
    
    Emitted when an error occurs in the execution system.
    
    Attributes:
        timestamp: Event timestamp
        event_type: Always EventType.ERROR
        error_type: Type of error (validation, execution, system)
        message: Error message
        details: Additional error details
        order_id: Related order ID (if applicable)
        symbol: Related symbol (if applicable)
    """
    
    timestamp: datetime = field(default_factory=datetime.now)
    event_type: EventType = EventType.ERROR
    error_type: str = "system"
    message: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    order_id: Optional[str] = None
    symbol: Optional[str] = None
    
    def to_dict(self) -> dict:
        """Serialize to dictionary"""
        return {
            "timestamp": self.timestamp.isoformat(),
            "event_type": self.event_type.value,
            "error_type": self.error_type,
            "message": self.message,
            "details": self.details,
            "order_id": self.order_id,
            "symbol": self.symbol,
        }