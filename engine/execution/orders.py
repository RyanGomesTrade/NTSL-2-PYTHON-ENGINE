"""
Order Types and Lifecycle

Implements all order types supported by the execution engine:
- Market Orders
- Limit Orders
- Stop Orders
- Stop Limit Orders

Each order goes through a lifecycle:
PENDING -> PARTIALLY_FILLED -> FILLED
PENDING -> CANCELLED
PENDING -> REJECTED
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional, List
from decimal import Decimal
import itertools
import uuid

# Rodada 58 (follow-up): a strictly-increasing counter for Order.seq -
# see that field's docstring for why created_at can't be used for this.
_order_sequence_counter = itertools.count()


class OrderType(Enum):
    """Type of order"""
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class OrderSide(Enum):
    """Buy or Sell"""
    BUY = "buy"
    SELL = "sell"


class OrderStatus(Enum):
    """Order lifecycle status"""
    PENDING = "pending"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


class TimeInForce(Enum):
    """Order time in force policies"""
    DAY = "day"  # Cancel at end of day
    GTC = "gtc"  # Good till cancelled
    IOC = "ioc"  # Immediate or cancel
    FOK = "fok"  # Fill or kill
    GTX = "gtx"  # Post-only (maker)


@dataclass
class Order:
    """
    Represents a trading order with full lifecycle tracking.
    
    Attributes:
        id: Unique order identifier
        seq: Strictly-increasing construction order, process-lifetime
            unique - see OrderBook.get_all_orders() (Rodada 58). NOT the
            same thing as created_at: callers driving a backtest stamp
            created_at with the SIMULATED candle timestamp (so it stays
            reproducible and doesn't depend on wall-clock speed), which
            means every order a strategy places within the same bar -
            a grid's dozen BuyLimit legs alongside its SellToCoverStop,
            all placed in the same on_bar() call - shares one identical
            created_at. Sorting by created_at can't tell any of them
            apart; seq, assigned once per Order() construction
            regardless of what time it claims to be, always can.
        symbol: Asset symbol (e.g., "WDO", "WIN")
        side: Buy or Sell
        order_type: Market, Limit, Stop, Stop Limit
        quantity: Number of contracts/shares
        limit_price: Price for limit orders (None for market)
        stop_price: Price for stop orders (None for non-stop)
        time_in_force: Order duration policy
        created_at: Order creation timestamp
        updated_at: Last update timestamp
        status: Current order status
        filled_quantity: Quantity already executed
        avg_fill_price: Weighted average fill price
        commission: Total commission paid
        slippage: Total slippage cost
        tags: Custom metadata tags
        parent_order_id: For child orders (OCO, bracket)
        stop_loss: Associated stop loss order ID
        take_profit: Associated take profit order ID
    """
    
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    seq: int = field(default_factory=lambda: next(_order_sequence_counter))
    symbol: str = ""
    side: OrderSide = OrderSide.BUY
    order_type: OrderType = OrderType.MARKET
    quantity: Decimal = Decimal("0")
    limit_price: Optional[Decimal] = None
    stop_price: Optional[Decimal] = None
    time_in_force: TimeInForce = TimeInForce.DAY
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    status: OrderStatus = OrderStatus.PENDING
    filled_quantity: Decimal = Decimal("0")
    avg_fill_price: Decimal = Decimal("0")
    commission: Decimal = Decimal("0")
    slippage: Decimal = Decimal("0")
    tags: List[str] = field(default_factory=list)
    parent_order_id: Optional[str] = None
    stop_loss: Optional[str] = None
    take_profit: Optional[str] = None
    # Broker-internal bookkeeping - True once this order has been
    # through at least one Broker.process_market_event() evaluation.
    # See that method's DAY-order "new session" expiration check: a
    # DAY order (the default time_in_force, so this includes plain
    # market orders) must get exactly one guaranteed fill attempt on
    # the candle immediately after its own creation before that rule
    # is allowed to expire it - otherwise every order created from a
    # daily/weekly/monthly bar's own signal dies on sight, since the
    # very next candle is BY DEFINITION a new calendar date for those
    # timeframes (one bar = one session), even though it is only ONE
    # bar away from the order's own creation.
    evaluated_once: bool = False
    
    def __post_init__(self):
        """Validate order parameters"""
        if self.quantity <= 0:
            raise ValueError("Quantity must be positive")
        
        if self.limit_price is not None and self.limit_price <= 0:
            raise ValueError("Limit price must be positive")
        
        if self.stop_price is not None and self.stop_price <= 0:
            raise ValueError("Stop price must be positive")
        
        # Validate order type requirements
        if self.order_type == OrderType.LIMIT and self.limit_price is None:
            raise ValueError("Limit order requires limit_price")
        
        if self.order_type == OrderType.STOP and self.stop_price is None:
            raise ValueError("Stop order requires stop_price")
        
        if self.order_type == OrderType.STOP_LIMIT:
            if self.stop_price is None or self.limit_price is None:
                raise ValueError("Stop limit order requires both stop_price and limit_price")
    
    @property
    def remaining_quantity(self) -> Decimal:
        """Quantity yet to be filled"""
        return self.quantity - self.filled_quantity
    
    @property
    def is_complete(self) -> bool:
        """Check if order is fully filled or terminated"""
        return self.status in [
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
            OrderStatus.EXPIRED
        ]
    
    @property
    def is_active(self) -> bool:
        """Check if order is still active"""
        return self.status in [OrderStatus.PENDING, OrderStatus.PARTIALLY_FILLED]
    
    @property
    def fill_ratio(self) -> Decimal:
        """Percentage of order filled (0.0 to 1.0)"""
        if self.quantity == 0:
            return Decimal("0")
        return self.filled_quantity / self.quantity
    
    @property
    def notional_value(self) -> Decimal:
        """Estimated notional value of the order"""
        price = self.limit_price or self.stop_price or Decimal("0")
        return price * self.quantity
    
    @property
    def realized_value(self) -> Decimal:
        """Actual value based on fills"""
        return self.avg_fill_price * self.filled_quantity
    
    def update_status(self, new_status: OrderStatus, timestamp: Optional[datetime] = None):
        """
        Update order status and timestamp.

        Args:
            new_status: New order status
            timestamp: Simulated time of this update. Defaults to wall-clock
                ``datetime.now()`` if not provided, but callers driving a
                backtest should always pass the simulated candle/event time
                so ``updated_at`` reflects simulated time, not real time.
        """
        self.status = new_status
        self.updated_at = timestamp or datetime.now()
    
    def add_fill(self, fill_quantity: Decimal, fill_price: Decimal, 
                 commission: Decimal = Decimal("0"), 
                 slippage: Decimal = Decimal("0"),
                 timestamp: Optional[datetime] = None):
        """
        Record a partial fill and update order state.
        
        Args:
            fill_quantity: Quantity executed in this fill
            fill_price: Execution price
            commission: Commission for this fill
            slippage: Slippage for this fill
            timestamp: Simulated time of the fill (see ``update_status``)
        """
        if fill_quantity <= 0:
            raise ValueError("Fill quantity must be positive")
        
        if fill_price <= 0:
            raise ValueError("Fill price must be positive")
        
        total_new_quantity = self.filled_quantity + fill_quantity
        
        if total_new_quantity > self.quantity:
            raise ValueError(
                f"Fill would exceed order quantity: "
                f"{total_new_quantity} > {self.quantity}"
            )
        
        # Update average fill price (weighted average)
        if self.filled_quantity == 0:
            self.avg_fill_price = fill_price
        else:
            total_value = (self.avg_fill_price * self.filled_quantity) + (fill_price * fill_quantity)
            self.avg_fill_price = total_value / total_new_quantity
        
        # Update totals
        self.filled_quantity = total_new_quantity
        self.commission += commission
        self.slippage += slippage
        self.updated_at = timestamp or datetime.now()
        
        # Update status
        if total_new_quantity == self.quantity:
            self.status = OrderStatus.FILLED
        elif self.filled_quantity == 0:
            self.status = OrderStatus.PENDING
        else:
            self.status = OrderStatus.PARTIALLY_FILLED
    
    def cancel(self, timestamp: Optional[datetime] = None):
        """Cancel the order"""
        if self.is_complete:
            raise ValueError(f"Cannot cancel order in status {self.status}")
        self.update_status(OrderStatus.CANCELLED, timestamp=timestamp)
    
    def reject(self, reason: str = "", timestamp: Optional[datetime] = None):
        """Reject the order"""
        if self.is_complete:
            raise ValueError(f"Cannot reject order in status {self.status}")
        self.tags.append(f"REJECTED: {reason}")
        self.update_status(OrderStatus.REJECTED, timestamp=timestamp)
    
    def expire(self, timestamp: Optional[datetime] = None):
        """Expire the order (e.g. a DAY order surviving past end of day)"""
        if self.is_complete:
            raise ValueError(f"Cannot expire order in status {self.status}")
        self.update_status(OrderStatus.EXPIRED, timestamp=timestamp)
    
    def to_dict(self) -> dict:
        """Serialize to dictionary"""
        return {
            "id": self.id,
            "symbol": self.symbol,
            "side": self.side.value,
            "order_type": self.order_type.value,
            "quantity": float(self.quantity),
            "limit_price": float(self.limit_price) if self.limit_price else None,
            "stop_price": float(self.stop_price) if self.stop_price else None,
            "time_in_force": self.time_in_force.value,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "status": self.status.value,
            "filled_quantity": float(self.filled_quantity),
            "avg_fill_price": float(self.avg_fill_price),
            "commission": float(self.commission),
            "slippage": float(self.slippage),
            "remaining_quantity": float(self.remaining_quantity),
            "fill_ratio": float(self.fill_ratio),
            "tags": self.tags,
            "parent_order_id": self.parent_order_id,
            "stop_loss": self.stop_loss,
            "take_profit": self.take_profit,
        }
    
    def __str__(self) -> str:
        """Human-readable representation"""
        status_str = self.status.value.upper()
        side_str = self.side.value.upper()
        type_str = self.order_type.value.upper()
        
        base = f"{status_str} {side_str} {type_str} {self.symbol}"
        
        if self.order_type == OrderType.LIMIT:
            base += f" @ {self.limit_price}"
        elif self.order_type == OrderType.STOP:
            base += f" stop @ {self.stop_price}"
        elif self.order_type == OrderType.STOP_LIMIT:
            base += f" stop {self.stop_price} limit {self.limit_price}"
        
        base += f" x {self.quantity}"
        
        if self.filled_quantity > 0:
            base += f" (filled: {self.filled_quantity}/{self.quantity} @ {self.avg_fill_price})"
        
        return base


# Convenience constructors
def market_buy(symbol: str, quantity: Decimal | float, **kwargs) -> Order:
    """Create a market buy order"""
    return Order(
        symbol=symbol,
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=Decimal(str(quantity)),
        **kwargs
    )


def market_sell(symbol: str, quantity: Decimal | float, **kwargs) -> Order:
    """Create a market sell order"""
    return Order(
        symbol=symbol,
        side=OrderSide.SELL,
        order_type=OrderType.MARKET,
        quantity=Decimal(str(quantity)),
        **kwargs
    )


def limit_buy(symbol: str, quantity: Decimal | float, 
              limit_price: Decimal | float, **kwargs) -> Order:
    """Create a limit buy order"""
    return Order(
        symbol=symbol,
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        quantity=Decimal(str(quantity)),
        limit_price=Decimal(str(limit_price)),
        **kwargs
    )


def limit_sell(symbol: str, quantity: Decimal | float,
               limit_price: Decimal | float, **kwargs) -> Order:
    """Create a limit sell order"""
    return Order(
        symbol=symbol,
        side=OrderSide.SELL,
        order_type=OrderType.LIMIT,
        quantity=Decimal(str(quantity)),
        limit_price=Decimal(str(limit_price)),
        **kwargs
    )


def stop_buy(symbol: str, quantity: Decimal | float,
             stop_price: Decimal | float, **kwargs) -> Order:
    """Create a stop buy order (buy stop)"""
    return Order(
        symbol=symbol,
        side=OrderSide.BUY,
        order_type=OrderType.STOP,
        quantity=Decimal(str(quantity)),
        stop_price=Decimal(str(stop_price)),
        **kwargs
    )


def stop_sell(symbol: str, quantity: Decimal | float,
              stop_price: Decimal | float, **kwargs) -> Order:
    """Create a stop sell order (sell stop)"""
    return Order(
        symbol=symbol,
        side=OrderSide.SELL,
        order_type=OrderType.STOP,
        quantity=Decimal(str(quantity)),
        stop_price=Decimal(str(stop_price)),
        **kwargs
    )


def stop_limit_buy(symbol: str, quantity: Decimal | float,
                   stop_price: Decimal | float,
                   limit_price: Decimal | float, **kwargs) -> Order:
    """Create a stop limit buy order"""
    return Order(
        symbol=symbol,
        side=OrderSide.BUY,
        order_type=OrderType.STOP_LIMIT,
        quantity=Decimal(str(quantity)),
        stop_price=Decimal(str(stop_price)),
        limit_price=Decimal(str(limit_price)),
        **kwargs
    )


def stop_limit_sell(symbol: str, quantity: Decimal | float,
                    stop_price: Decimal | float,
                    limit_price: Decimal | float, **kwargs) -> Order:
    """Create a stop limit sell order"""
    return Order(
        symbol=symbol,
        side=OrderSide.SELL,
        order_type=OrderType.STOP_LIMIT,
        quantity=Decimal(str(quantity)),
        stop_price=Decimal(str(stop_price)),
        limit_price=Decimal(str(limit_price)),
        **kwargs
    )