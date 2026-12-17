"""
Advanced Order Types

Extends basic order types with:
- Stop Loss
- Take Profit
- Trailing Stop
- OCO (One-Cancels-Other)
- Bracket Orders

These are composite orders that manage risk and exit strategies.
"""

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Optional, List, Dict, Any
from enum import Enum
from datetime import datetime

from .orders import Order, OrderType, OrderSide, OrderStatus


class OrderState(Enum):
    """
    Detailed order lifecycle states.
    
    More granular than OrderStatus, tracks internal broker workflow.
    """
    PENDING = "pending"          # Order submitted, not yet processed
    ACCEPTED = "accepted"        # Broker accepted order
    REJECTED = "rejected"        # Broker rejected order
    FILLED = "filled"            # Completely filled
    PARTIALLY_FILLED = "partially_filled"  # Partially executed
    CANCELLED = "cancelled"      # Cancelled by user or broker
    EXPIRED = "expired"          # Expired due to time-in-force
    AT_MARKET = "at_market"      # Pending market order waiting for next bar
    TRIGGERED = "triggered"      # Stop order triggered, now active


@dataclass
class StopLossOrder:
    """
    Stop Loss Order - Protective exit to limit losses.
    
    Automatically closes a position when price moves against you.
    
    Usage:
        # Long position: sell stop below entry
        sl = StopLossOrder(
            symbol="WDO",
            quantity=Decimal("10"),
            stop_price=Decimal("118400"),
            entry_price=Decimal("118500")
        )
    """
    
    symbol: str
    quantity: Decimal
    stop_price: Decimal
    entry_price: Decimal
    side: OrderSide = OrderSide.SELL  # Auto-determined from position
    order_type: OrderType = OrderType.STOP
    is_active: bool = True
    triggered: bool = False
    order_id: Optional[str] = None
    
    def __post_init__(self):
        """Validate stop loss"""
        if self.quantity <= Decimal("0"):
            raise ValueError("Quantity must be positive")
        
        # For long positions, stop must be below entry
        # For short positions, stop must be above entry
        if self.side == OrderSide.SELL:
            # Long position exit
            if self.stop_price >= self.entry_price:
                # This is actually a profit-taking stop, allow it
                pass
        else:
            # Short position exit (buy stop)
            if self.stop_price <= self.entry_price:
                # This is actually a profit-taking stop, allow it
                pass
    
    def to_order(self) -> Order:
        """Convert to executable Order"""
        return Order(
            symbol=self.symbol,
            side=self.side,
            order_type=self.order_type,
            quantity=self.quantity,
            stop_price=self.stop_price,
        )
    
    def update_stop_price(self, new_price: Decimal):
        """Manually adjust stop price (for manual trailing)"""
        self.stop_price = new_price
    
    def get_loss_amount(self) -> Decimal:
        """Expected loss if stop triggers"""
        if self.side == OrderSide.SELL:
            # Long position: loss = entry - stop
            return (self.entry_price - self.stop_price) * self.quantity
        else:
            # Short position: loss = stop - entry
            return (self.stop_price - self.entry_price) * self.quantity
    
    def get_loss_percent(self) -> Decimal:
        """Loss as percentage of entry"""
        loss = self.get_loss_amount()
        entry_value = self.entry_price * self.quantity
        if entry_value == Decimal("0"):
            return Decimal("0")
        return (loss / entry_value) * Decimal("100")


@dataclass
class TakeProfitOrder:
    """
    Take Profit Order - Profit-taking exit order.
    
    Closes position when price reaches profit target.
    
    Usage:
        tp = TakeProfitOrder(
            symbol="WDO",
            quantity=Decimal("10"),
            target_price=Decimal("118600"),
            entry_price=Decimal("118500")
        )
    """
    
    symbol: str
    quantity: Decimal
    target_price: Decimal
    entry_price: Decimal
    side: OrderSide = OrderSide.SELL
    order_type: OrderType = OrderType.LIMIT
    is_active: bool = True
    filled: bool = False
    order_id: Optional[str] = None
    
    def __post_init__(self):
        if self.quantity <= Decimal("0"):
            raise ValueError("Quantity must be positive")
    
    def to_order(self) -> Order:
        """Convert to executable Order"""
        return Order(
            symbol=self.symbol,
            side=self.side,
            order_type=self.order_type,
            quantity=self.quantity,
            limit_price=self.target_price,
        )
    
    def get_profit_amount(self) -> Decimal:
        """Expected profit if filled"""
        if self.side == OrderSide.SELL:
            # Long position: profit = target - entry
            return (self.target_price - self.entry_price) * self.quantity
        else:
            # Short position: profit = entry - target
            return (self.entry_price - self.target_price) * self.quantity
    
    def get_profit_percent(self) -> Decimal:
        """Profit as percentage of entry"""
        profit = self.get_profit_amount()
        entry_value = self.entry_price * self.quantity
        if entry_value == Decimal("0"):
            return Decimal("0")
        return (profit / entry_value) * Decimal("100")
    
    def get_reward_risk_ratio(self, stop_loss: StopLossOrder) -> Decimal:
        """Calculate R:R ratio vs a stop loss"""
        profit = self.get_profit_amount()
        loss = stop_loss.get_loss_amount()
        
        if loss == Decimal("0"):
            return Decimal("0")
        
        return abs(profit / loss)


@dataclass
class TrailingStopOrder:
    """
    Trailing Stop Order - Dynamic stop that follows price.
    
    Automatically adjusts stop price as price moves in your favor.
    Maintains a fixed distance (ticks or percentage) from the best price.
    
    Usage:
        # Long position: trail 20 ticks below highest price
        ts = TrailingStopOrder(
            symbol="WDO",
            quantity=Decimal("10"),
            trail_ticks=Decimal("20"),
            tick_size=Decimal("5"),
            initial_price=Decimal("118500")
        )
    """
    
    symbol: str
    quantity: Decimal
    trail_ticks: Optional[Decimal] = None
    trail_percent: Optional[Decimal] = None
    tick_size: Decimal = Decimal("5")
    initial_price: Decimal = Decimal("0")
    side: OrderSide = OrderSide.SELL
    is_active: bool = True
    best_price_seen: Decimal = Decimal("0")
    current_stop_price: Decimal = Decimal("0")
    
    def __post_init__(self):
        if self.quantity <= Decimal("0"):
            raise ValueError("Quantity must be positive")
        
        if self.trail_ticks and self.trail_percent:
            raise ValueError("Specify either trail_ticks or trail_percent, not both")
        
        if not self.trail_ticks and not self.trail_percent:
            raise ValueError("Must specify trail_ticks or trail_percent")
        
        self.best_price_seen = self.initial_price
        self.current_stop_price = self._calculate_stop(self.initial_price)
    
    def _calculate_stop(self, price: Decimal) -> Decimal:
        """Calculate stop price based on trail method"""
        if self.trail_ticks:
            distance = self.trail_ticks * self.tick_size
        else:
            distance = price * self.trail_percent
        
        if self.side == OrderSide.SELL:
            # Long position: stop below price
            return price - distance
        else:
            # Short position: stop above price
            return price + distance
    
    def update(self, current_price: Decimal) -> bool:
        """
        Update trailing stop with new price.
        
        Returns True if stop price was adjusted.
        """
        updated = False
        
        # Update best price seen
        if self.side == OrderSide.SELL:
            # Long: track highest price
            if current_price > self.best_price_seen:
                self.best_price_seen = current_price
                new_stop = self._calculate_stop(current_price)
                if new_stop > self.current_stop_price:
                    self.current_stop_price = new_stop
                    updated = True
        else:
            # Short: track lowest price
            if current_price < self.best_price_seen or self.best_price_seen == Decimal("0"):
                self.best_price_seen = current_price
                new_stop = self._calculate_stop(current_price)
                if new_stop < self.current_stop_price:
                    self.current_stop_price = new_stop
                    updated = True
        
        return updated
    
    def is_triggered(self, current_price: Decimal) -> bool:
        """Check if stop should trigger"""
        if self.side == OrderSide.SELL:
            # Long: trigger when price falls to stop
            return current_price <= self.current_stop_price
        else:
            # Short: trigger when price rises to stop
            return current_price >= self.current_stop_price
    
    def to_order(self) -> Order:
        """Convert to executable stop order"""
        return Order(
            symbol=self.symbol,
            side=self.side,
            order_type=OrderType.STOP,
            quantity=self.quantity,
            stop_price=self.current_stop_price,
        )


@dataclass
class OCOOrder:
    """
    One-Cancels-Other (OCO) Order Pair.
    
    Two orders where if one fills, the other is automatically cancelled.
    Commonly used for bracket orders (entry + stop + target).
    
    Usage:
        # Entry + Stop Loss + Take Profit
        oco = OCOOrder(
            primary=limit_buy("WDO", 10, Decimal("118400")),
            secondary=stop_sell("WDO", 10, Decimal("118300"))
        )
    """
    
    primary: Order
    secondary: Order
    is_active: bool = True
    filled_order_id: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    
    def __post_init__(self):
        if self.primary.symbol != self.secondary.symbol:
            raise ValueError("Both orders must be for the same symbol")
    
    def on_fill(self, filled_order_id: str):
        """
        Called when one of the orders fills.
        Cancels the other order.
        """
        self.filled_order_id = filled_order_id
        self.is_active = False
        
        # Determine which order to cancel
        if filled_order_id == self.primary.id:
            self.secondary.cancel()
        elif filled_order_id == self.secondary.id:
            self.primary.cancel()
    
    def get_orders(self) -> List[Order]:
        """Get both orders"""
        return [self.primary, self.secondary]
    
    def get_status(self) -> str:
        """Get OCO status"""
        if not self.is_active:
            return f"OCO_COMPLETE (filled: {self.filled_order_id})"
        
        if self.primary.status == OrderStatus.FILLED or self.secondary.status == OrderStatus.FILLED:
            return "OCO_EXECUTING"
        
        return "OCO_ACTIVE"


@dataclass
class BracketOrder:
    """
    Bracket Order - Complete entry with stop loss and take profit.
    
    A three-part order:
    1. Entry order (market or limit)
    2. Stop loss (automatically placed after entry)
    3. Take profit (automatically placed after entry)
    
    OCO relationship between stop and target.
    
    Usage:
        bracket = BracketOrder(
            entry=market_buy("WDO", 10),
            stop_loss=StopLossOrder(
                symbol="WDO",
                quantity=Decimal("10"),
                stop_price=Decimal("118400"),
                entry_price=Decimal("118500")
            ),
            take_profit=TakeProfitOrder(
                symbol="WDO",
                quantity=Decimal("10"),
                target_price=Decimal("118600"),
                entry_price=Decimal("118500")
            )
        )
    """
    
    entry: Order
    stop_loss: StopLossOrder
    take_profit: TakeProfitOrder
    is_active: bool = True
    entry_filled: bool = False
    entry_fill_price: Decimal = Decimal("0")
    created_at: datetime = field(default_factory=datetime.now)
    
    def on_entry_filled(self, fill_price: Decimal):
        """Called when entry order fills"""
        self.entry_filled = True
        self.entry_fill_price = fill_price
        
        # Update stop loss and take profit with actual entry price
        self.stop_loss.entry_price = fill_price
        self.take_profit.entry_price = fill_price
    
    def get_orders(self) -> List[Order]:
        """Get all executable orders (after entry fills)"""
        if not self.entry_filled:
            return [self.entry]
        
        # Return stop loss and take profit as OCO
        return [
            self.stop_loss.to_order(),
            self.take_profit.to_order()
        ]
    
    def get_status(self) -> str:
        """Get bracket status"""
        if not self.is_active:
            return "BRACKET_COMPLETE"
        
        if not self.entry_filled:
            return "BRACKET_PENDING_ENTRY"
        
        if self.stop_loss.is_active and self.take_profit.is_active:
            return "BRACKET_ACTIVE (SL/TP waiting)"
        
        return "BRACKET_CLOSING"
    
    def get_risk_reward_ratio(self) -> Decimal:
        """Calculate R:R ratio"""
        if not self.entry_filled:
            return Decimal("0")
        
        return self.take_profit.get_reward_risk_ratio(self.stop_loss)


@dataclass
class OrderBundle:
    """
    Group of related orders submitted together.
    
    All orders share the same fate: if one is rejected, all are cancelled.
    Useful for multi-leg strategies.
    """
    
    orders: List[Order]
    bundle_id: str = field(default_factory=lambda: f"bundle_{datetime.now().timestamp()}")
    is_active: bool = True
    rejected_order_id: Optional[str] = None
    
    def get_all_orders(self) -> List[Order]:
        """Get all orders in bundle"""
        return self.orders
    
    def on_rejection(self, rejected_order_id: str):
        """Cancel all orders if one is rejected"""
        self.rejected_order_id = rejected_order_id
        self.is_active = False
        
        for order in self.orders:
            if order.id != rejected_order_id and order.is_active:
                order.cancel()
    
    def all_filled(self) -> bool:
        """Check if all orders are filled"""
        return all(o.status == OrderStatus.FILLED for o in self.orders)
    
    def any_rejected(self) -> bool:
        """Check if any order was rejected"""
        return any(o.status == OrderStatus.REJECTED for o in self.orders)
    
    def get_status(self) -> str:
        """Get bundle status"""
        if self.rejected_order_id:
            return f"BUNDLE_REJECTED (order: {self.rejected_order_id})"
        
        if self.all_filled():
            return "BUNDLE_COMPLETE"
        
        if self.any_rejected():
            return "BUNDLE_PARTIAL_REJECTION"
        
        return "BUNDLE_ACTIVE"