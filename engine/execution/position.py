"""
Position Management

Tracks open positions for each symbol with full P&L calculation.
Supports long and short positions, partial closes, and position flips.
"""

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Optional, List
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class PositionSide(Enum):
    """Position direction"""
    LONG = "long"
    SHORT = "short"
    FLAT = "flat"


@dataclass
class Position:
    """
    Represents an open position in a single symbol.
    
    Tracks quantity, average entry price, unrealized P&L, and realized P&L.
    Supports long and short positions, as well as position flips.
    
    Attributes:
        symbol: Asset symbol
        side: Long or Short (or Flat if no position)
        quantity: Current position size (absolute value)
        avg_entry_price: Weighted average entry price
        current_price: Last known market price
        realized_pnl: Realized P&L from closed trades
        unrealized_pnl: Unrealized P&L based on current price
        total_trades: Number of trades that built this position
        created_at: Position open timestamp
        updated_at: Last update timestamp
        trade_history: List of fill IDs that affected this position
    """
    
    symbol: str = ""
    side: PositionSide = PositionSide.FLAT
    quantity: Decimal = Decimal("0")
    avg_entry_price: Decimal = Decimal("0")
    current_price: Decimal = Decimal("0")
    realized_pnl: Decimal = Decimal("0")
    unrealized_pnl: Decimal = Decimal("0")
    total_trades: int = 0
    total_closed: int = 0
    created_at: datetime = field(default_factory=datetime.now)
    closed_at: Optional[datetime] = None
    updated_at: datetime = field(default_factory=datetime.now)
    trade_history: List[str] = field(default_factory=list)
    
    @property
    def is_flat(self) -> bool:
        """Check if position is flat (no exposure)"""
        return self.quantity == Decimal("0") or self.side == PositionSide.FLAT
    
    @property
    def is_long(self) -> bool:
        """Check if position is long"""
        return self.side == PositionSide.LONG and self.quantity > Decimal("0")
    
    @property
    def is_short(self) -> bool:
        """Check if position is short"""
        return self.side == PositionSide.SHORT and self.quantity > Decimal("0")
    
    @property
    def notional_value(self) -> Decimal:
        """Current notional value of position"""
        return self.quantity * self.current_price
    
    @property
    def cost_basis(self) -> Decimal:
        """Original cost basis (entry value)"""
        return self.quantity * self.avg_entry_price
    
    @property
    def total_pnl(self) -> Decimal:
        """Total P&L (realized + unrealized)"""
        return self.realized_pnl + self.unrealized_pnl
    
    @property
    def pnl_percent(self) -> Decimal:
        """P&L as percentage of cost basis"""
        if self.cost_basis == Decimal("0"):
            return Decimal("0")
        return (self.unrealized_pnl / self.cost_basis) * Decimal("100")
    
    @property
    def price_difference(self) -> Decimal:
        """Current price - avg entry price"""
        return self.current_price - self.avg_entry_price
    
    def update_price(self, price: Decimal, timestamp: Optional[datetime] = None):
        """
        Update current market price and recalculate unrealized P&L.

        Args:
            price: Current market price
            timestamp: Simulated time of this update. Defaults to wall-clock
                ``datetime.now()`` if not provided, but callers driving a
                backtest should always pass the simulated candle time so
                ``updated_at`` reflects simulated time, not real time.

        Raises:
            ValueError: If price is not positive.
        """
        if price <= 0:
            raise ValueError(f"price must be positive, got {price}")
        
        self.current_price = price
        self._calculate_unrealized_pnl()
        self.updated_at = timestamp or datetime.now()
    
    def _calculate_unrealized_pnl(self):
        """Recalculate unrealized P&L based on current price"""
        if self.is_flat:
            self.unrealized_pnl = Decimal("0")
            return
        
        if self.is_long:
            # Long: profit when price goes up
            self.unrealized_pnl = (self.current_price - self.avg_entry_price) * self.quantity
        else:
            # Short: profit when price goes down
            self.unrealized_pnl = (self.avg_entry_price - self.current_price) * self.quantity
    
    def apply_fill(
        self,
        quantity: Decimal,
        price: Decimal,
        side: str,
        realized_pnl: Decimal = Decimal("0"),
        fill_id: Optional[str] = None,
        timestamp: Optional[datetime] = None,
    ):
        """
        Apply a fill to the position.

        This updates quantity, avg_entry_price, and realized_pnl as needed.

        Args:
            quantity: Fill quantity
            price: Fill price
            side: "buy" or "sell"
            realized_pnl: Realized P&L from this fill (if closing)
            fill_id: Fill identifier for history
            timestamp: Simulated time of the fill (see ``update_price``)

        Raises:
            ValueError: If quantity is not positive, price is not positive,
                       or side is not "buy" or "sell".
        """
        if quantity <= 0:
            raise ValueError(f"quantity must be positive, got {quantity}")
        if price <= 0:
            raise ValueError(f"price must be positive, got {price}")
        if side not in ("buy", "sell"):
            raise ValueError(
                f"side must be 'buy' or 'sell', got '{side}'"
            )
        
        logger.debug(
            f"Applying fill to {self.symbol}: {side.upper()} {quantity} @ {price}"
        )
        
        # Initialize if flat
        if self.is_flat:
            self._open_new_position(quantity, price, side, timestamp)
            self.total_trades = 1
            if fill_id:
                self.trade_history.append(fill_id)
            return
        
        # Same side as position -> increase size
        if self._is_same_side(side):
            self._increase_position(quantity, price, timestamp)
            self.total_trades += 1
            if fill_id:
                self.trade_history.append(fill_id)
            return
        
        # Opposite side -> reduce or flip
        self._reduce_or_flip_position(quantity, price, side, realized_pnl, timestamp)
        self.total_trades += 1
        if fill_id:
            self.trade_history.append(fill_id)
    
    def _is_same_side(self, fill_side: str) -> bool:
        """Check if fill side matches position side"""
        if self.is_long:
            return fill_side == "buy"
        elif self.is_short:
            return fill_side == "sell"
        return False
    
    def _open_new_position(self, quantity: Decimal, price: Decimal, side: str,
                            timestamp: Optional[datetime] = None):
        """Open a new position from flat"""
        now = timestamp or datetime.now()
        self.quantity = quantity
        self.avg_entry_price = price
        self.current_price = price
        self.side = PositionSide.LONG if side == "buy" else PositionSide.SHORT
        self.created_at = now
        self.updated_at = now
        self.unrealized_pnl = Decimal("0")
        
        logger.info(
            f"Opened {self.side.value} position: {self.symbol} "
            f"x{quantity} @ {price}"
        )
    
    def _increase_position(self, quantity: Decimal, price: Decimal,
                            timestamp: Optional[datetime] = None):
        """Increase existing position (same side)"""
        # Calculate new weighted average
        total_cost = (self.avg_entry_price * self.quantity) + (price * quantity)
        new_quantity = self.quantity + quantity
        self.avg_entry_price = total_cost / new_quantity
        self.quantity = new_quantity
        self.updated_at = timestamp or datetime.now()
        
        logger.debug(
            f"Increased {self.side.value} position: +{quantity} @ {price}, "
            f"new avg: {self.avg_entry_price}"
        )
    
    def _reduce_or_flip_position(
        self,
        quantity: Decimal,
        price: Decimal,
        side: str,
        realized_pnl: Decimal,
        timestamp: Optional[datetime] = None,
    ):
        """Reduce position or flip to opposite side"""
        if quantity == self.quantity:
            # Close position completely
            self._close_position(price, side, realized_pnl, timestamp)
        elif quantity < self.quantity:
            # Partial close
            self._partial_close(quantity, price, side, realized_pnl, timestamp)
        else:
            # Flip position (close + open opposite)
            self._flip_position(quantity, price, side, realized_pnl, timestamp)
    
    def _close_position(self, price: Decimal, side: str, realized_pnl: Decimal = Decimal("0"),
                         timestamp: Optional[datetime] = None):
        """Close position completely"""
        now = timestamp or datetime.now()
        old_side = self.side
        old_quantity = self.quantity
        
        self.quantity = Decimal("0")
        self.avg_entry_price = Decimal("0")
        self.current_price = price
        self.side = PositionSide.FLAT
        self.updated_at = now
        self.unrealized_pnl = Decimal("0")
        self.realized_pnl += realized_pnl
        self.total_closed += 1
        self.closed_at = now
        
        logger.info(
            f"Closed {old_side.value} position: {old_quantity} @ {price}, "
            f"realized P&L: {realized_pnl}"
        )
    
    def _partial_close(
        self,
        quantity: Decimal,
        price: Decimal,
        side: str,
        realized_pnl: Decimal,
        timestamp: Optional[datetime] = None,
    ):
        """Partially close position"""
        self.quantity -= quantity
        self.realized_pnl += realized_pnl
        self.updated_at = timestamp or datetime.now()
        
        logger.debug(
            f"Partial close: -{quantity}, remaining: {self.quantity}, "
            f"realized P&L: {realized_pnl}"
        )
    
    def _flip_position(
        self,
        quantity: Decimal,
        price: Decimal,
        side: str,
        realized_pnl: Decimal,
        timestamp: Optional[datetime] = None,
    ):
        """Flip position to opposite side"""
        flip_quantity = quantity - self.quantity
        old_side = self.side
        old_quantity = self.quantity
        
        # Record realized P&L from closing old position
        self.realized_pnl += realized_pnl
        
        # Open new position in opposite direction
        self.quantity = flip_quantity
        self.avg_entry_price = price
        self.side = PositionSide.LONG if side == "buy" else PositionSide.SHORT
        self.updated_at = timestamp or datetime.now()
        
        logger.info(
            f"Flipped position: closed {old_quantity} {old_side.value}, "
            f"opened {flip_quantity} {self.side.value} @ {price}"
        )
    
    def to_dict(self) -> dict:
        """Serialize to dictionary"""
        return {
            "symbol": self.symbol,
            "side": self.side.value,
            "quantity": float(self.quantity),
            "avg_entry_price": float(self.avg_entry_price),
            "current_price": float(self.current_price),
            "notional_value": float(self.notional_value),
            "cost_basis": float(self.cost_basis),
            "unrealized_pnl": float(self.unrealized_pnl),
            "realized_pnl": float(self.realized_pnl),
            "total_pnl": float(self.total_pnl),
            "pnl_percent": float(self.pnl_percent),
            "total_trades": self.total_trades,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat(),
            "trade_history": self.trade_history,
            "is_flat": self.is_flat,
            "is_long": self.is_long,
            "is_short": self.is_short,
        }
    
    def __str__(self) -> str:
        """Human-readable representation"""
        if self.is_flat:
            return f"Position({self.symbol}): FLAT"
        
        side_str = self.side.value.upper()
        pnl_sign = "+" if self.unrealized_pnl >= 0 else ""
        
        return (
            f"Position({self.symbol}): {side_str} {self.quantity} "
            f"@ {self.avg_entry_price}, current: {self.current_price}, "
            f"unrealized: {pnl_sign}{self.unrealized_pnl}, "
            f"realized: {pnl_sign}{self.realized_pnl}"
        )
    
    def __repr__(self) -> str:
        return (
            f"Position(symbol={self.symbol}, side={self.side.value}, "
            f"quantity={self.quantity}, avg_entry={self.avg_entry_price})"
        )


class PositionManager:
    """
    Manages positions across multiple symbols.
    
    Provides centralized position tracking, P&L calculation,
    and risk management utilities.
    """
    
    def __init__(self):
        """Initialize position manager"""
        self._positions: dict[str, Position] = {}
        self._total_realized_pnl: Decimal = Decimal("0")
    
    def get_position(self, symbol: str) -> Position:
        """
        Get position for a symbol (creates if doesn't exist).
        
        Args:
            symbol: Asset symbol
        
        Returns:
            Position object (never None)
        """
        if symbol not in self._positions:
            self._positions[symbol] = Position(symbol=symbol)
        return self._positions[symbol]
    
    def get_all_positions(self) -> dict[str, Position]:
        """Get all positions"""
        return self._positions.copy()
    
    def get_open_positions(self) -> dict[str, Position]:
        """Get only non-flat positions"""
        return {
            symbol: pos for symbol, pos in self._positions.items()
            if not pos.is_flat
        }
    
    def apply_fill(
        self,
        symbol: str,
        quantity: Decimal,
        price: Decimal,
        side: str,
        realized_pnl: Decimal = Decimal("0"),
        fill_id: Optional[str] = None,
        timestamp: Optional[datetime] = None,
    ):
        """
        Apply a fill to a position.
        
        Args:
            symbol: Asset symbol
            quantity: Fill quantity
            price: Fill price
            side: "buy" or "sell"
            realized_pnl: Realized P&L from this fill
            fill_id: Fill identifier
            timestamp: Simulated time of the fill
        """
        position = self.get_position(symbol)
        position.apply_fill(quantity, price, side, realized_pnl, fill_id, timestamp)
        
        # Update total realized P&L
        if realized_pnl != Decimal("0"):
            self._total_realized_pnl += realized_pnl
    
    def update_prices(self, prices: dict[str, Decimal], timestamp: Optional[datetime] = None):
        """
        Update prices for all positions.
        
        Args:
            prices: Dict of symbol -> price
            timestamp: Simulated time of this update
        """
        for symbol, price in prices.items():
            if symbol in self._positions:
                self._positions[symbol].update_price(price, timestamp)
    
    def update_price(self, symbol: str, price: Decimal, timestamp: Optional[datetime] = None):
        """Update price for a single symbol"""
        self.update_prices({symbol: price}, timestamp)
    
    @property
    def total_realized_pnl(self) -> Decimal:
        """Total realized P&L across all positions"""
        return self._total_realized_pnl
    
    @property
    def total_unrealized_pnl(self) -> Decimal:
        """Total unrealized P&L across all positions"""
        return sum(pos.unrealized_pnl for pos in self._positions.values())
    
    @property
    def total_pnl(self) -> Decimal:
        """Total P&L (realized + unrealized)"""
        return self._total_realized_pnl + self.total_unrealized_pnl
    
    def get_summary(self) -> dict:
        """Get portfolio summary"""
        open_positions = self.get_open_positions()
        
        return {
            "total_positions": len(self._positions),
            "open_positions": len(open_positions),
            "total_realized_pnl": float(self._total_realized_pnl),
            "total_unrealized_pnl": float(self.total_unrealized_pnl),
            "total_pnl": float(self.total_pnl),
            "positions": {
                symbol: pos.to_dict()
                for symbol, pos in open_positions.items()
            }
        }