"""
Fill Records

Represents individual trade executions (fills) that result from order matching.
Each fill contains complete execution details for audit and analysis.
"""

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Optional
import uuid


@dataclass
class Fill:
    """
    Represents a single trade execution (fill).
    
    An order may result in multiple fills (partial executions).
    Each fill is immutable once created.
    
    Attributes:
        id: Unique fill identifier
        order_id: Parent order ID
        symbol: Asset symbol
        side: Buy or Sell
        quantity: Quantity executed in this fill
        price: Execution price
        timestamp: Fill timestamp
        commission: Commission paid for this fill
        slippage: Slippage cost (difference from expected price)
        liquidity: Maker or Taker liquidity type
        venue: Execution venue (for multi-venue systems)
        trade_id: Exchange trade ID (if applicable)
        notes: Additional execution notes
    """
    
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    order_id: str = ""
    symbol: str = ""
    side: str = ""  # "buy" or "sell"
    quantity: Decimal = Decimal("0")
    price: Decimal = Decimal("0")
    timestamp: datetime = field(default_factory=datetime.now)
    commission: Decimal = Decimal("0")
    slippage: Decimal = Decimal("0")
    liquidity: str = "taker"  # "maker" or "taker"
    venue: Optional[str] = None
    trade_id: Optional[str] = None
    notes: str = ""
    
    def __post_init__(self):
        """Validate fill data"""
        if self.quantity <= 0:
            raise ValueError("Fill quantity must be positive")
        if self.price <= 0:
            raise ValueError("Fill price must be positive")
        if self.commission < 0:
            raise ValueError("Commission cannot be negative")
        if self.slippage < 0:
            raise ValueError("Slippage cannot be negative")
        if self.liquidity not in ["maker", "taker"]:
            raise ValueError("Liquidity must be 'maker' or 'taker'")
    
    @property
    def notional_value(self) -> Decimal:
        """Notional value of the fill"""
        return self.quantity * self.price
    
    @property
    def total_cost(self) -> Decimal:
        """Total cost including commission"""
        if self.side == "buy":
            return self.notional_value + self.commission
        else:
            return self.notional_value - self.commission
    
    @property
    def effective_price(self) -> Decimal:
        """
        Effective price including commission.
        For buys: (notional + commission) / quantity
        For sells: (notional - commission) / quantity
        """
        if self.side == "buy":
            return (self.notional_value + self.commission) / self.quantity
        else:
            return (self.notional_value - self.commission) / self.quantity
    
    def to_dict(self) -> dict:
        """Serialize to dictionary"""
        return {
            "id": self.id,
            "order_id": self.order_id,
            "symbol": self.symbol,
            "side": self.side,
            "quantity": float(self.quantity),
            "price": float(self.price),
            "timestamp": self.timestamp.isoformat(),
            "commission": float(self.commission),
            "slippage": float(self.slippage),
            "liquidity": self.liquidity,
            "venue": self.venue,
            "trade_id": self.trade_id,
            "notes": self.notes,
            "notional_value": float(self.notional_value),
            "total_cost": float(self.total_cost),
            "effective_price": float(self.effective_price),
        }
    
    def __str__(self) -> str:
        """Human-readable representation"""
        side_str = self.side.upper()
        return (
            f"FILL {side_str} {self.symbol} "
            f"x{self.quantity} @ {self.price} "
            f"(comm: {self.commission}, slip: {self.slippage})"
        )
    
    def __repr__(self) -> str:
        return f"Fill(id={self.id}, order_id={self.order_id}, {self.side} {self.quantity}@{self.price})"