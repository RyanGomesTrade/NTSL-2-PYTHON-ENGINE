"""
Models - Data Models for Execution Engine

Additional data models used across the execution system.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Dict, List, Optional, Any
from enum import Enum


class CandleTimeframe(Enum):
    """Standard timeframes"""
    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    M30 = "30m"
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"
    W1 = "1w"
    MN = "1M"
    # Box Renko (engine/renko): barra sem duracao fixa. O tamanho do box fica
    # em Candle.data["renko_n"]; ver engine/renko/construtor.py.
    RENKO = "renko"


@dataclass
class Candle:
    """
    OHLCV candle data.

    Immutable candle representation for backtesting.
    """

    symbol: str
    timeframe: CandleTimeframe
    timestamp: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal = Decimal("0")
    trades: int = 0
    data: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Validate candle data"""
        if self.high < self.low:
            raise ValueError("High must be >= Low")
        if self.high < self.open or self.high < self.close:
            raise ValueError("High must be >= Open and Close")
        if self.low > self.open or self.low > self.close:
            raise ValueError("Low must be <= Open and Close")

    @property
    def range(self) -> Decimal:
        """High - Low"""
        return self.high - self.low

    @property
    def body(self) -> Decimal:
        """Close - Open"""
        return self.close - self.open

    @property
    def is_bullish(self) -> bool:
        """Close > Open"""
        return self.close > self.open

    @property
    def is_bearish(self) -> bool:
        """Close < Open"""
        return self.close < self.open

    @property
    def is_doji(self) -> bool:
        """Very small body (less than 10% of range)"""
        if self.range == Decimal("0"):
            return True
        return abs(self.body) / self.range < Decimal("0.1")

    def to_dict(self) -> dict:
        """Serialize to dictionary"""
        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe.value,
            "timestamp": self.timestamp.isoformat(),
            "open": float(self.open),
            "high": float(self.high),
            "low": float(self.low),
            "close": float(self.close),
            "volume": float(self.volume),
            "trades": self.trades,
            "range": float(self.range),
            "body": float(self.body),
            "is_bullish": self.is_bullish,
            "is_bearish": self.is_bearish,
            "is_doji": self.is_doji,
            **self.data,
        }

    def __str__(self) -> str:
        direction = "🟢" if self.is_bullish else "🔴" if self.is_bearish else "⚪"
        return (
            f"{direction} {self.symbol} {self.timeframe.value} "
            f"@ {self.timestamp.strftime('%Y-%m-%d %H:%M')}: "
            f"{self.open} -> {self.close} (H: {self.high}, L: {self.low})"
        )


@dataclass
class Position:
    """Current position in a symbol.

    Represents a position: quantity, side (LONG/SHORT),
    entry price, and current market price.
    """
    symbol: str
    quantity: Decimal = Decimal("0")
    side: Optional[str] = None  # "buy", "sell", or None
    entry_price: Optional[Decimal] = None
    current_price: Optional[Decimal] = None

    # Derived properties
    @property
    def gross_value(self) -> Decimal:
        """Current gross market value."""
        if self.current_price is None or self.quantity == 0:
            return Decimal("0")
        return self.quantity * self.current_price

    @property
    def net_profit(self) -> Decimal:
        """Unrealized net profit/loss."""
        if self.entry_price is None or self.current_price is None or self.quantity == 0:
            return Decimal("0")
        if self.side == "buy":
            return (self.current_price - self.entry_price) * self.quantity
        elif self.side == "sell":
            return (self.entry_price - self.current_price) * self.quantity
        return Decimal("0")


@dataclass
class TradeStats:
    """Statistics for a single symbol"""

    symbol: str
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    break_even_trades: int = 0
    total_pnl: Decimal = Decimal("0")
    gross_profit: Decimal = Decimal("0")
    gross_loss: Decimal = Decimal("0")
    total_commission: Decimal = Decimal("0")
    total_slippage: Decimal = Decimal("0")
    largest_win: Decimal = Decimal("0")
    largest_loss: Decimal = Decimal("0")
    avg_win: Decimal = Decimal("0")
    avg_loss: Decimal = Decimal("0")
    consecutive_wins: int = 0
    consecutive_losses: int = 0
    max_consecutive_wins: int = 0
    max_consecutive_losses: int = 0

    @property
    def win_rate(self) -> Decimal:
        """Win rate (wins / total)"""
        if self.total_trades == 0:
            return Decimal("0")
        return Decimal(self.winning_trades) / Decimal(self.total_trades)

    @property
    def profit_factor(self) -> Decimal:
        """Gross profit / Gross loss"""
        if self.gross_loss == Decimal("0"):
            return Decimal("0") if self.gross_profit == Decimal("0") else Decimal("999")
        return abs(self.gross_profit / self.gross_loss)

    @property
    def expectancy(self) -> Decimal:
        """Average profit per trade"""
        if self.total_trades == 0:
            return Decimal("0")
        return self.total_pnl / Decimal(self.total_trades)

    def to_dict(self) -> dict:
        """Serialize to dictionary"""
        return {
            "symbol": self.symbol,
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "win_rate": float(self.win_rate),
            "total_pnl": float(self.total_pnl),
            "gross_profit": float(self.gross_profit),
            "gross_loss": float(self.gross_loss),
            "profit_factor": float(self.profit_factor) if self.profit_factor != Decimal("999") else 999,
            "expectancy": float(self.expectancy),
            "avg_win": float(self.avg_win),
            "avg_loss": float(self.avg_loss),
            "largest_win": float(self.largest_win),
            "largest_loss": float(self.largest_loss),
            "total_commission": float(self.total_commission),
            "total_slippage": float(self.total_slippage),
            "max_consecutive_wins": self.max_consecutive_wins,
            "max_consecutive_losses": self.max_consecutive_losses,
        }


@dataclass
class ExecutionReport:
    """
    Complete execution report for a backtest run.

    Aggregates all fills, orders, positions, and performance metrics.
    """

    # Metadata
    report_id: str = field(default_factory=lambda: str(datetime.now().timestamp())[:10])
    symbol: str = ""
    timeframe: str = ""
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    generated_at: datetime = field(default_factory=datetime.now)

    # Orders
    total_orders: int = 0
    filled_orders: int = 0
    cancelled_orders: int = 0
    rejected_orders: int = 0
    pending_orders: int = 0

    # Fills
    total_fills: int = 0
    total_volume: Decimal = Decimal("0")
    total_commission: Decimal = Decimal("0")
    total_slippage: Decimal = Decimal("0")

    # Performance
    total_pnl: Decimal = Decimal("0")
    realized_pnl: Decimal = Decimal("0")
    unrealized_pnl: Decimal = Decimal("0")
    roe: Decimal = Decimal("0")  # Return on equity

    # Trade statistics
    trade_stats: Dict[str, TradeStats] = field(default_factory=dict)

    # Positions (final state)
    final_positions: Dict[str, dict] = field(default_factory=dict)

    # Metadata
    config: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    @property
    def net_pnl(self) -> Decimal:
        """P&L after costs"""
        return self.total_pnl - self.total_commission - self.total_slippage

    @property
    def win_rate(self) -> Decimal:
        """Overall win rate across all symbols"""
        total_wins = sum(ts.winning_trades for ts in self.trade_stats.values())
        total_trades = sum(ts.total_trades for ts in self.trade_stats.values())

        if total_trades == 0:
            return Decimal("0")
        return Decimal(total_wins) / Decimal(total_trades)

    def to_dict(self) -> dict:
        """Serialize to dictionary"""
        return {
            "report_id": self.report_id,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "start_date": self.start_date.isoformat() if self.start_date else None,
            "end_date": self.end_date.isoformat() if self.end_date else None,
            "generated_at": self.generated_at.isoformat(),
            "orders": {
                "total": self.total_orders,
                "filled": self.filled_orders,
                "cancelled": self.cancelled_orders,
                "rejected": self.rejected_orders,
                "pending": self.pending_orders,
            },
            "fills": {
                "total": self.total_fills,
                "total_volume": float(self.total_volume),
                "total_commission": float(self.total_commission),
                "total_slippage": float(self.total_slippage),
            },
            "performance": {
                "total_pnl": float(self.total_pnl),
                "realized_pnl": float(self.realized_pnl),
                "unrealized_pnl": float(self.unrealized_pnl),
                "net_pnl": float(self.net_pnl),
                "roe": float(self.roe),
                "win_rate": float(self.win_rate),
            },
            "trade_stats": {
                symbol: ts.to_dict()
                for symbol, ts in self.trade_stats.items()
            },
            "final_positions": self.final_positions,
            "config": self.config,
            "notes": self.notes,
        }

    def __str__(self) -> str:
        return (
            f"ExecutionReport({self.report_id}): "
            f"{self.filled_orders}/{self.total_orders} orders filled, "
            f"P&L: {self.net_pnl}, "
            f"Win Rate: {self.win_rate*100:.1f}%"
        )


@dataclass
class RiskMetrics:
    """
    Risk metrics for portfolio monitoring.

    Calculated periodically during backtest.
    """

    timestamp: datetime = field(default_factory=datetime.now)

    # Position metrics
    total_positions: int = 0
    long_positions: int = 0
    short_positions: int = 0

    # Exposure
    gross_exposure: Decimal = Decimal("0")
    net_exposure: Decimal = Decimal("0")
    long_exposure: Decimal = Decimal("0")
    short_exposure: Decimal = Decimal("0")

    # Leverage
    leverage: Decimal = Decimal("0")
    net_leverage: Decimal = Decimal("0")

    # Margin
    margin_used: Decimal = Decimal("0")
    margin_available: Decimal = Decimal("0")
    margin_utilization: Decimal = Decimal("0")

    # Concentration
    largest_position_pct: Decimal = Decimal("0")
    top3_positions_pct: Decimal = Decimal("0")

    # Drawdown
    current_drawdown: Decimal = Decimal("0")
    max_drawdown: Decimal = Decimal("0")
    peak_equity: Decimal = Decimal("0")

    def to_dict(self) -> dict:
        """Serialize to dictionary"""
        return {
            "timestamp": self.timestamp.isoformat(),
            "positions": {
                "total": self.total_positions,
                "long": self.long_positions,
                "short": self.short_positions,
            },
            "exposure": {
                "gross": float(self.gross_exposure),
                "net": float(self.net_exposure),
                "long": float(self.long_exposure),
                "short": float(self.short_exposure),
            },
            "leverage": {
                "gross": float(self.leverage),
                "net": float(self.net_leverage),
            },
            "margin": {
                "used": float(self.margin_used),
                "available": float(self.margin_available),
                "utilization": float(self.margin_utilization),
            },
            "concentration": {
                "largest_pct": float(self.largest_position_pct),
                "top3_pct": float(self.top3_positions_pct),
            },
            "drawdown": {
                "current": float(self.current_drawdown),
                "max": float(self.max_drawdown),
                "peak_equity": float(self.peak_equity),
            },
        }