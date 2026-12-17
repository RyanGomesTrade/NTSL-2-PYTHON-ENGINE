"""
Strategy State Management

Immutable state objects for strategy execution.
Provides snapshot and restoration capabilities.
"""
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Optional, Dict, List, Any
from enum import Enum, auto
import uuid


class StrategyStatus(Enum):
    """Strategy execution status"""
    CREATED = auto()
    INITIALIZING = auto()
    READY = auto()
    RUNNING = auto()
    PAUSED = auto()
    STOPPED = auto()
    ERROR = auto()


class BarStatus(Enum):
    """Bar formation status"""
    INCOMPLETE = auto()
    COMPLETE = auto()


@dataclass(frozen=True)
class BarState:
    """
    Current bar state.
    
    Immutable snapshot of current market data.
    """
    symbol: str
    timestamp: datetime
    open: Decimal = Decimal("0")
    high: Decimal = Decimal("0")
    low: Decimal = Decimal("0")
    close: Decimal = Decimal("0")
    volume: Decimal = Decimal("0")
    trades: int = 0
    status: BarStatus = BarStatus.INCOMPLETE
    bar_number: int = 0
    
    @property
    def price_range(self) -> Decimal:
        """High - Low"""
        return self.high - self.low
    
    @property
    def body_size(self) -> Decimal:
        """|Close - Open|"""
        return abs(self.close - self.open)
    
    @property
    def is_complete(self) -> bool:
        return self.status == BarStatus.COMPLETE
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'symbol': self.symbol,
            'timestamp': self.timestamp.isoformat(),
            'open': str(self.open),
            'high': str(self.high),
            'low': str(self.low),
            'close': str(self.close),
            'volume': str(self.volume),
            'trades': self.trades,
            'status': self.status.name,
            'bar_number': self.bar_number
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'BarState':
        """Create from dictionary"""
        return cls(
            symbol=data['symbol'],
            timestamp=datetime.fromisoformat(data['timestamp']),
            open=Decimal(data['open']),
            high=Decimal(data['high']),
            low=Decimal(data['low']),
            close=Decimal(data['close']),
            volume=Decimal(data['volume']),
            trades=data['trades'],
            status=BarStatus[data['status']],
            bar_number=data['bar_number']
        )


@dataclass(frozen=True)
class PositionState:
    """
    Position state for a single symbol.
    
    Immutable snapshot of position metrics.
    """
    symbol: str
    quantity: Decimal = Decimal("0")
    avg_entry_price: Decimal = Decimal("0")
    current_price: Decimal = Decimal("0")
    realized_pnl: Decimal = Decimal("0")
    unrealized_pnl: Decimal = Decimal("0")
    total_commission: Decimal = Decimal("0")
    total_slippage: Decimal = Decimal("0")
    entry_count: int = 0
    exit_count: int = 0
    last_update: datetime = field(default_factory=datetime.now)
    
    @property
    def is_long(self) -> bool:
        return self.quantity > Decimal("0")
    
    @property
    def is_short(self) -> bool:
        return self.quantity < Decimal("0")
    
    @property
    def is_flat(self) -> bool:
        return self.quantity == Decimal("0")
    
    @property
    def exposure(self) -> Decimal:
        """Absolute position value"""
        return abs(self.quantity * self.current_price)
    
    @property
    def total_pnl(self) -> Decimal:
        """Realized + Unrealized P&L"""
        return self.realized_pnl + self.unrealized_pnl
    
    @property
    def total_pnl_pct(self) -> Decimal:
        """Total P&L as percentage of entry value"""
        entry_value = abs(self.quantity * self.avg_entry_price)
        if entry_value == Decimal("0"):
            return Decimal("0")
        return (self.total_pnl / entry_value) * Decimal("100")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'symbol': self.symbol,
            'quantity': str(self.quantity),
            'avg_entry_price': str(self.avg_entry_price),
            'current_price': str(self.current_price),
            'realized_pnl': str(self.realized_pnl),
            'unrealized_pnl': str(self.unrealized_pnl),
            'total_commission': str(self.total_commission),
            'total_slippage': str(self.total_slippage),
            'entry_count': self.entry_count,
            'exit_count': self.exit_count,
            'last_update': self.last_update.isoformat()
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'PositionState':
        """Create from dictionary"""
        return cls(
            symbol=data['symbol'],
            quantity=Decimal(data['quantity']),
            avg_entry_price=Decimal(data['avg_entry_price']),
            current_price=Decimal(data['current_price']),
            realized_pnl=Decimal(data['realized_pnl']),
            unrealized_pnl=Decimal(data['unrealized_pnl']),
            total_commission=Decimal(data['total_commission']),
            total_slippage=Decimal(data['total_slippage']),
            entry_count=data['entry_count'],
            exit_count=data['exit_count'],
            last_update=datetime.fromisoformat(data['last_update'])
        )


@dataclass(frozen=True)
class PerformanceState:
    """
    Strategy performance state.
    
    Immutable snapshot of all performance metrics.
    """
    total_return: Decimal = Decimal("0")
    total_return_pct: Decimal = Decimal("0")
    realized_pnl: Decimal = Decimal("0")
    unrealized_pnl: Decimal = Decimal("0")
    gross_profit: Decimal = Decimal("0")
    gross_loss: Decimal = Decimal("0")
    total_commission: Decimal = Decimal("0")
    total_slippage: Decimal = Decimal("0")
    win_rate: Decimal = Decimal("0")
    profit_factor: Decimal = Decimal("0")
    sharpe_ratio: Decimal = Decimal("0")
    sortino_ratio: Decimal = Decimal("0")
    max_drawdown: Decimal = Decimal("0")
    max_drawdown_pct: Decimal = Decimal("0")
    avg_win: Decimal = Decimal("0")
    avg_loss: Decimal = Decimal("0")
    avg_trade_pnl: Decimal = Decimal("0")
    largest_win: Decimal = Decimal("0")
    largest_loss: Decimal = Decimal("0")
    consecutive_wins: int = 0
    consecutive_losses: int = 0
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    breakeven_trades: int = 0
    total_bars: int = 0
    start_time: datetime = field(default_factory=datetime.now)
    last_update: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'total_return': str(self.total_return),
            'total_return_pct': str(self.total_return_pct),
            'realized_pnl': str(self.realized_pnl),
            'unrealized_pnl': str(self.unrealized_pnl),
            'gross_profit': str(self.gross_profit),
            'gross_loss': str(self.gross_loss),
            'total_commission': str(self.total_commission),
            'total_slippage': str(self.total_slippage),
            'win_rate': str(self.win_rate),
            'profit_factor': str(self.profit_factor),
            'sharpe_ratio': str(self.sharpe_ratio),
            'sortino_ratio': str(self.sortino_ratio),
            'max_drawdown': str(self.max_drawdown),
            'max_drawdown_pct': str(self.max_drawdown_pct),
            'avg_win': str(self.avg_win),
            'avg_loss': str(self.avg_loss),
            'avg_trade_pnl': str(self.avg_trade_pnl),
            'largest_win': str(self.largest_win),
            'largest_loss': str(self.largest_loss),
            'consecutive_wins': self.consecutive_wins,
            'consecutive_losses': self.consecutive_losses,
            'total_trades': self.total_trades,
            'winning_trades': self.winning_trades,
            'losing_trades': self.losing_trades,
            'breakeven_trades': self.breakeven_trades,
            'total_bars': self.total_bars,
            'start_time': self.start_time.isoformat(),
            'last_update': self.last_update.isoformat()
        }


@dataclass
class StrategyState:
    """
    Complete strategy state.
    
    Mutable container aggregating all state components.
    Use snapshot() for immutable copy.
    """
    strategy_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    status: StrategyStatus = StrategyStatus.CREATED
    current_bar: Optional[BarState] = None
    positions: Dict[str, PositionState] = field(default_factory=dict)
    performance: PerformanceState = field(default_factory=PerformanceState)
    indicators: Dict[str, Dict[str, Decimal]] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    custom_variables: Dict[str, Any] = field(default_factory=dict)
    phase: str = "created"
    bar_count: int = 0
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    
    @property
    def is_running(self) -> bool:
        return self.status == StrategyStatus.RUNNING
    
    @property
    def is_ready(self) -> bool:
        return self.status == StrategyStatus.READY
    
    @property
    def has_errors(self) -> bool:
        return len(self.errors) > 0
    
    def get_position(self, symbol: str) -> Optional[PositionState]:
        """Get position state for symbol"""
        return self.positions.get(symbol)
    
    def get_indicator(self, symbol: str, name: str) -> Optional[Decimal]:
        """Get indicator value for symbol"""
        if symbol in self.indicators:
            return self.indicators[symbol].get(name)
        return None
    
    def add_error(self, error: str):
        """Add error to state (use carefully)"""
        self.errors.append(error)
        self.updated_at = datetime.now()
    
    def snapshot(self) -> 'StrategyState':
        """Create immutable snapshot"""
        from copy import deepcopy
        return deepcopy(self)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'strategy_id': self.strategy_id,
            'status': self.status.name,
            'current_bar': self.current_bar.to_dict() if self.current_bar else None,
            'positions': {k: v.to_dict() for k, v in self.positions.items()},
            'performance': self.performance.to_dict(),
            'indicators': {
                k: {ik: str(iv) for ik, iv in v.items()}
                for k, v in self.indicators.items()
            },
            'errors': self.errors,
            'metadata': self.metadata,
            'created_at': self.created_at.isoformat(),
            'updated_at': self.updated_at.isoformat()
        }