"""
Portfolio Management

Tracks portfolio state including cash, equity, margin, and positions.
Provides risk metrics and portfolio-level calculations.
"""

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Dict, Optional, List
import logging

from engine.instruments import InstrumentSpec, PnLCalculator

from .position import Position, PositionManager, PositionSide

logger = logging.getLogger(__name__)


@dataclass
class PortfolioState:
    """
    Snapshot of portfolio state at a point in time.
    
    Attributes:
        timestamp: State timestamp
        cash: Available cash balance
        equity: Total portfolio equity (cash + positions)
        gross_exposure: Sum of absolute position values
        net_exposure: Long exposure - Short exposure
        long_exposure: Total long position value
        short_exposure: Total short position value
        margin_used: Margin currently in use
        margin_available: Available margin
        open_positions: Number of open positions
        pending_orders: Number of pending orders
    """
    
    timestamp: datetime = field(default_factory=datetime.now)
    cash: Decimal = Decimal("0")
    equity: Decimal = Decimal("0")
    gross_exposure: Decimal = Decimal("0")
    net_exposure: Decimal = Decimal("0")
    long_exposure: Decimal = Decimal("0")
    short_exposure: Decimal = Decimal("0")
    margin_used: Decimal = Decimal("0")
    margin_available: Decimal = Decimal("0")
    open_positions: int = 0
    pending_orders: int = 0
    
    @property
    def leverage(self) -> Decimal:
        """Gross exposure / Equity"""
        if self.equity == Decimal("0"):
            return Decimal("0")
        return self.gross_exposure / self.equity
    
    @property
    def net_leverage(self) -> Decimal:
        """Net exposure / Equity"""
        if self.equity == Decimal("0"):
            return Decimal("0")
        return self.net_exposure / self.equity
    
    @property
    def cash_ratio(self) -> Decimal:
        """Cash / Equity"""
        if self.equity == Decimal("0"):
            return Decimal("0")
        return self.cash / self.equity
    
    @property
    def margin_utilization(self) -> Decimal:
        """Margin used / Total margin"""
        total_margin = self.margin_used + self.margin_available
        if total_margin == Decimal("0"):
            return Decimal("0")
        return self.margin_used / total_margin
    
    def to_dict(self) -> dict:
        """Serialize to dictionary"""
        return {
            "timestamp": self.timestamp.isoformat(),
            "cash": float(self.cash),
            "equity": float(self.equity),
            "gross_exposure": float(self.gross_exposure),
            "net_exposure": float(self.net_exposure),
            "long_exposure": float(self.long_exposure),
            "short_exposure": float(self.short_exposure),
            "margin_used": float(self.margin_used),
            "margin_available": float(self.margin_available),
            "open_positions": self.open_positions,
            "pending_orders": self.pending_orders,
            "leverage": float(self.leverage),
            "net_leverage": float(self.net_leverage),
            "cash_ratio": float(self.cash_ratio),
            "margin_utilization": float(self.margin_utilization),
        }


class Portfolio:
    """
    Portfolio manager for tracking cash, positions, and equity.
    
    Provides:
    - Cash management (deposits, withdrawals)
    - Position aggregation
    - Equity calculation (real-time)
    - Margin tracking
    - Risk metrics
    - P&L tracking
    
    Usage:
        portfolio = Portfolio(initial_cash=100000)
        portfolio.update_position("WDO", position)
        portfolio.update_prices({"WDO": Decimal("118500")})
        
        state = portfolio.get_state()
        print(f"Equity: {state.equity}")
        print(f"Leverage: {state.leverage}")
    """
    
    def __init__(
        self,
        initial_cash: Decimal | float = Decimal("100000"),
        margin_requirement: Decimal = Decimal("0.1"),
        name: str = "Portfolio",
        instrument_spec: Optional[InstrumentSpec] = None,
    ):
        """
        Initialize portfolio.

        Args:
            initial_cash: Starting cash balance
            margin_requirement: Margin requirement (0.1 = 10%)
            name: Portfolio name
            instrument_spec: Optional per-asset financial metadata
                (engine/instruments/spec.py). When None (the default -
                every caller before Rodada 35), cash/equity/P&L
                tracking stay in points exactly as before, and margin
                logic behaves exactly as before too (point_value
                implicitly 1). When provided, margin_used/
                available_margin (calculate_margin_used(),
                get_available_margin(), and the buying-power check in
                ExecutionEngine._validate_order()) now scale by
                self.point_value - initial_cash/cash are real currency
                (R$), but exposure/price were always in raw quoted
                points, and for a point-quoted B3 future like WIN
                (~194000 pts) treating 1 point as R$1 of buying power
                is wrong by orders of magnitude (real WIN point_value
                is R$0.20) - confirmed by a real user backtest that
                got 0 fills with "insufficient margin" at every single
                signal because of exactly this (
                the development history, Rodada 35). *_currency() methods
                below are unaffected either way (they were already
                point_value-aware).
        """
        if initial_cash < 0:
            raise ValueError("Initial cash cannot be negative")
        if not (Decimal("0") <= margin_requirement <= Decimal("1")):
            raise ValueError("Margin requirement must be between 0 and 1")

        self._cash: Decimal = Decimal(str(initial_cash))
        self._initial_cash: Decimal = Decimal(str(initial_cash))
        self._margin_requirement: Decimal = Decimal(str(margin_requirement))
        self._name = name
        self._position_manager = PositionManager()
        self._realized_pnl: Decimal = Decimal("0")
        self._total_commission_paid: Decimal = Decimal("0")
        self._updated_at = datetime.now()
        self._pnl_calculator: Optional[PnLCalculator] = (
            PnLCalculator(instrument_spec) if instrument_spec else None
        )
    
    @property
    def cash(self) -> Decimal:
        """Current cash balance"""
        return self._cash
    
    @property
    def initial_cash(self) -> Decimal:
        """Initial cash (starting balance)"""
        return self._initial_cash
    
    @property
    def margin_requirement(self) -> Decimal:
        """Margin requirement fraction (0.1 = 10%)"""
        return self._margin_requirement

    @property
    def point_value(self) -> Decimal:
        """Currency per 1.0 point of price movement, per unit
        (engine/instruments/spec.py's InstrumentSpec.point_value) - 1
        (i.e. a no-op multiplier, byte-identical to the pre-Rodada-35
        behavior) when no instrument_spec was configured. Used by
        margin calculations (see calculate_margin_used()) to convert a
        points-denominated exposure into the same currency initial_cash
        is already in - NOT used by *_currency() PnL conversions, which
        already went through PnLCalculator.points_to_currency()
        directly."""
        if self._pnl_calculator is None:
            return Decimal("1")
        return self._pnl_calculator.spec.point_value
    
    @property
    def position_manager(self) -> PositionManager:
        """Position manager instance"""
        return self._position_manager
    
    @property
    def realized_pnl(self) -> Decimal:
        """Total realized P&L"""
        return self._realized_pnl
    
    @property
    def unrealized_pnl(self) -> Decimal:
        """Total unrealized P&L"""
        return self._position_manager.total_unrealized_pnl
    
    @property
    def total_pnl(self) -> Decimal:
        """Total P&L (realized + unrealized)"""
        return self._realized_pnl + self.unrealized_pnl
    
    @property
    def equity(self) -> Decimal:
        """
        Current portfolio equity.

        Equity = Initial Cash + Realized P&L + Unrealized P&L

        NOTE: this is intentionally NOT ``cash + sum(position.notional_value)``.
        ``notional_value`` is always positive regardless of side, so naively
        adding it to cash double-counts (and inflates) equity for short
        positions: opening a short already credits ``cash`` with the sale
        proceeds in ``apply_fill``, so adding the position's notional value
        again on top of that overstates equity and makes the overstatement
        grow/shrink incorrectly as price moves. Deriving equity from P&L
        instead keeps it correct for both long and short positions.
        """
        return self._initial_cash + self._realized_pnl - self._total_commission_paid + self.unrealized_pnl

    # ------------------------------------------------------------------
    # Currency conversions - opt-in, presentation-layer only. None of
    # these are read by execution/margin logic anywhere in this class;
    # they exist purely for a caller that explicitly wants a monetary
    # figure. Return None (not a guessed number) when no
    # instrument_spec was provided at construction.
    # ------------------------------------------------------------------

    def realized_pnl_currency(self) -> Optional[Decimal]:
        """Realized P&L in currency, or None if no instrument_spec was configured."""
        if self._pnl_calculator is None:
            return None
        return self._pnl_calculator.points_to_currency(self._realized_pnl)

    def unrealized_pnl_currency(self) -> Optional[Decimal]:
        """Unrealized P&L in currency, or None if no instrument_spec was configured."""
        if self._pnl_calculator is None:
            return None
        return self._pnl_calculator.points_to_currency(self.unrealized_pnl)

    def total_pnl_currency(self) -> Optional[Decimal]:
        """Total P&L in currency, or None if no instrument_spec was configured."""
        if self._pnl_calculator is None:
            return None
        return self._pnl_calculator.points_to_currency(self.total_pnl)

    def equity_currency(self) -> Optional[Decimal]:
        """Current equity in currency, or None if no instrument_spec was
        configured. initial_cash is already a real currency amount (it
        was never points); commission is passed through unconverted -
        its unit hasn't been audited yet (see the deferred margin/cash
        investigation flagged in the development history's
        Rodada 22 - not addressed here on purpose, to avoid silently
        guessing at a number that hasn't been verified)."""
        if self._pnl_calculator is None:
            return None
        return self._pnl_calculator.equity_currency(
            initial_cash=self._initial_cash,
            realized_currency=self._pnl_calculator.points_to_currency(self._realized_pnl),
            unrealized_currency=self._pnl_calculator.points_to_currency(self.unrealized_pnl),
            commission_currency=self._total_commission_paid,
        )

    @property
    def gross_exposure(self) -> Decimal:
        """Sum of absolute position values"""
        positions = self._position_manager.get_open_positions()
        return sum(abs(pos.notional_value) for pos in positions.values())
    
    @property
    def net_exposure(self) -> Decimal:
        """Net exposure (long - short)"""
        positions = self._position_manager.get_open_positions()
        long_exp = sum(pos.notional_value for pos in positions.values() if pos.is_long)
        short_exp = sum(pos.notional_value for pos in positions.values() if pos.is_short)
        return long_exp - short_exp
    
    @property
    def long_exposure(self) -> Decimal:
        """Total long exposure"""
        positions = self._position_manager.get_open_positions()
        return sum(pos.notional_value for pos in positions.values() if pos.is_long)
    
    @property
    def short_exposure(self) -> Decimal:
        """Total short exposure (absolute value)"""
        positions = self._position_manager.get_open_positions()
        return abs(sum(pos.notional_value for pos in positions.values() if pos.is_short))
    
    def deposit(self, amount: Decimal | float):
        """
        Add cash to portfolio.
        
        Args:
            amount: Amount to deposit
        """
        amount = Decimal(str(amount))
        if amount <= 0:
            raise ValueError("Deposit amount must be positive")
        
        self._cash += amount
        self._updated_at = datetime.now()
        logger.info(f"Deposit: +{amount}, new cash: {self._cash}")
    
    def withdraw(self, amount: Decimal | float):
        """
        Withdraw cash from portfolio.
        
        Args:
            amount: Amount to withdraw
        """
        amount = Decimal(str(amount))
        if amount <= 0:
            raise ValueError("Withdrawal amount must be positive")
        if amount > self._cash:
            raise ValueError(f"insufficient cash: {amount} > {self._cash}")
        
        self._cash -= amount
        self._updated_at = datetime.now()
        logger.info(f"Withdrawal: -{amount}, new cash: {self._cash}")
    
    def update_position(self, symbol: str, position: Optional[Position]):
        """
        Update or add a position.

        Passing ``None`` removes the position for the given symbol.

        Args:
            symbol: Asset symbol
            position: Position object (or None to remove)
        """
        if position is None:
            self._position_manager._positions.pop(symbol, None)
        else:
            self._position_manager._positions[symbol] = position
        self._updated_at = datetime.now()

    # ------------------------------------------------------------------
    # Compatibility API (delegates to canonical properties/methods)
    # ------------------------------------------------------------------

    def get_equity(self) -> Decimal:
        """Current portfolio equity (compat alias for ``equity`` property)."""
        return self.equity

    def get_position(self, symbol: str) -> Optional[Position]:
        """
        Get position for a symbol.

        Returns None when no position exists for the symbol
        (compat alias for ``position_manager.get_position``).
        """
        if symbol not in self._position_manager._positions:
            return None
        return self._position_manager.get_position(symbol)

    def add_realized_pnl(self, pnl: Decimal | float) -> None:
        """
        Accumulate realized P&L into the portfolio.

        Realized P&L flows into cash (profit increases cash, loss decreases).

        This is a compat hook used by tests and backtest engine to
        directly book realized P&L without going through ``apply_fill``.
        """
        amount = Decimal(str(pnl))
        self._realized_pnl += amount
        self._cash += amount
        self._updated_at = datetime.now()

    def get_portfolio_summary(self) -> dict:
        """Return portfolio summary dict (compat alias for ``get_summary``)."""
        return self.get_summary()
    
    def apply_fill(
        self,
        symbol: str,
        quantity: Decimal,
        price: Decimal,
        side: str,
        realized_pnl: Decimal = Decimal("0"),
        commission: Decimal = Decimal("0"),
        fill_id: Optional[str] = None,
        timestamp: Optional[datetime] = None,
    ):
        """
        Apply a fill to the portfolio.
        
        Updates cash, positions, and P&L.
        
        Args:
            symbol: Asset symbol
            quantity: Fill quantity
            price: Fill price
            side: "buy" or "sell"
            realized_pnl: Realized P&L from this fill
            commission: Commission paid
            fill_id: Fill identifier
            timestamp: Simulated time of the fill (defaults to wall-clock
                if not provided; callers driving a backtest should pass
                the simulated candle/event time)
        """
        # Update cash based on fill
        trade_value = quantity * price
        
        if side == "buy":
            # Buying reduces cash
            self._cash -= trade_value
        else:
            # Selling increases cash
            self._cash += trade_value
        
        # Subtract commission
        if commission > 0:
            self._cash -= commission
            self._total_commission_paid += commission
        
        # Apply fill to position
        self._position_manager.apply_fill(
            symbol=symbol,
            quantity=quantity,
            price=price,
            side=side,
            realized_pnl=realized_pnl,
            fill_id=fill_id,
            timestamp=timestamp,
        )
        
        # Update realized P&L
        if realized_pnl != Decimal("0"):
            self._realized_pnl += realized_pnl
        
        self._updated_at = timestamp or datetime.now()
        
        logger.debug(
            f"Fill applied: {side.upper()} {symbol} x{quantity} @ {price}, "
            f"commission: {commission}"
        )
    
    def update_prices(self, prices: Dict[str, Decimal], timestamp: Optional[datetime] = None):
        """
        Update market prices for all positions.
        
        Args:
            prices: Dict of symbol -> price
            timestamp: Simulated time of this update
        """
        self._position_manager.update_prices(prices, timestamp)
        self._updated_at = timestamp or datetime.now()
    
    def update_price(self, symbol: str, price: Decimal, timestamp: Optional[datetime] = None):
        """
        Update market price for a single symbol.
        
        Args:
            symbol: Symbol to update
            price: New price
            timestamp: Simulated time of this update
        """
        self._position_manager.update_prices({symbol: price}, timestamp)
        self._updated_at = timestamp or datetime.now()
    
    def calculate_margin_used(self) -> Decimal:
        """
        Calculate margin currently in use, in the same currency
        initial_cash/cash are already in.

        Margin = Gross Exposure (points) * Point Value * Margin Requirement

        The Point Value factor (1 when no instrument_spec was
        configured - see the point_value property) is what makes this
        comparable to cash at all for a point-quoted instrument; gross_
        exposure alone is qty*price in raw points, which is not a
        currency amount (Rodada 35).
        """
        return self.gross_exposure * self.point_value * self._margin_requirement
    
    def get_available_margin(self) -> Decimal:
        """
        Calculate available margin.

        Available Margin = Equity - Margin Used (currency-scaled equity,
        not raw .cash).

        Rodada 57: .cash tracks notional debit/credit per fill
        (apply_fill() below: buy -= qty*price, sell += qty*price) - a
        spot/equity-style convention that only becomes economically
        meaningful again once a position round-trips back to flat. While
        a position is open, .cash is not "how much money is actually
        available" - for a SHORT position specifically it credits the
        full notional as if the sale proceeds were real spendable cash,
        which is not true for a margined derivative. Reproduced on a
        real WIN grid strategy (10% margin, R$100k initial_cash): the
        first ~24-lot short credited .cash to +R$4.6M (vs the true ~
        R$100k), get_available_margin() saw that inflated number as
        "margin to spare", approved dramatically more same-side size on
        top of it, and the position ran to 324 contracts before cash
        collapsed to -R$58M - every single one of those approvals had
        individually "passed" this check against a cash figure that
        never reflected real capital while the position was open (see
        the development history, Rodada 57).

        .equity is built from realized_pnl + unrealized_pnl instead
        (Position's own price-delta tracking, untouched by the
        notional debit/credit above), so it stays economically correct
        regardless of position side or how long the position has been
        open - exactly the figure a real margin account's "available
        margin" should be measured against.

        Uses the currency-scaled equity (equity_currency()) when an
        instrument_spec is configured, since margin_used is already
        point_value-scaled and comparing it against points-denominated
        equity would reintroduce the same unit mismatch this fix closes
        (Rodada 35's "points-value-as-currency" gap) - falls back to the
        raw (points) equity when no instrument_spec was given, which is
        already dimensionally correct there (point_value defaults to a
        no-op 1).
        """
        margin_used = self.calculate_margin_used()
        equity = self.equity_currency()
        if equity is None:
            equity = self.equity
        return max(Decimal("0"), equity - margin_used)
    
    def get_state(
        self,
        pending_orders: int = 0
    ) -> PortfolioState:
        """
        Get current portfolio state.
        
        Args:
            pending_orders: Number of pending orders
        
        Returns:
            PortfolioState snapshot
        """
        open_positions = self._position_manager.get_open_positions()
        
        return PortfolioState(
            timestamp=datetime.now(),
            cash=self._cash,
            equity=self.equity,
            gross_exposure=self.gross_exposure,
            net_exposure=self.net_exposure,
            long_exposure=self.long_exposure,
            short_exposure=self.short_exposure,
            margin_used=self.calculate_margin_used(),
            margin_available=self.get_available_margin(),
            open_positions=len(open_positions),
            pending_orders=pending_orders,
        )
    
    def get_summary(self) -> dict:
        """Get portfolio summary as dictionary"""
        state = self.get_state()
        
        return {
            "name": self._name,
            "state": state.to_dict(),
            "pnl": {
                "realized": float(self._realized_pnl),
                "unrealized": float(self.unrealized_pnl),
                "total": float(self.total_pnl),
                "total_percent": float((self.total_pnl / self._initial_cash) * Decimal("100")) if self._initial_cash > 0 else 0,
            },
            "positions": {
                symbol: pos.to_dict()
                for symbol, pos in self._position_manager.get_open_positions().items()
            },
        }
    
    def __str__(self) -> str:
        """Human-readable representation"""
        state = self.get_state()
        pnl_sign = "+" if self.total_pnl >= 0 else ""
        
        return (
            f"Portfolio({self._name}): "
            f"Equity: {state.equity}, "
            f"Cash: {state.cash}, "
            f"P&L: {pnl_sign}{self.total_pnl} ({pnl_sign}{(self.total_pnl / self._initial_cash * Decimal('100')):.2f}%), "
            f"Leverage: {state.leverage:.2f}x, "
            f"Positions: {state.open_positions}"
        )
    
    def __repr__(self) -> str:
        return f"Portfolio(name={self._name}, equity={self.equity}, cash={self._cash})"