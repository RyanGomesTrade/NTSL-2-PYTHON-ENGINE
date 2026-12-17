"""
Statistics Engine - Performance Tracking and Analytics

Responsibilities:
- Real-time performance metrics
- Trade statistics (win rate, avg win/loss, profit factor)
- Session statistics (hourly, daily, weekly)
- Performance attribution
- Trade logging and history
- Report generation (Markdown, JSON)

NOT Responsible For:
- Risk limits enforcement (Risk Engine)
- Order routing (Broker)
- Indicator calculation (Indicator Engine)
"""

from dataclasses import dataclass, field
from datetime import datetime, date, timedelta
from decimal import Decimal
from typing import Dict, List, Optional, Any, Sequence, Tuple
from collections import defaultdict
from enum import Enum
import json

from engine.instruments import Side
from .models import EquityCurve, EquityPoint, StatisticsInput, StatisticsResult, TradeResult


class TradeType(Enum):
    """Type of trade for categorization"""
    LONG = "long"
    SHORT = "short"


@dataclass
class Trade:
    """
    Represents a completed trade.
    
    Attributes:
        trade_id: Unique identifier
        symbol: Trading symbol
        side: Long or short
        entry_price: Average entry price
        exit_price: Average exit price
        quantity: Trade size
        entry_time: When position was opened
        exit_time: When position was closed
        gross_pnl: P&L before commissions
        commission: Total commissions paid
        net_pnl: P&L after commissions
        exit_reason: Why the trade exited
    """
    
    trade_id: str
    symbol: str
    side: TradeType
    entry_price: Decimal
    exit_price: Decimal
    quantity: Decimal
    entry_time: datetime
    exit_time: datetime
    gross_pnl: Decimal
    commission: Decimal
    net_pnl: Decimal
    exit_reason: str = ""
    
    @property
    def total_return(self) -> Decimal:
        """Return total return as percentage of entry value."""
        if self.entry_price == Decimal("0") or self.quantity == Decimal("0"):
            return Decimal("0")
        entry_value = self.entry_price * self.quantity
        if entry_value == Decimal("0"):
            return Decimal("0")
        return (self.net_pnl / entry_value) * Decimal("100")

    @property
    def pnl_percent(self) -> Decimal:
        """Alias for total_return (backward compatibility)"""
        return self.total_return
    
    @property
    def duration(self) -> timedelta:
        """Return trade duration"""
        return self.exit_time - self.entry_time
    
    @property
    def is_winner(self) -> bool:
        """Return True if trade was profitable"""
        return self.net_pnl > Decimal("0")
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization"""
        return {
            'trade_id': self.trade_id,
            'symbol': self.symbol,
            'side': self.side.value,
            'entry_price': str(self.entry_price),
            'exit_price': str(self.exit_price),
            'quantity': str(self.quantity),
            'entry_time': self.entry_time.isoformat(),
            'exit_time': self.exit_time.isoformat(),
            'gross_pnl': str(self.gross_pnl),
            'commission': str(self.commission),
            'net_pnl': str(self.net_pnl),
            'exit_reason': self.exit_reason,
            'pnl_percent': str(self.pnl_percent),
            'duration_seconds': self.duration.total_seconds(),
            'is_winner': self.is_winner
        }


@dataclass
class TradeStats:
    """
    Aggregate trade statistics.
    
    Attributes:
        total_trades: Total number of trades
        winning_trades: Number of winning trades
        losing_trades: Number of losing trades
        win_rate: Percentage of winning trades
        total_gross_pnl: Sum of gross P&L
        total_commission: Sum of commissions
        total_net_pnl: Sum of net P&L
        avg_win: Average winning trade P&L
        avg_loss: Average losing trade P&L
        profit_factor: Gross wins / Gross losses
        avg_trade_pnl: Average P&L per trade
        largest_win: Largest winning trade
        largest_loss: Largest losing trade
        avg_winner_duration: Average duration of winning trades
        avg_loser_duration: Average duration of losing trades
        consecutive_wins: Max consecutive wins
        consecutive_losses: Max consecutive losses
    """
    
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: Decimal = Decimal("0")
    total_gross_pnl: Decimal = Decimal("0")
    total_commission: Decimal = Decimal("0")
    total_net_pnl: Decimal = Decimal("0")
    avg_win: Decimal = Decimal("0")
    avg_loss: Decimal = Decimal("0")
    profit_factor: Decimal = Decimal("0")
    avg_trade_pnl: Decimal = Decimal("0")
    largest_win: Decimal = Decimal("0")
    largest_loss: Decimal = Decimal("0")
    avg_winner_duration: timedelta = timedelta(0)
    avg_loser_duration: timedelta = timedelta(0)
    consecutive_wins: int = 0
    consecutive_losses: int = 0
    
    def calculate(self, trades: List[Trade]) -> 'TradeStats':
        """Calculate statistics from list of trades"""
        if not trades:
            return self
        
        self.total_trades = len(trades)
        self.winning_trades = sum(1 for t in trades if t.is_winner)
        self.losing_trades = self.total_trades - self.winning_trades
        
        if self.total_trades > 0:
            self.win_rate = Decimal(self.winning_trades) / Decimal(self.total_trades) * Decimal("100")
        
        winning_pnl = Decimal("0")
        losing_pnl = Decimal("0")
        winning_durations = []
        losing_durations = []
        
        for trade in trades:
            self.total_gross_pnl += trade.gross_pnl
            self.total_commission += trade.commission
            self.total_net_pnl += trade.net_pnl
            
            if trade.is_winner:
                winning_pnl += trade.net_pnl
                winning_durations.append(trade.duration)
                if trade.net_pnl > self.largest_win:
                    self.largest_win = trade.net_pnl
            else:
                losing_pnl += trade.net_pnl
                losing_durations.append(trade.duration)
                if trade.net_pnl < self.largest_loss:
                    self.largest_loss = trade.net_pnl
        
        if self.winning_trades > 0:
            self.avg_win = winning_pnl / Decimal(self.winning_trades)
            self.avg_winner_duration = sum(winning_durations, timedelta(0)) / self.winning_trades
        
        if self.losing_trades > 0:
            self.avg_loss = losing_pnl / Decimal(self.losing_trades)
            self.avg_loser_duration = sum(losing_durations, timedelta(0)) / self.losing_trades
        
        if losing_pnl != Decimal("0"):
            self.profit_factor = abs(winning_pnl / losing_pnl)
        
        if self.total_trades > 0:
            self.avg_trade_pnl = self.total_net_pnl / Decimal(self.total_trades)
        
        # Calculate consecutive wins/losses
        self._calculate_consecutive(trades)
        
        return self
    
    def _calculate_consecutive(self, trades: List[Trade]) -> None:
        """Calculate max consecutive wins and losses"""
        max_wins = 0
        max_losses = 0
        current_wins = 0
        current_losses = 0
        
        for trade in trades:
            if trade.is_winner:
                current_wins += 1
                current_losses = 0
                max_wins = max(max_wins, current_wins)
            else:
                current_losses += 1
                current_wins = 0
                max_losses = max(max_losses, current_losses)
        
        self.consecutive_wins = max_wins
        self.consecutive_losses = max_losses
    
    def to_dict(self) -> dict:
        """Convert to dictionary"""
        return {
            'total_trades': self.total_trades,
            'winning_trades': self.winning_trades,
            'losing_trades': self.losing_trades,
            'win_rate': str(self.win_rate),
            'total_gross_pnl': str(self.total_gross_pnl),
            'total_commission': str(self.total_commission),
            'total_net_pnl': str(self.total_net_pnl),
            'avg_win': str(self.avg_win),
            'avg_loss': str(self.avg_loss),
            'profit_factor': str(self.profit_factor),
            'avg_trade_pnl': str(self.avg_trade_pnl),
            'largest_win': str(self.largest_win),
            'largest_loss': str(self.largest_loss),
            'avg_winner_duration_seconds': self.avg_winner_duration.total_seconds(),
            'avg_loser_duration_seconds': self.avg_loser_duration.total_seconds(),
            'consecutive_wins': self.consecutive_wins,
            'consecutive_losses': self.consecutive_losses
        }


@dataclass
class SessionStats:
    """
    Statistics for a trading session (hour, day, week).
    
    Attributes:
        period_start: Start of period
        period_end: End of period
        period_type: 'hour', 'day', 'week', 'month'
        trades: Number of trades in period
        win_rate: Win rate in period
        net_pnl: Net P&L in period
        gross_pnl: Gross P&L in period
        commission: Total commissions
        avg_trade_pnl: Average P&L per trade
        best_trade: Best trade in period
        worst_trade: Worst trade in period
        is_profitable: True if net_pnl > 0
    """
    
    period_start: datetime
    period_end: datetime
    period_type: str
    trades: int = 0
    win_rate: Decimal = Decimal("0")
    net_pnl: Decimal = Decimal("0")
    gross_pnl: Decimal = Decimal("0")
    commission: Decimal = Decimal("0")
    avg_trade_pnl: Decimal = Decimal("0")
    best_trade: Optional[Trade] = None
    worst_trade: Optional[Trade] = None
    
    @property
    def is_profitable(self) -> bool:
        """Return True if session was profitable"""
        return self.net_pnl > Decimal("0")
    
    def to_dict(self) -> dict:
        """Convert to dictionary"""
        return {
            'period_start': self.period_start.isoformat(),
            'period_end': self.period_end.isoformat(),
            'period_type': self.period_type,
            'trades': self.trades,
            'win_rate': str(self.win_rate),
            'net_pnl': str(self.net_pnl),
            'gross_pnl': str(self.gross_pnl),
            'commission': str(self.commission),
            'avg_trade_pnl': str(self.avg_trade_pnl),
            'best_trade': self.best_trade.to_dict() if self.best_trade else None,
            'worst_trade': self.worst_trade.to_dict() if self.worst_trade else None,
            'is_profitable': self.is_profitable
        }


# ---------------------------------------------------------------------------
# Pure computation pipeline (engine-agnostic - see engine/statistics/models.py
# and the development history's Rodada 22 for the full design).
#
# StatisticsEngine.compute() below is a pure function of its
# StatisticsInput: it never knows which engine produced the trades/
# equity curve, never recomputes PnL from entry_price/exit_price
# (only reads pnl_currency/pnl_points, already computed by
# PnLCalculator), and never touches equity_curve except to read it -
# EquityCurveBuilder is the only thing allowed to build one. Everything
# below this comment is module-level (no shared state) on purpose (see
# Rodada 22's critical review, item 8.2).
# ---------------------------------------------------------------------------

def _closed_trades_sorted(trades: Sequence[TradeResult]) -> List[TradeResult]:
    closed = [t for t in trades if t.is_closed]
    closed.sort(key=lambda t: t.exit_time)
    return closed


def _mean(values: Sequence[Decimal]) -> Decimal:
    return sum(values, Decimal("0")) / len(values) if values else Decimal("0")


def _stdev(values: Sequence[Decimal]) -> Decimal:
    if len(values) < 2:
        return Decimal("0")
    m = _mean(values)
    variance = sum((v - m) ** 2 for v in values) / (len(values) - 1)
    return variance.sqrt()


def _consecutive_streaks(closed_trades: Sequence[TradeResult]) -> Tuple[int, int]:
    max_wins = max_losses = cur_wins = cur_losses = 0
    for t in closed_trades:
        if t.is_winner:
            cur_wins += 1
            cur_losses = 0
            max_wins = max(max_wins, cur_wins)
        else:
            cur_losses += 1
            cur_wins = 0
            max_losses = max(max_losses, cur_losses)
    return max_wins, max_losses


def _drawdown_episodes(
    points: Sequence[EquityPoint],
) -> List[Tuple[Decimal, Decimal, Decimal, datetime, datetime]]:
    """Each episode: (peak_value, trough_value, trough_pct, start_ts, end_ts).
    start_ts is when the running peak was set (drawdown begins); end_ts
    is when equity recovers back to that peak, or the last point if it
    never recovers. Ranked by trough_pct - a documented, South Krenak-owned
    convention, not required to match backtesting.py's internal one."""
    episodes: List[Tuple[Decimal, Decimal, Decimal, datetime, datetime]] = []
    if not points:
        return episodes
    peak = points[0].equity_currency
    peak_ts = points[0].timestamp
    in_dd = False
    trough = peak
    start_ts = peak_ts
    for p in points:
        if p.equity_currency >= peak:
            if in_dd:
                pct = (peak - trough) / peak * 100 if peak > 0 else Decimal("0")
                episodes.append((peak, trough, pct, start_ts, p.timestamp))
                in_dd = False
            peak = p.equity_currency
            peak_ts = p.timestamp
            trough = peak
        else:
            if not in_dd:
                in_dd = True
                start_ts = peak_ts
                trough = p.equity_currency
            elif p.equity_currency < trough:
                trough = p.equity_currency
    if in_dd:
        pct = (peak - trough) / peak * 100 if peak > 0 else Decimal("0")
        episodes.append((peak, trough, pct, start_ts, points[-1].timestamp))
    return episodes


def _daily_last_values(points: Sequence[EquityPoint]) -> List[Decimal]:
    """Last equity value observed on each calendar day - the basis for
    every annualized metric below. Deliberately resampled to daily
    (not raw bar-to-bar) so a 1-minute backtest doesn't get absurdly
    over-annualized versus a daily one - the same pitfall backtesting.py
    itself works around with its own resample() call."""
    by_day: Dict[date, Decimal] = {}
    for p in points:
        by_day[p.timestamp.date()] = p.equity_currency
    return list(by_day.values())


def _period_returns(values: Sequence[Decimal]) -> List[Decimal]:
    returns = []
    for prev, curr in zip(values, values[1:]):
        if prev != 0:
            returns.append((curr - prev) / prev)
    return returns


def _geometric_annualized_return(daily_returns: Sequence[Decimal], periods_per_year: Decimal) -> Decimal:
    """Compounds daily returns then annualizes - matches how
    professional platforms typically report annualized return, not a
    naive arithmetic-mean extrapolation. Uses float internally (this is
    an inherently approximate risk statistic, unlike PnL/equity itself,
    which stay Decimal-exact throughout the rest of this pipeline)."""
    if not daily_returns:
        return Decimal("0")
    total = 1.0
    for r in daily_returns:
        total *= (1.0 + float(r))
    if total <= 0:
        return Decimal("0")
    n = len(daily_returns)
    periods = float(periods_per_year)
    try:
        annualized = total ** (periods / n) - 1.0
    except OverflowError:
        return Decimal("0")
    return Decimal(str(annualized))


def _infer_periods_per_year(points: Sequence[EquityPoint]) -> Decimal:
    """Documented heuristic (see StatisticsInput.periods_per_year's
    docstring for how to override it): 252 trading days/year whenever
    the equity curve spans more than one calendar day; falls back to
    the actual day count for single-day backtests to avoid absurd
    extrapolation from one day of data."""
    days = len({p.timestamp.date() for p in points})
    return Decimal("252") if days > 1 else Decimal(str(max(days, 1)))


class StatisticsEngine:
    """
    Main statistics engine.

    Two independent capabilities:

    1. compute(StatisticsInput) -> StatisticsResult - a pure, static,
       engine-agnostic function (the canonical statistics pipeline -
       see engine/statistics/models.py). This is what every backtest
       engine's adapter should feed.
    2. The original stateful record_trade()/get_trade_stats()/
       generate_report() API below, kept as-is (nothing here changed)
       for existing callers/tests - a lighter-weight incremental
       tracker, not part of the canonical pipeline.

    Usage (pipeline):
        result = StatisticsEngine.compute(statistics_input)

    Usage (legacy, stateful):
        engine = StatisticsEngine()
        engine.record_trade(trade)
        stats = engine.get_trade_stats()
        session = engine.get_session_stats('day')
        report = engine.generate_report()
    """

    @staticmethod
    def compute(input: StatisticsInput) -> StatisticsResult:
        closed = _closed_trades_sorted(input.trades)
        # Every trade-level statistic below reads net_pnl_currency
        # (gross - commission), NEVER pnl_currency. Mixing the two is
        # what produced the self-contradictory report in Rodada 43:
        # win rate 50.3% + profit factor 1.14 ("profitable") printed
        # next to a -12.78% return, because total_net_pnl/avg_trade/the
        # equity curve were already net while the win/loss
        # classification, avg_win/avg_loss/largest_*, profit_factor,
        # streaks, SQN and Kelly were still gross. total_commission is
        # reported separately so gross stays recoverable.
        winners = [t for t in closed if t.net_pnl_currency > 0]
        losers = [t for t in closed if t.net_pnl_currency < 0]
        breakeven = [t for t in closed if t.net_pnl_currency == 0]

        total = len(closed)
        win_count = len(winners)
        loss_count = len(losers)
        win_rate_pct = (Decimal(win_count) / total * 100) if total else Decimal("0")

        net_pnls = [t.net_pnl_currency for t in closed]
        total_net_pnl = sum(net_pnls, Decimal("0"))
        total_commission = sum((t.commission_currency for t in closed), Decimal("0"))
        avg_win = _mean([t.net_pnl_currency for t in winners])
        avg_loss = _mean([t.net_pnl_currency for t in losers])
        avg_trade = total_net_pnl / total if total else Decimal("0")
        largest_win = max((t.net_pnl_currency for t in winners), default=Decimal("0"))
        largest_loss = min((t.net_pnl_currency for t in losers), default=Decimal("0"))

        win_sum = sum((t.net_pnl_currency for t in winners), Decimal("0"))
        loss_sum = sum((t.net_pnl_currency for t in losers), Decimal("0"))
        profit_factor = abs(win_sum / loss_sum) if loss_sum != 0 else Decimal("0")

        consecutive_wins, consecutive_losses = _consecutive_streaks(closed)

        points = input.equity_curve.points
        final_equity = points[-1].equity_currency if points else input.initial_cash
        total_return_pct = (
            (final_equity - input.initial_cash) / input.initial_cash * 100
            if input.initial_cash != 0 else Decimal("0")
        )

        episodes = _drawdown_episodes(points)
        if episodes:
            worst = max(episodes, key=lambda e: e[2])
            max_dd_pct = worst[2]
            max_dd_currency = worst[0] - worst[1]
            max_dd_duration: Optional[timedelta] = worst[4] - worst[3]
            avg_dd_pct = _mean([e[2] for e in episodes])
            avg_dd_duration: Optional[timedelta] = sum(
                (e[4] - e[3] for e in episodes), timedelta(0)
            ) / len(episodes)
        else:
            max_dd_pct = Decimal("0")
            max_dd_currency = Decimal("0")
            max_dd_duration = None
            avg_dd_pct = Decimal("0")
            avg_dd_duration = None

        periods_per_year = input.periods_per_year or _infer_periods_per_year(points)
        daily_values = _daily_last_values(points)
        daily_returns = _period_returns(daily_values)
        annualized_return_pct: Optional[Decimal]
        annualized_vol_pct: Optional[Decimal]
        cagr_pct: Optional[Decimal]
        if daily_returns:
            ann_return = _geometric_annualized_return(daily_returns, periods_per_year)
            annualized_return_pct = ann_return * 100
            vol = _stdev(daily_returns) * Decimal(str(float(periods_per_year) ** 0.5))
            annualized_vol_pct = vol * 100
        else:
            ann_return = None
            annualized_return_pct = None
            annualized_vol_pct = None

        if points and len(points) > 1 and input.initial_cash > 0:
            span = points[-1].timestamp - points[0].timestamp
            years = Decimal(str(span.days + span.seconds / 86400)) / Decimal("365.25")
            if years > 0:
                cagr_pct = (
                    (final_equity / input.initial_cash) ** (Decimal("1") / years) - 1
                ) * 100 if final_equity > 0 else None
            else:
                cagr_pct = None
        else:
            cagr_pct = None

        rf = input.risk_free_rate
        # None, never 0, when there is not enough data to measure it.
        # Every annualized figure below is built from CALENDAR-DAILY
        # equity samples (_daily_last_values), so a backtest spanning two
        # calendar days produces exactly one daily return, _stdev needs
        # two, and volatility comes back 0. That used to surface as
        # "Sharpe 0.00" - indistinguishable from a real measurement of
        # zero - for EVERY intraday backtest shorter than three calendar
        # days (Rodada 44).
        sharpe_ratio: Optional[Decimal]
        if ann_return is not None and annualized_vol_pct not in (None, Decimal("0")):
            sharpe_ratio = (annualized_return_pct - rf * 100) / annualized_vol_pct
        else:
            sharpe_ratio = None

        # Same rule as sharpe_ratio above: a downside deviation of 0 means
        # fewer than two losing daily samples, i.e. nothing to measure -
        # not a downside-free strategy.
        sortino_ratio: Optional[Decimal]
        if ann_return is not None and daily_returns:
            downside = [r for r in daily_returns if r < 0]
            downside_dev = _stdev(downside) * Decimal(str(float(periods_per_year) ** 0.5))
            sortino_ratio = (
                (annualized_return_pct - rf * 100) / (downside_dev * 100)
                if downside_dev != 0 else None
            )
        else:
            sortino_ratio = None

        if annualized_return_pct is not None and max_dd_pct != 0:
            calmar_ratio = annualized_return_pct / max_dd_pct
        else:
            calmar_ratio = Decimal("0")

        trade_pnls = [t.net_pnl_currency for t in closed]
        sqn = (
            Decimal(str(len(closed) ** 0.5)) * _mean(trade_pnls) / _stdev(trade_pnls)
            if len(closed) > 1 and _stdev(trade_pnls) != 0 else Decimal("0")
        )

        win_rate_frac = win_rate_pct / 100
        if avg_win != 0 and avg_loss != 0:
            kelly_criterion = win_rate_frac - (1 - win_rate_frac) / (avg_win / abs(avg_loss))
        else:
            kelly_criterion = Decimal("0")

        sharpe_trades = (
            Decimal(str(len(closed) ** 0.5)) * _mean(trade_pnls) / _stdev(trade_pnls)
            if len(closed) > 1 and _stdev(trade_pnls) != 0 else Decimal("0")
        )

        def _trade_pct(t: TradeResult) -> Decimal:
            if t.exit_price is None or t.entry_price == 0:
                return Decimal("0")
            ratio = (t.exit_price / t.entry_price - 1) if t.side is Side.LONG else (t.entry_price / t.exit_price - 1)
            return ratio * 100

        trade_pcts = [_trade_pct(t) for t in closed]
        best_trade_pct = max(trade_pcts, default=Decimal("0"))
        worst_trade_pct = min(trade_pcts, default=Decimal("0"))

        exposure_time_pct = (
            Decimal(sum(1 for p in points if p.has_open_position)) / len(points) * 100
            if points else Decimal("0")
        )

        return StatisticsResult(
            total_trades=total,
            winning_trades=win_count,
            losing_trades=loss_count,
            breakeven_trades=len(breakeven),
            win_rate_pct=win_rate_pct,
            total_net_pnl_currency=total_net_pnl,
            total_commission_currency=total_commission,
            avg_win_currency=avg_win,
            avg_loss_currency=avg_loss,
            avg_trade_currency=avg_trade,
            largest_win_currency=largest_win,
            largest_loss_currency=largest_loss,
            expectancy_currency=avg_trade,
            profit_factor=profit_factor,
            consecutive_wins=consecutive_wins,
            consecutive_losses=consecutive_losses,
            initial_cash_currency=input.initial_cash,
            final_equity_currency=final_equity,
            total_return_pct=total_return_pct,
            max_drawdown_pct=max_dd_pct,
            max_drawdown_currency=max_dd_currency,
            max_drawdown_duration=max_dd_duration,
            avg_drawdown_pct=avg_dd_pct,
            avg_drawdown_duration=avg_dd_duration,
            cagr_pct=cagr_pct,
            annualized_return_pct=annualized_return_pct,
            annualized_volatility_pct=annualized_vol_pct,
            sharpe_ratio=sharpe_ratio,
            sharpe_ratio_trades=sharpe_trades,
            sortino_ratio=sortino_ratio,
            calmar_ratio=calmar_ratio,
            sqn=sqn,
            kelly_criterion=kelly_criterion,
            best_trade_pct=best_trade_pct,
            worst_trade_pct=worst_trade_pct,
            exposure_time_pct=exposure_time_pct,
        )

    def __init__(self):
        """Initialize statistics engine"""
        self.trades: List[Trade] = []
        self.trade_counter: int = 0
        self._trade_stats: Optional[TradeStats] = None
        self._session_stats: Dict[str, List[SessionStats]] = defaultdict(list)
        self._dirty_stats: bool = False
    
    def record_trade(
        self,
        symbol: str,
        side: TradeType,
        entry_price: Decimal,
        exit_price: Decimal,
        quantity: Decimal,
        entry_time: datetime,
        exit_time: datetime,
        gross_pnl: Decimal,
        commission: Decimal,
        exit_reason: str = ""
    ) -> Trade:
        """
        Record a completed trade.
        
        Args:
            symbol: Trading symbol
            side: Long or short
            entry_price: Average entry price
            exit_price: Average exit price
            quantity: Trade size
            entry_time: When position was opened
            exit_time: When position was closed
            gross_pnl: P&L before commissions
            commission: Total commissions paid
            exit_reason: Why the trade exited
        
        Returns:
            The recorded Trade object
        """
        self.trade_counter += 1
        trade = Trade(
            trade_id=f"T{self.trade_counter:06d}",
            symbol=symbol,
            side=side,
            entry_price=entry_price,
            exit_price=exit_price,
            quantity=quantity,
            entry_time=entry_time,
            exit_time=exit_time,
            gross_pnl=gross_pnl,
            commission=commission,
            net_pnl=gross_pnl - commission,
            exit_reason=exit_reason
        )
        
        self.trades.append(trade)
        self._dirty_stats = True
        
        # Update session stats
        self._update_session_stats(trade)
        
        return trade
    
    def _update_session_stats(self, trade: Trade) -> None:
        """Update session statistics with new trade"""
        # Group by day
        day_key = trade.exit_time.date().isoformat()
        
        # Find or create session for this day
        sessions = self._session_stats['day']
        session = None
        for s in sessions:
            if s.period_start.date() == trade.exit_time.date():
                session = s
                break
        
        if not session:
            session = SessionStats(
                period_start=datetime.combine(trade.exit_time.date(), datetime.min.time()),
                period_end=datetime.combine(trade.exit_time.date(), datetime.max.time()),
                period_type='day'
            )
            sessions.append(session)
        
        # Update session
        session.trades += 1
        session.net_pnl += trade.net_pnl
        session.gross_pnl += trade.gross_pnl
        session.commission += trade.commission
        
        if session.trades > 0:
            session.avg_trade_pnl = session.net_pnl / Decimal(session.trades)
        
        if session.best_trade is None or trade.net_pnl > session.best_trade.net_pnl:
            session.best_trade = trade
        
        if session.worst_trade is None or trade.net_pnl < session.worst_trade.net_pnl:
            session.worst_trade = trade
        
        # Calculate win rate for session
        winning = sum(1 for t in self.trades if t.exit_time.date() == trade.exit_time.date() and t.is_winner)
        session.win_rate = Decimal(winning) / Decimal(session.trades) * Decimal("100")
    
    def get_trade_stats(self) -> TradeStats:
        """
        Get aggregate trade statistics.
        
        Returns:
            TradeStats object with all metrics
        """
        if self._dirty_stats or self._trade_stats is None:
            self._trade_stats = TradeStats().calculate(self.trades)
            self._dirty_stats = False
        
        return self._trade_stats
    
    def get_session_stats(
        self,
        period_type: str = 'day',
        start_date: Optional[date] = None,
        end_date: Optional[date] = None
    ) -> List[SessionStats]:
        """
        Get session statistics for a period type.
        
        Args:
            period_type: 'hour', 'day', 'week', 'month'
            start_date: Filter by start date (optional)
            end_date: Filter by end date (optional)
        
        Returns:
            List of SessionStats objects
        """
        sessions = self._session_stats.get(period_type, [])
        
        if start_date:
            sessions = [s for s in sessions if s.period_start.date() >= start_date]
        
        if end_date:
            sessions = [s for s in sessions if s.period_start.date() <= end_date]
        
        return sessions
    
    def get_trades(
        self,
        symbol: Optional[str] = None,
        side: Optional[TradeType] = None,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
        is_winner: Optional[bool] = None
    ) -> List[Trade]:
        """
        Get filtered list of trades.
        
        Args:
            symbol: Filter by symbol
            side: Filter by side (long/short)
            start_date: Filter by start date
            end_date: Filter by end date
            is_winner: Filter by winner/loser
        
        Returns:
            List of matching Trade objects
        """
        trades = self.trades
        
        if symbol:
            trades = [t for t in trades if t.symbol == symbol]
        
        if side:
            trades = [t for t in trades if t.side == side]
        
        if start_date:
            trades = [t for t in trades if t.exit_time.date() >= start_date]
        
        if end_date:
            trades = [t for t in trades if t.exit_time.date() <= end_date]
        
        if is_winner is not None:
            if is_winner:
                trades = [t for t in trades if t.is_winner]
            else:
                trades = [t for t in trades if not t.is_winner]
        
        return trades
    
    def generate_report(self, format: str = 'markdown') -> str:
        """
        Generate performance report.
        
        Args:
            format: 'markdown' or 'json'
        
        Returns:
            Report as string
        """
        if format == 'markdown':
            return self._generate_markdown_report()
        elif format == 'json':
            return self._generate_json_report()
        else:
            raise ValueError(f"Unknown format: {format}")
    
    def _generate_markdown_report(self) -> str:
        """Generate Markdown report"""
        stats = self.get_trade_stats()
        
        report = """# Trading Performance Report

## Summary Statistics

| Metric | Value |
|--------|-------|
| Total Trades | {total_trades} |
| Winning Trades | {winning} ({win_rate}%) |
| Losing Trades | {losing} |
| Net P&L | ${net_pnl} |
| Gross P&L | ${gross_pnl} |
| Total Commissions | ${commission} |
| Profit Factor | {profit_factor} |
| Average Trade | ${avg_trade} |

## Win/Loss Analysis

| Metric | Value |
|--------|-------|
| Win Rate | {win_rate}% |
| Average Win | ${avg_win} |
| Average Loss | ${avg_loss} |
| Win/Loss Ratio | {wl_ratio} |
| Largest Win | ${largest_win} |
| Largest Loss | ${largest_loss} |

## Streaks

| Metric | Value |
|--------|-------|
| Max Consecutive Wins | {consec_wins} |
| Max Consecutive Losses | {consec_losses} |

## Session Performance

{session_table}

---
*Generated at {timestamp}*
""".format(
            total_trades=stats.total_trades,
            winning=stats.winning_trades,
            losing=stats.losing_trades,
            win_rate=str(stats.win_rate.quantize(Decimal("0.01"))),
            net_pnl=str(stats.total_net_pnl.quantize(Decimal("0.01"))),
            gross_pnl=str(stats.total_gross_pnl.quantize(Decimal("0.01"))),
            commission=str(stats.total_commission.quantize(Decimal("0.01"))),
            profit_factor=str(stats.profit_factor.quantize(Decimal("0.01"))),
            avg_trade=str(stats.avg_trade_pnl.quantize(Decimal("0.01"))),
            avg_win=str(stats.avg_win.quantize(Decimal("0.01"))),
            avg_loss=str(stats.avg_loss.quantize(Decimal("0.01"))),
            wl_ratio=str(stats.profit_factor.quantize(Decimal("0.01"))),
            largest_win=str(stats.largest_win.quantize(Decimal("0.01"))),
            largest_loss=str(stats.largest_loss.quantize(Decimal("0.01"))),
            consec_wins=stats.consecutive_wins,
            consec_losses=stats.consecutive_losses,
            session_table=self._format_session_table(),
            timestamp=datetime.now().isoformat()
        )
        
        return report
    
    def _generate_json_report(self) -> str:
        """Generate JSON report"""
        report = {
            'trade_stats': self.get_trade_stats().to_dict(),
            'session_stats': [s.to_dict() for s in self.get_session_stats('day')],
            'trades': [t.to_dict() for t in self.trades],
            'generated_at': datetime.now().isoformat()
        }
        
        return json.dumps(report, indent=2)
    
    def _format_session_table(self) -> str:
        """Format session stats as Markdown table"""
        sessions = self.get_session_stats('day')[-10:]  # Last 10 days
        
        if not sessions:
            return "*No sessions recorded*"
        
        lines = ["| Date | Trades | Net P&L | Win Rate |",
                 "|------|--------|---------|----------|"]
        
        for session in sessions:
            lines.append(
                f"| {session.period_start.date()} | {session.trades} | "
                f"${session.net_pnl.quantize(Decimal('0.01'))} | "
                f"{session.win_rate.quantize(Decimal('0.01'))}% |"
            )
        
        return "\n".join(lines)
    
    def export_trades(self, filepath: str) -> None:
        """
        Export all trades to CSV file.
        
        Args:
            filepath: Path to output file
        """
        import csv
        
        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'trade_id', 'symbol', 'side', 'entry_price', 'exit_price',
                'quantity', 'entry_time', 'exit_time', 'gross_pnl',
                'commission', 'net_pnl', 'exit_reason', 'pnl_percent'
            ])
            
            for trade in self.trades:
                writer.writerow([
                    trade.trade_id,
                    trade.symbol,
                    trade.side.value,
                    str(trade.entry_price),
                    str(trade.exit_price),
                    str(trade.quantity),
                    trade.entry_time.isoformat(),
                    trade.exit_time.isoformat(),
                    str(trade.gross_pnl),
                    str(trade.commission),
                    str(trade.net_pnl),
                    trade.exit_reason,
                    str(trade.pnl_percent)
                ])
    
    def reset(self) -> None:
        """Reset all statistics"""
        self.trades.clear()
        self.trade_counter = 0
        self._trade_stats = None
        self._session_stats.clear()
        self._dirty_stats = False


__all__ = [
    'TradeType',
    'Trade',
    'TradeStats',
    'SessionStats',
    'StatisticsEngine'
]