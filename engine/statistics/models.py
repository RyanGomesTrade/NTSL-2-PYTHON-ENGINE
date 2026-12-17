"""Canonical, engine-agnostic data models for the statistics pipeline.

Motor -> [adapter] -> TradeResult -> EquityCurveBuilder -> EquityCurve
      -> StatisticsEngine.compute(StatisticsInput) -> StatisticsResult
      -> API/UI

Every model here is frozen (immutable). Each stage of the pipeline
receives an object and returns a NEW one - nothing is ever mutated in
place. None of these types know or care which engine (NTSLRuntime,
ExecutionEngine, BacktestEngine, the backtesting.py adapter, or any
future engine) produced the data - that translation is the
responsibility of a per-engine adapter (engine/statistics/adapters/),
never of these models or of StatisticsEngine/EquityCurveBuilder
themselves. See the development history's Rodada 22 for the
full design rationale.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any, Mapping, Optional, Tuple

from engine.instruments import Side


@dataclass(frozen=True)
class TradeResult:
    """One completed (or still-open) trade, already translated into
    canonical form by an engine-specific adapter. entry_price/
    exit_price are raw quoted prices (points) - NEVER converted to
    currency; pnl_points/pnl_currency are the only PnL figures here,
    both produced by PnLCalculator, never recomputed by any later
    pipeline stage.
    """

    symbol: str
    side: Side
    quantity: Decimal
    entry_price: Decimal
    entry_time: datetime
    pnl_points: Decimal
    pnl_currency: Decimal
    exit_price: Optional[Decimal] = None
    exit_time: Optional[datetime] = None
    commission_currency: Decimal = Decimal("0")
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def is_closed(self) -> bool:
        return self.exit_time is not None

    @property
    def net_pnl_currency(self) -> Decimal:
        """P&L after this trade's own commission. THE figure every
        headline statistic is built from (see StatisticsEngine.compute
        and Rodada 43): gross is only ever reported alongside it, never
        instead of it. Gross is always recoverable as
        `net_pnl_currency + commission_currency`."""
        return self.pnl_currency - self.commission_currency

    @property
    def is_winner(self) -> bool:
        # Net, not gross: a trade that gains 2 points and pays 180
        # points of costs lost money, and calling it a winner is what
        # made win rate / profit factor contradict the reported return
        # (Rodada 43). The legacy Trade dataclass in engine.py has
        # always classified on its own net_pnl - this is now consistent
        # with it.
        return self.net_pnl_currency > Decimal("0")

    @property
    def duration(self) -> Optional[timedelta]:
        if self.exit_time is None:
            return None
        return self.exit_time - self.entry_time


@dataclass(frozen=True)
class EquityPoint:
    """One instant of the equity curve."""

    timestamp: datetime
    equity_currency: Decimal
    realized_pnl_currency: Decimal
    unrealized_pnl_currency: Decimal
    has_open_position: bool


@dataclass(frozen=True)
class EquityCurve:
    """Output of EquityCurveBuilder - the SOLE source of the capital
    curve. No engine builds its own; every consumer reads this one."""

    points: Tuple[EquityPoint, ...]
    initial_cash: Decimal
    currency: str
    symbol: str


@dataclass(frozen=True)
class StatisticsInput:
    """Everything StatisticsEngine.compute() needs, bundled into one
    read-only request object. StatisticsEngine never sees which engine
    produced `trades`/`equity_curve`, and never recomputes PnL or
    prices from anything else - it only consumes what's here."""

    trades: Tuple[TradeResult, ...]
    equity_curve: EquityCurve
    initial_cash: Decimal
    risk_free_rate: Decimal = Decimal("0")
    # None = StatisticsEngine infers this from the equity curve's own
    # point spacing. Set explicitly when the caller knows the real
    # trading calendar (e.g. B3 vs NYSE holidays) and doesn't want it
    # guessed - see the "future evolution" notes in
    # the development history's Rodada 22.
    periods_per_year: Optional[Decimal] = None


@dataclass(frozen=True)
class StatisticsResult:
    """Every metric StatisticsEngine produces from a StatisticsInput.
    Alpha/Beta/Buy & Hold Return are deliberately excluded - they need
    a benchmark price series, a different kind of input entirely, not
    a trade or an equity point (see Rodada 22's critical review)."""

    # counts
    total_trades: int
    winning_trades: int
    losing_trades: int
    breakeven_trades: int
    win_rate_pct: Decimal
    # PnL
    total_net_pnl_currency: Decimal
    total_commission_currency: Decimal
    avg_win_currency: Decimal
    avg_loss_currency: Decimal
    avg_trade_currency: Decimal
    largest_win_currency: Decimal
    largest_loss_currency: Decimal
    expectancy_currency: Decimal
    profit_factor: Decimal
    consecutive_wins: int
    consecutive_losses: int
    # equity / capital
    initial_cash_currency: Decimal
    final_equity_currency: Decimal
    total_return_pct: Decimal
    # drawdown
    max_drawdown_pct: Decimal
    max_drawdown_currency: Decimal
    max_drawdown_duration: Optional[timedelta]
    avg_drawdown_pct: Decimal
    avg_drawdown_duration: Optional[timedelta]
    # annualized risk
    cagr_pct: Optional[Decimal]
    annualized_return_pct: Optional[Decimal]
    annualized_volatility_pct: Optional[Decimal]
    # None (not 0) when the equity curve carries too few CALENDAR-DAILY
    # samples to measure volatility at all - see StatisticsEngine.compute.
    # 0 here would be indistinguishable from a genuinely zero
    # risk-adjusted return, which is how an intraday backtest of two days
    # came to display "Sharpe 0.00" as if it were a measurement.
    sharpe_ratio: Optional[Decimal]
    sharpe_ratio_trades: Decimal
    sortino_ratio: Optional[Decimal]
    calmar_ratio: Decimal
    sqn: Decimal
    kelly_criterion: Decimal
    # per-trade (pure price ratio, no currency)
    best_trade_pct: Decimal
    worst_trade_pct: Decimal
    exposure_time_pct: Decimal
