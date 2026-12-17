"""EquityCurveBuilder - the sole source of the capital curve.

No engine builds its own equity curve; every consumer (StatisticsEngine,
the API layer) reads the EquityCurve this module produces. A pure
function, not a stateful class (see the development history's
Rodada 22 critical review, item 8.2) - nothing here needs to persist
between calls.

Deliberately takes `candles` (raw market data, in points - the same
input every engine already receives) alongside `trades`, not trades
alone: without bar-by-bar mark-to-market, an open position's adverse
excursion between entry and exit would never show up in the equity
curve, systematically understating drawdown and mis-stating Sharpe/
Sortino/Calmar. This does NOT reintroduce a dependency on any engine's
internal equity math (e.g. backtesting.py's) - candles are raw market
data every engine already consumes as input, not a derived internal
state of a third-party library.

Supports multiple concurrently-open positions (pyramiding/grid
strategies that scale into several price levels at once - e.g. NTSL's
BuyLimit issued in a loop - genuinely hold more than one open trade
at a time; this is real broker behavior, not a data-integrity bug).
Unrealized P&L at any bar is the sum across every trade still open at
that bar; each trade is realized independently the moment its own
exit_time is reached. A single-position sequence (the common case)
behaves exactly as before, since summing over one open trade is that
trade's own unrealized P&L.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Dict, List, Sequence

from engine.execution.models import Candle
from engine.instruments import PnLCalculator

from .models import EquityCurve, EquityPoint, TradeResult


def build_equity_curve(
    trades: Sequence[TradeResult],
    candles: Sequence[Candle],
    initial_cash: Decimal,
    pnl_calculator: PnLCalculator,
) -> EquityCurve:
    sorted_trades = sorted(trades, key=lambda t: t.entry_time)
    sorted_candles = sorted(candles, key=lambda c: c.timestamp)

    points: List[EquityPoint] = []
    cumulative_realized = Decimal("0")
    next_trade_idx = 0
    active_trades: Dict[int, TradeResult] = {}

    for candle in sorted_candles:
        ts = candle.timestamp

        # Realize any active trade whose own exit_time has been reached
        # BEFORE admitting new entries at this same candle - a flip
        # (exit and immediate re-entry in the other direction, e.g.
        # NTSL's ReversePosition, or a stop/target fill immediately
        # followed by a same-bar re-signal) closes and reopens at the
        # exact same timestamp; realizing first means the reopening
        # trade is never mistaken for still overlapping the one that
        # just closed (confirmed via a real user backtest -
        # the development history, Rodada 35).
        for key in [k for k, t in active_trades.items() if t.is_closed and t.exit_time <= ts]:
            closed = active_trades.pop(key)
            cumulative_realized += closed.pnl_currency - closed.commission_currency

        while next_trade_idx < len(sorted_trades) and sorted_trades[next_trade_idx].entry_time <= ts:
            candidate = sorted_trades[next_trade_idx]
            next_trade_idx += 1
            active_trades[id(candidate)] = candidate

        if active_trades:
            unrealized = sum(
                (
                    pnl_calculator.unrealized_pnl_currency(
                        t.entry_price, candle.close, t.quantity, t.side,
                    )
                    for t in active_trades.values()
                ),
                Decimal("0"),
            )
            has_open = True
        else:
            unrealized = Decimal("0")
            has_open = False

        equity = initial_cash + cumulative_realized + unrealized
        points.append(EquityPoint(
            timestamp=ts,
            equity_currency=equity,
            realized_pnl_currency=cumulative_realized,
            unrealized_pnl_currency=unrealized,
            has_open_position=has_open,
        ))

    symbol = trades[0].symbol if trades else (candles[0].symbol if candles else "")
    return EquityCurve(
        points=tuple(points),
        initial_cash=initial_cash,
        currency=pnl_calculator.spec.currency,
        symbol=symbol,
    )
