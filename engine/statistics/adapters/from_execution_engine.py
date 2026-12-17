"""Adapter: ExecutionEngine's Fill stream -> TradeResult.

The only module allowed to know ExecutionEngine's Fill format. Mirrors
the open/close pairing state machine BacktestEngine's own
_track_trades_from_fill() closure (engine/backtest.py) uses - single
position per symbol, opened by the first fill seen for that symbol.
A same-side fill while already positioned merges into the position via
weighted-average entry price (scale-in/pyramiding); an opposite-side
fill closes FIFO-proportionally - a partial close if its quantity is
less than the open position, or a full close + flip into a new
position in the other direction if its quantity exceeds it. Ported
from engine/backtest_v2.py's implementation (Rodada 28) - this adapter
previously reproduced backtest.py's older bug (same-side fills
silently dropped, any opposite-side fill treated as an unconditional
full close) deliberately, per "Rodada 23"'s pre-implementation review;
both closures were fixed together in Rodada 28, see
the development history.

Fill.price is a raw, unconverted instrument price (points, for
point-quoted futures like WIN) - PnLCalculator.realized_pnl_points()/
points_to_currency() is called exactly once per closed trade, here,
nowhere else. Fill.commission, unlike backtesting.py's own commission
figure, is ALREADY in currency (engine/execution/commission.py's
FixedCommission/PerShareCommission/etc. all return a currency amount
directly - confirmed by reading their source) - so commission is NOT
passed through points_to_currency() here, unlike from_backtesting_py.py.
"""
from __future__ import annotations

from decimal import Decimal
from typing import List, Sequence

from engine.execution.fills import Fill
from engine.instruments import PnLCalculator, Side

from ..models import TradeResult


def from_fills(
    fills: Sequence[Fill],
    symbol: str,
    pnl_calculator: PnLCalculator,
) -> List[TradeResult]:
    trades: List[TradeResult] = []
    # {'side', 'entry_price', 'entry_time', 'quantity', 'commission'}
    position: dict | None = None

    for fill in fills:
        if fill.symbol != symbol:
            continue

        fill_side = Side.LONG if fill.side == "buy" else Side.SHORT

        if position is None:
            position = {
                "side": fill_side,
                "entry_price": fill.price,
                "entry_time": fill.timestamp,
                "quantity": fill.quantity,
                "commission": fill.commission,
            }
            continue

        if fill_side == position["side"]:
            new_quantity = position["quantity"] + fill.quantity
            position["entry_price"] = (
                (position["entry_price"] * position["quantity"]) + (fill.price * fill.quantity)
            ) / new_quantity
            position["quantity"] = new_quantity
            position["commission"] += fill.commission
            continue

        close_qty = min(fill.quantity, position["quantity"])
        entry_commission_slice = position["commission"] * (close_qty / position["quantity"])
        exit_commission_slice = fill.commission * (close_qty / fill.quantity)
        commission_currency = entry_commission_slice + exit_commission_slice

        pnl_points = pnl_calculator.realized_pnl_points(
            position["entry_price"], fill.price, close_qty, position["side"],
        )
        trades.append(TradeResult(
            symbol=symbol,
            side=position["side"],
            quantity=close_qty,
            entry_price=position["entry_price"],
            entry_time=position["entry_time"],
            exit_price=fill.price,
            exit_time=fill.timestamp,
            pnl_points=pnl_points,
            pnl_currency=pnl_calculator.points_to_currency(pnl_points),
            commission_currency=commission_currency,
        ))

        remaining_open = position["quantity"] - close_qty
        remaining_fill = fill.quantity - close_qty

        if remaining_open > 0:
            position["quantity"] = remaining_open
            position["commission"] -= entry_commission_slice
        else:
            position = None
            if remaining_fill > 0:
                position = {
                    "side": fill_side,
                    "entry_price": fill.price,
                    "entry_time": fill.timestamp,
                    "quantity": remaining_fill,
                    "commission": fill.commission - exit_commission_slice,
                }

    if position is not None:
        trades.append(TradeResult(
            symbol=symbol,
            side=position["side"],
            quantity=position["quantity"],
            entry_price=position["entry_price"],
            entry_time=position["entry_time"],
            pnl_points=Decimal("0"),
            pnl_currency=Decimal("0"),
            commission_currency=position["commission"],
        ))

    return trades
