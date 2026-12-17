"""Adapter: NTSLRuntime FillEvent -> TradeResult.

The only module allowed to know NTSLRuntime's fill format. Mirrors
tests/equivalence/harness.py's _TradeRecorder pairing logic (flat ->
position -> flat state machine, handling same-bar reversals where a
closing fill's quantity exceeds the existing position), but produces
canonical TradeResult objects instead of the harness's own Trade
dataclass.

FillEvent.realized_pnl is already in POINTS (NTSLRuntime's internal
APIs never touch currency - see runtime.py's module docstring) -
points_to_currency() is called exactly once per closed trade, here,
nowhere else.
"""
from __future__ import annotations

from decimal import Decimal
from typing import List, Optional, Sequence

from engine.instruments import PnLCalculator, Side
from engine.ntsl.runtime import FillEvent

from ..models import TradeResult


def from_fill_events(
    fills: Sequence[FillEvent],
    symbol: str,
    pnl_calculator: PnLCalculator,
) -> List[TradeResult]:
    trades: List[TradeResult] = []
    side: Optional[Side] = None
    qty = Decimal("0")
    entry_time = None
    entry_price = Decimal("0")
    pnl_points_accum = Decimal("0")

    for fill in fills:
        fill_side = Side.LONG if fill.side == "buy" else Side.SHORT

        if qty == 0:
            side, qty, entry_time, entry_price = fill_side, fill.quantity, fill.timestamp, fill.price
            pnl_points_accum = Decimal("0")
            continue

        if fill_side == side:
            total_qty = qty + fill.quantity
            entry_price = (entry_price * qty + fill.price * fill.quantity) / total_qty
            qty = total_qty
            continue

        closing_qty = min(fill.quantity, qty)
        pnl_points_accum += fill.realized_pnl
        remaining = qty - closing_qty

        if remaining == 0:
            trades.append(_closed_trade(
                symbol, side, qty, entry_price, entry_time,
                fill.price, fill.timestamp, pnl_points_accum, pnl_calculator,
            ))
            side, qty, pnl_points_accum = None, Decimal("0"), Decimal("0")

            leftover = fill.quantity - closing_qty
            if leftover > 0:
                side, qty, entry_time, entry_price = fill_side, leftover, fill.timestamp, fill.price
                pnl_points_accum = Decimal("0")
        else:
            qty = remaining

    if qty > 0 and side is not None:
        trades.append(TradeResult(
            symbol=symbol, side=side, quantity=qty,
            entry_price=entry_price, entry_time=entry_time,
            pnl_points=Decimal("0"), pnl_currency=Decimal("0"),
        ))

    return trades


def _closed_trade(symbol, side, qty, entry_price, entry_time, exit_price, exit_time,
                   pnl_points, pnl_calculator: PnLCalculator) -> TradeResult:
    return TradeResult(
        symbol=symbol, side=side, quantity=qty,
        entry_price=entry_price, entry_time=entry_time,
        exit_price=exit_price, exit_time=exit_time,
        pnl_points=pnl_points,
        pnl_currency=pnl_calculator.points_to_currency(pnl_points),
    )
