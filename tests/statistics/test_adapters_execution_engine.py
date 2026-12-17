"""Tests for engine/statistics/adapters/from_execution_engine.py.

Covers the scale-in/pyramiding fix (Rodada 28): same-side fills while
already positioned now merge via weighted-average entry price instead
of being silently dropped, and opposite-side fills close
FIFO-proportionally (partial close or full close + flip) instead of
always being treated as an unconditional full close.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal

from engine.execution.fills import Fill
from engine.instruments import AssetType, InstrumentSpec, PnLCalculator, Side
from engine.statistics.adapters.from_execution_engine import from_fills

WIN = InstrumentSpec(
    symbol="WIN", asset_type=AssetType.FUTURES,
    point_value=Decimal("0.20"), tick_size=Decimal("5"),
)

T0 = datetime(2026, 1, 1, 9, 0)


def _fill(ts_offset_min, side, qty, price, commission="0"):
    return Fill(
        symbol="WIN", side=side,
        quantity=Decimal(str(qty)), price=Decimal(str(price)),
        timestamp=T0 + timedelta(minutes=ts_offset_min),
        commission=Decimal(str(commission)),
    )


class TestFromFills:
    def test_simple_round_trip(self):
        fills = [
            _fill(0, "buy", 1, 100000),
            _fill(5, "sell", 1, 100500),
        ]
        calc = PnLCalculator(WIN)
        trades = from_fills(fills, "WIN", calc)
        assert len(trades) == 1
        t = trades[0]
        assert t.side is Side.LONG
        assert t.entry_price == Decimal("100000")
        assert t.exit_price == Decimal("100500")
        assert t.pnl_points == Decimal("500")
        assert t.pnl_currency == Decimal("100.00")

    def test_still_open_at_end(self):
        fills = [_fill(0, "sell", 1, 100000)]
        calc = PnLCalculator(WIN)
        trades = from_fills(fills, "WIN", calc)
        assert len(trades) == 1
        assert trades[0].side is Side.SHORT
        assert trades[0].is_closed is False
        assert trades[0].exit_price is None

    def test_pyramiding_reaverages_entry_price(self):
        """Same-side fill while already positioned - previously silently
        dropped from trade reconstruction, now merges via weighted-average
        entry price."""
        fills = [
            _fill(0, "buy", 1, 100000),
            _fill(1, "buy", 1, 100200),  # same side - adds to position
            _fill(2, "sell", 2, 100300),
        ]
        calc = PnLCalculator(WIN)
        trades = from_fills(fills, "WIN", calc)
        assert len(trades) == 1
        assert trades[0].quantity == Decimal("2")
        assert trades[0].entry_price == Decimal("100100")  # (100000+100200)/2
        assert trades[0].pnl_points == Decimal("400")  # (100300-100100)*2

    def test_partial_close_keeps_remainder_open(self):
        """Closing fill smaller than the open position - previously
        treated as an unconditional full close (mis-recording quantity
        and losing the remainder); now closes only close_qty and keeps
        the rest open."""
        fills = [
            _fill(0, "buy", 3, 100000),
            _fill(1, "sell", 1, 100500),  # partial close: 1 of 3
        ]
        calc = PnLCalculator(WIN)
        trades = from_fills(fills, "WIN", calc)
        assert len(trades) == 2
        closed = trades[0]
        assert closed.quantity == Decimal("1")
        assert closed.pnl_points == Decimal("500")
        assert closed.is_closed
        still_open = trades[1]
        assert still_open.quantity == Decimal("2")
        assert still_open.is_closed is False

    def test_reversal_produces_two_trades(self):
        """Closing fill's quantity exceeds the existing position - the
        excess opens a new position in the other direction (flip)."""
        fills = [
            _fill(0, "buy", 1, 100000),
            _fill(1, "sell", 2, 100200),  # closes the long AND opens a short
            _fill(2, "buy", 1, 100100),   # closes the short
        ]
        calc = PnLCalculator(WIN)
        trades = from_fills(fills, "WIN", calc)
        assert len(trades) == 2
        assert trades[0].side is Side.LONG
        assert trades[0].pnl_points == Decimal("200")
        assert trades[1].side is Side.SHORT
        assert trades[1].entry_price == Decimal("100200")
        assert trades[1].pnl_points == Decimal("100")

    def test_commission_split_proportionally_on_partial_close(self):
        fills = [
            _fill(0, "buy", 2, 100000, commission="10"),
            _fill(1, "sell", 1, 100500, commission="6"),  # closes half
        ]
        calc = PnLCalculator(WIN)
        trades = from_fills(fills, "WIN", calc)
        assert len(trades) == 2
        closed = trades[0]
        # entry slice: 10 * (1/2) = 5; exit slice: 6 * (1/1) = 6
        assert closed.commission_currency == Decimal("11")
        still_open = trades[1]
        assert still_open.commission_currency == Decimal("5")  # 10 - 5
