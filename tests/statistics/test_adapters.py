"""Tests for engine/statistics/adapters/from_ntsl_runtime.py."""
from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal

from engine.instruments import AssetType, InstrumentSpec, PnLCalculator, Side
from engine.ntsl.runtime import FillEvent
from engine.statistics.adapters.from_ntsl_runtime import from_fill_events

WIN = InstrumentSpec(
    symbol="WIN", asset_type=AssetType.FUTURES,
    point_value=Decimal("0.20"), tick_size=Decimal("5"),
)

T0 = datetime(2026, 1, 1, 9, 0)


def _fill(bar, ts_offset_min, side, qty, price, realized_pnl):
    return FillEvent(
        bar_index=bar, timestamp=T0 + timedelta(minutes=ts_offset_min),
        side=side, quantity=Decimal(str(qty)), price=Decimal(str(price)),
        realized_pnl=Decimal(str(realized_pnl)),
    )


class TestFromFillEvents:
    def test_simple_round_trip(self):
        fills = [
            _fill(0, 0, "buy", 1, 100000, 0),
            _fill(5, 5, "sell", 1, 100500, 500),  # points
        ]
        calc = PnLCalculator(WIN)
        trades = from_fill_events(fills, "WIN", calc)
        assert len(trades) == 1
        t = trades[0]
        assert t.side is Side.LONG
        assert t.entry_price == Decimal("100000")
        assert t.exit_price == Decimal("100500")
        assert t.pnl_points == Decimal("500")
        assert t.pnl_currency == Decimal("100.00")
        assert t.is_closed

    def test_still_open_at_end(self):
        fills = [_fill(0, 0, "sell", 1, 100000, 0)]
        calc = PnLCalculator(WIN)
        trades = from_fill_events(fills, "WIN", calc)
        assert len(trades) == 1
        assert trades[0].side is Side.SHORT
        assert trades[0].is_closed is False
        assert trades[0].exit_price is None

    def test_reversal_produces_two_trades(self):
        """Closing fill's quantity exceeds the existing position - the
        excess opens a new position in the other direction, same as
        tests/equivalence/harness.py's _TradeRecorder."""
        fills = [
            _fill(0, 0, "buy", 1, 100000, 0),
            _fill(1, 1, "sell", 2, 100200, 200),  # closes the long AND opens a short
            _fill(2, 2, "buy", 1, 100100, 100),   # closes the short
        ]
        calc = PnLCalculator(WIN)
        trades = from_fill_events(fills, "WIN", calc)
        assert len(trades) == 2
        assert trades[0].side is Side.LONG
        assert trades[0].pnl_points == Decimal("200")
        assert trades[1].side is Side.SHORT
        assert trades[1].entry_price == Decimal("100200")
        assert trades[1].pnl_points == Decimal("100")

    def test_pyramiding_reaverages_entry_price(self):
        fills = [
            _fill(0, 0, "buy", 1, 100000, 0),
            _fill(1, 1, "buy", 1, 100200, 0),  # same side - adds to position
            _fill(2, 2, "sell", 2, 100300, 400),
        ]
        calc = PnLCalculator(WIN)
        trades = from_fill_events(fills, "WIN", calc)
        assert len(trades) == 1
        assert trades[0].quantity == Decimal("2")
        assert trades[0].entry_price == Decimal("100100")  # (100000+100200)/2
