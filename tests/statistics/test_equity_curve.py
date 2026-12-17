"""Tests for engine/statistics/equity_curve.py's build_equity_curve()."""
from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal

from engine.execution.models import Candle, CandleTimeframe
from engine.instruments import AssetType, InstrumentSpec, PnLCalculator, Side
from engine.statistics.equity_curve import build_equity_curve
from engine.statistics.models import TradeResult

WIN = InstrumentSpec(
    symbol="WIN", asset_type=AssetType.FUTURES,
    point_value=Decimal("0.20"), tick_size=Decimal("5"),
)


def _candle(ts: datetime, close: Decimal, symbol: str = "WIN") -> Candle:
    return Candle(
        symbol=symbol, timeframe=CandleTimeframe.M1, timestamp=ts,
        open=close, high=close, low=close, close=close, volume=Decimal("100"),
    )


def _candles(start: datetime, closes) -> list:
    return [_candle(start + timedelta(minutes=i), Decimal(c)) for i, c in enumerate(closes)]


class TestBuildEquityCurve:
    def test_flat_no_trades(self):
        calc = PnLCalculator(WIN)
        candles = _candles(datetime(2026, 1, 1, 9, 0), [100, 101, 102])
        curve = build_equity_curve([], candles, Decimal("50000"), calc)
        assert len(curve.points) == 3
        for p in curve.points:
            assert p.equity_currency == Decimal("50000")
            assert p.has_open_position is False
            assert p.unrealized_pnl_currency == Decimal("0")

    def test_realized_trade_updates_equity_after_close(self):
        calc = PnLCalculator(WIN)
        t0 = datetime(2026, 1, 1, 9, 0)
        candles = _candles(t0, [100000, 100000, 100500, 100500])
        trade = TradeResult(
            symbol="WIN", side=Side.LONG, quantity=Decimal("1"),
            entry_price=Decimal("100000"), entry_time=t0,
            exit_price=Decimal("100500"), exit_time=t0 + timedelta(minutes=2),
            pnl_points=Decimal("500"), pnl_currency=Decimal("100.00"),
        )
        curve = build_equity_curve([trade], candles, Decimal("50000"), calc)
        # before close: equity reflects unrealized mark-to-market
        assert curve.points[0].has_open_position is True
        assert curve.points[0].unrealized_pnl_currency == Decimal("0")  # same price as entry
        # after close: realized, no longer open
        assert curve.points[2].has_open_position is False
        assert curve.points[2].realized_pnl_currency == Decimal("100.00")
        assert curve.points[2].equity_currency == Decimal("50100.00")
        assert curve.points[3].equity_currency == Decimal("50100.00")

    def test_unrealized_marks_to_market_between_entry_and_exit(self):
        calc = PnLCalculator(WIN)
        t0 = datetime(2026, 1, 1, 9, 0)
        candles = _candles(t0, [100000, 100500, 100000])  # spike up then back down
        trade = TradeResult(
            symbol="WIN", side=Side.LONG, quantity=Decimal("1"),
            entry_price=Decimal("100000"), entry_time=t0,
            exit_price=Decimal("100000"), exit_time=t0 + timedelta(minutes=2),
            pnl_points=Decimal("0"), pnl_currency=Decimal("0.00"),
        )
        curve = build_equity_curve([trade], candles, Decimal("50000"), calc)
        # at bar 1 (close=100500), unrealized should reflect the +500 point spike
        assert curve.points[1].unrealized_pnl_currency == Decimal("100.00")
        assert curve.points[1].equity_currency == Decimal("50100.00")
        # by bar 2 the trade has closed flat - the spike must not linger in equity
        assert curve.points[2].equity_currency == Decimal("50000.00")

    def test_still_open_trade_at_end_stays_marked_to_market(self):
        calc = PnLCalculator(WIN)
        t0 = datetime(2026, 1, 1, 9, 0)
        candles = _candles(t0, [100000, 100200])
        trade = TradeResult(
            symbol="WIN", side=Side.SHORT, quantity=Decimal("1"),
            entry_price=Decimal("100000"), entry_time=t0,
            pnl_points=Decimal("0"), pnl_currency=Decimal("0"),
        )
        curve = build_equity_curve([trade], candles, Decimal("50000"), calc)
        assert curve.points[-1].has_open_position is True
        # short, price rose 200 points -> -200 points unrealized -> -R$40
        assert curve.points[-1].unrealized_pnl_currency == Decimal("-40.00")

    def test_multiple_concurrent_positions_sum_unrealized_pnl(self):
        """Pyramiding/grid strategies (e.g. NTSL BuyLimit issued in a
        loop) genuinely hold more than one open trade at once - this
        is real broker behavior, not a data-integrity bug (found via a
        real user grid strategy backtest that used to hit "overlapping
        positions aren't supported" the moment more than one grid
        level filled - the development history, Rodada 38).
        Unrealized P&L while both are open must be the SUM across
        every active trade, and each realizes independently at its
        own exit_time."""
        calc = PnLCalculator(WIN)
        t0 = datetime(2026, 1, 1, 9, 0)
        candles = _candles(t0, [100000, 100100, 100200, 100300])
        trade_a = TradeResult(
            symbol="WIN", side=Side.LONG, quantity=Decimal("1"),
            entry_price=Decimal("100000"), entry_time=t0,
            exit_price=Decimal("100200"), exit_time=t0 + timedelta(minutes=2),
            pnl_points=Decimal("200"), pnl_currency=Decimal("40.00"),
        )
        # trade_b opens one bar later, while trade_a is still open.
        trade_b = TradeResult(
            symbol="WIN", side=Side.LONG, quantity=Decimal("1"),
            entry_price=Decimal("100100"), entry_time=t0 + timedelta(minutes=1),
            exit_price=Decimal("100300"), exit_time=t0 + timedelta(minutes=3),
            pnl_points=Decimal("200"), pnl_currency=Decimal("40.00"),
        )
        curve = build_equity_curve([trade_a, trade_b], candles, Decimal("50000"), calc)
        # bar 1: both open - unrealized = trade_a's 100pts + trade_b's 0pts = R$20
        assert curve.points[1].has_open_position is True
        assert curve.points[1].unrealized_pnl_currency == Decimal("20.00")
        # bar 2: trade_a realizes, trade_b still open (unrealized R$20)
        assert curve.points[2].realized_pnl_currency == Decimal("40.00")
        assert curve.points[2].has_open_position is True
        assert curve.points[2].unrealized_pnl_currency == Decimal("20.00")
        # bar 3: trade_b realizes too - both now closed
        assert curve.points[3].realized_pnl_currency == Decimal("80.00")
        assert curve.points[3].has_open_position is False
        assert curve.points[3].equity_currency == Decimal("50080.00")

    def test_flip_at_same_timestamp_does_not_raise(self):
        """A flip (exit and immediate re-entry in the other direction
        at the EXACT same candle - e.g. NTSL's ReversePosition, or a
        stop/target fill immediately followed by a same-bar re-signal)
        must NOT be treated as an overlap - the two trades never
        actually coexist, they're sequential at the same timestamp.
        Found via a real user backtest that hit exactly this pattern
        (the development history, Rodada 35)."""
        calc = PnLCalculator(WIN)
        t0 = datetime(2026, 1, 1, 9, 0)
        flip_ts = t0 + timedelta(minutes=1)
        candles = _candles(t0, [100000, 100100, 100200])
        trade_a = TradeResult(
            symbol="WIN", side=Side.SHORT, quantity=Decimal("1"),
            entry_price=Decimal("100000"), entry_time=t0,
            exit_price=Decimal("100100"), exit_time=flip_ts,
            pnl_points=Decimal("-100"), pnl_currency=Decimal("-20.00"),
        )
        trade_b = TradeResult(
            symbol="WIN", side=Side.LONG, quantity=Decimal("1"),
            entry_price=Decimal("100100"), entry_time=flip_ts,
            pnl_points=Decimal("0"), pnl_currency=Decimal("0"),
        )
        curve = build_equity_curve([trade_a, trade_b], candles, Decimal("50000"), calc)
        # trade_a realized at the flip candle...
        assert curve.points[1].realized_pnl_currency == Decimal("-20.00")
        # ...and trade_b is already open (not dropped) on that same candle.
        assert curve.points[1].has_open_position is True
        assert curve.points[-1].has_open_position is True
