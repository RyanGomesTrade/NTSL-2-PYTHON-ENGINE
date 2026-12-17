"""Partial covers one lot at a time, through BacktestEngine (the path the
backtests).

_cover_position() remembers the cover orders it believes are resting
(_resting_cover_orders) so it does not cancel-and-replace an identical
stop/target every bar (Rodada 63). That memory is only cleared when the
position goes flat or on CancelPendingOrders - a PARTIAL cover leaves the
position open, so the entry for an order that already FILLED survived, and
the next identical call (SellToCoverAtMarket(1) again) was taken for a
re-declaration of a still-resting order and silently dropped. Found by an
independent probe of position-target strategies (delta hedge, gamma scalp):
half of every reduction never happened.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal

from engine.backtest import BacktestConfig, BacktestEngine
from engine.execution.models import Candle, CandleTimeframe
from engine.strategy.ntsl_strategy import NTSLStrategy


def _candles(n: int = 60):
    out = []
    t0 = datetime(2026, 3, 2, 9, 0)
    for i in range(n):
        p = 130000 + 10 * i
        out.append(Candle(
            symbol="WIN", timeframe=CandleTimeframe.M15,
            timestamp=t0 + timedelta(minutes=15 * i),
            open=Decimal(p), high=Decimal(p + 50), low=Decimal(p - 50), close=Decimal(p + 10),
            volume=Decimal(100), trades=10,
        ))
    return out


def _fills(source: str):
    engine = BacktestEngine(
        strategy=NTSLStrategy(ntsl_source=source),
        config=BacktestConfig(initial_cash=Decimal("1000000"), symbols=["WIN"], warmup_bars=2),
    )
    fills = []
    engine._execution_engine.on_fill(
        lambda f: fills.append((f.timestamp, str(f.side).lower(), int(f.quantity))))
    candles = _candles()
    engine.run(candles)
    return fills, candles


def _bar_of(candles, ts):
    return [c.timestamp for c in candles].index(ts)


def test_second_partial_market_cover_of_a_long_fills_on_the_next_bar():
    fills, candles = _fills("""
    begin
      if CurrentBar = 10 then BuyAtMarket(2);
      if CurrentBar = 12 then SellToCoverAtMarket(1);
      if CurrentBar = 14 then SellToCoverAtMarket(1);
    end.
    """)
    sells = [(_bar_of(candles, t), q) for t, s, q in fills if "sell" in s]
    # each cover fills at the open of the bar after it was sent - not at
    # the end of the data
    assert sells == [(sells[0][0], 1), (sells[0][0] + 2, 1)], fills
    assert sells[1][0] < len(candles) - 1, fills


def test_second_partial_market_cover_of_a_short_fills_and_never_flips():
    fills, candles = _fills("""
    begin
      if CurrentBar = 10 then SellShortAtMarket(2);
      if CurrentBar = 12 then BuyToCoverAtMarket(1);
      if CurrentBar = 14 then BuyToCoverAtMarket(1);
    end.
    """)
    buys = [(_bar_of(candles, t), q) for t, s, q in fills if "buy" in s]
    assert buys == [(buys[0][0], 1), (buys[0][0] + 2, 1)], fills
    # only the opening short is a sell: no phantom long closed at the end
    assert [q for t, s, q in fills if "sell" in s] == [2], fills


def test_fixed_target_redeclared_every_bar_still_rests_once():
    """Rodada 63 must survive: an identical target re-sent every bar while
    it is genuinely resting is left alone (one order, one fill)."""
    fills, candles = _fills("""
    begin
      if CurrentBar = 10 then BuyAtMarket(1);
      if IsBought then SellToCoverLimit(130500, 1);
    end.
    """)
    sells = [q for t, s, q in fills if "sell" in s]
    assert sells == [1], fills
