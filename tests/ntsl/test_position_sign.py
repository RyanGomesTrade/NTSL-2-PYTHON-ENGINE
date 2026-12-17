"""Position() is signed: positive when long, negative when short (manual 14.18)."""
from datetime import datetime, timedelta
from decimal import Decimal

import pytest

from engine.backtest import BacktestEngine, BacktestConfig
from engine.execution.models import Candle, CandleTimeframe
from engine.instruments.known_specs import build_known_registry
from engine.strategy.ntsl_strategy import NTSLStrategy


def _candles(n=40):
    t0 = datetime(2026, 1, 5, 9, 0)
    out = []
    for i in range(n):
        p = Decimal(100000 + 5 * i)
        out.append(Candle(symbol="WIN", timeframe=CandleTimeframe.M15, timestamp=t0 + timedelta(minutes=15 * i),
                          open=p, high=p + 10, low=p - 10, close=p, volume=Decimal(100)))
    return out


def _exits(src):
    spec = build_known_registry().get("WIN")
    cfg = BacktestConfig(initial_cash=Decimal("100000"), symbols=["WIN"], instrument_spec=spec,
                         commission_rate=Decimal("0"), warmup_bars=0, margin_requirement=Decimal("0.10"))
    eng = BacktestEngine(strategy=NTSLStrategy(ntsl_source=src), config=cfg)
    eng.run(_candles())
    trades, _, _ = eng.compute_canonical_result(spec)
    return trades


@pytest.mark.parametrize("abre,teste,fecha_cedo", [
    ("SellShortAtMarket(3)", "Position = 0 - 3", True),
    ("SellShortAtMarket(3)", "Position > 0", False),
    ("BuyAtMarket(3)", "Position = 3", True),
    ("BuyAtMarket(3)", "Position < 0", False),
])
def test_position_sign(abre, teste, fecha_cedo):
    src = f"""
Begin
  if CurrentBar = 5 then {abre};
  if (CurrentBar = 8) and ({teste}) then ClosePosition;
  if CurrentBar = 20 then ClosePosition;
End.
"""
    trades = _exits(src)
    assert len(trades) == 1
    cedo = trades[0].exit_time < datetime(2026, 1, 5, 9, 0) + timedelta(minutes=15 * 15)
    assert cedo is fecha_cedo
