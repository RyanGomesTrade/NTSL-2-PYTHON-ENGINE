"""Para/Ate/DownTo/Faca e o For/To/DownTo/Do em portugues (manual 5.2)."""
from datetime import datetime, timedelta
from decimal import Decimal

import pytest

from engine.backtest import BacktestEngine, BacktestConfig
from engine.execution.models import Candle, CandleTimeframe
from engine.instruments.known_specs import build_known_registry
from engine.strategy.ntsl_strategy import NTSLStrategy


def _candles(n=30):
    t0 = datetime(2026, 1, 5, 9, 0)
    out = []
    for i in range(n):
        p = Decimal(100000 + 5 * i)
        out.append(Candle(symbol="WIN", timeframe=CandleTimeframe.M15, timestamp=t0 + timedelta(minutes=15 * i),
                          open=p, high=p + 10, low=p - 10, close=p, volume=Decimal(100)))
    return out


def _n_trades(src):
    spec = build_known_registry().get("WIN")
    cfg = BacktestConfig(initial_cash=Decimal("100000"), symbols=["WIN"], instrument_spec=spec,
                         commission_rate=Decimal("0"), warmup_bars=0, margin_requirement=Decimal("0.10"))
    eng = BacktestEngine(strategy=NTSLStrategy(ntsl_source=src), config=cfg)
    eng.run(_candles())
    trades, _, _ = eng.compute_canonical_result(spec)
    return len(trades)


@pytest.mark.parametrize("laco", [
    "for i := 1 to 4 do s := s + i;",
    "Para i := 1 ate 4 faca s := s + i;",
    "Para i := 1 até 4 faça s := s + i;",
    "PARA i := 4 DownTo 1 FACA s := s + i;",
    "Para i := 1 ate 4 faca\n  Begin\n    s := s + i;\n  End;",
])
def test_laco_em_portugues(laco):
    # 1+2+3+4 = 10: so abre e fecha o trade se o laco rodou as 4 voltas
    src = f"""
Var
  s : Float;
  i : Inteiro;
Begin
  s := 0;
  {laco}
  Se (CurrentBar = 5) e (s = 10) entao BuyAtMarket(1);
  Se CurrentBar = 10 entao ClosePosition;
End;
"""
    assert _n_trades(src) == 1
