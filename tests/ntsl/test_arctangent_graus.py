"""Arctangent() devolve graus (manual 21.2), como Sine() e Cosine()."""
from datetime import datetime, timedelta
from decimal import Decimal

import pytest

from engine.backtest import BacktestEngine, BacktestConfig
from engine.execution.models import Candle, CandleTimeframe
from engine.instruments.known_specs import build_known_registry
from engine.strategy.ntsl_strategy import NTSLStrategy


def _n_trades(src):
    t0 = datetime(2026, 1, 5, 9, 0)
    cs = [Candle(symbol="WIN", timeframe=CandleTimeframe.M15, timestamp=t0 + timedelta(minutes=15 * i),
                 open=Decimal(100000), high=Decimal(100010), low=Decimal(99990), close=Decimal(100000),
                 volume=Decimal(100)) for i in range(20)]
    spec = build_known_registry().get("WIN")
    cfg = BacktestConfig(initial_cash=Decimal("100000"), symbols=["WIN"], instrument_spec=spec,
                         commission_rate=Decimal("0"), warmup_bars=0, margin_requirement=Decimal("0.10"))
    eng = BacktestEngine(strategy=NTSLStrategy(ntsl_source=src), config=cfg)
    eng.run(cs)
    trades, _, _ = eng.compute_canonical_result(spec)
    return len(trades)


@pytest.mark.parametrize("expr,graus", [("Arctangent(1)", 45), ("Arctangent(-1)", -45), ("Arctangent(12)", 85.2363583)])
def test_arctangent_em_graus(expr, graus):
    # so opera se o valor bate com o esperado em graus
    src = f"""
Begin
  if (CurrentBar = 3) and (ABS({expr} - {graus}) < 0.0001) then BuyAtMarket(1);
  if CurrentBar = 8 then ClosePosition;
End.
"""
    assert _n_trades(src) == 1


def test_sine_da_arctangent_fecha_o_circulo():
    src = """
Begin
  if (CurrentBar = 3) and (ABS(Sine(Arctangent(1)) - 0.70710678) < 0.000001) then BuyAtMarket(1);
  if CurrentBar = 8 then ClosePosition;
End.
"""
    assert _n_trades(src) == 1
