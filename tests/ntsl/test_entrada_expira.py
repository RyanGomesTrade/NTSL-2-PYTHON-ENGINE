"""Ordem de entrada nao reenviada expira no fim do candle seguinte (manual 10.4).

Preco parado em 100000 ate o candle 11; a partir do 12 sobe para 100500.
Uma BuyStop em 100200 so pode executar a partir do candle 12.
"""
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
        p = Decimal(100000 if i < 12 else 100500)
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


@pytest.mark.parametrize("envio,esperado", [
    # enviada uma vez, 6 candles antes do salto: expira, nunca executa
    ("CurrentBar = 5", 0),
    # enviada no candle 10: vale no 11 (sem salto), expira no fim dele
    ("CurrentBar = 10", 0),
    # enviada no candle 11: vale no 12, que salta - executa
    ("CurrentBar = 11", 1),
    # reenviada toda barra: continua viva ate o salto
    ("(CurrentBar >= 5) and (CurrentBar < 15)", 1),
])
def test_entrada_stop_expira(envio, esperado):
    src = f"""
Begin
  if ({envio}) and not HasPosition then BuyStop(100200);
  if CurrentBar = 20 then ClosePosition;
End.
"""
    assert _n_trades(src) == esperado
