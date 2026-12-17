"""Etapa 2: o motor sabe que a barra e um box Renko, e nao um minuto."""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pandas as pd

from engine.backtest import BacktestConfig, BacktestEngine
from engine.execution.models import CandleTimeframe
from engine.instruments.known_specs import build_known_registry
from engine.renko import construir, para_candles
from engine.strategy.ntsl_strategy import NTSLStrategy, NTSLStrategyConfig

RAIZ = Path(__file__).resolve().parents[2]


def _boxes(dias=None):
    df = pd.read_csv(RAIZ / "tests" / "equivalence" / "data" / "sintetico_1min.csv",
                     parse_dates=["timestamp"], index_col="timestamp").rename(columns=str.capitalize)
    if dias:
        df = df[df.index < df.index[0].normalize() + pd.Timedelta(days=dias)]
    return construir(df, n=11, tick=5)


def _rodar(fonte, candles, warmup=0):
    spec = build_known_registry().get("WIN")
    eng = BacktestEngine(
        strategy=NTSLStrategy(ntsl_source=fonte, config=NTSLStrategyConfig()),
        config=BacktestConfig(initial_cash=Decimal(100000), symbols=["WIN"],
                              instrument_spec=spec, commission_rate=Decimal("0.5"),
                              warmup_bars=warmup, margin_requirement=Decimal("0.10")))
    eng.run(candles)
    trades, _eq, _stats = eng.compute_canonical_result(spec)
    return trades


def test_para_candles_marca_o_timeframe_RENKO_e_preserva_o_box():
    boxes = _boxes(dias=2)
    candles = para_candles(boxes, symbol="WIN")
    assert len(candles) == len(boxes)
    assert all(c.timeframe is CandleTimeframe.RENKO for c in candles)
    c0, b0 = candles[0], boxes.iloc[0]
    assert (float(c0.open), float(c0.close)) == (b0.Open, b0.Close)
    assert c0.timestamp == boxes.index[0] and c0.symbol == "WIN"


def test_box_renko_nao_tem_duracao_BarDuration_e_zero():
    """O Renko nao tem duracao fixa. Com candles de 1 min BarDuration e 1 e
    a estrategia nunca compra; com boxes e 0 e ela opera."""
    fonte = ("begin\n"
             "  if (BarDuration = 0) and not IsBought then BuyAtMarket;\n"
             "  if IsBought and (Close < Close[1]) then SellToCoverAtMarket;\n"
             "end;\n")
    boxes = _boxes(dias=2)
    assert len(_rodar(fonte, para_candles(boxes, symbol="WIN"))) > 0

    minutos = para_candles(boxes, symbol="WIN")
    for c in minutos:
        object.__setattr__(c, "timeframe", CandleTimeframe.M1)
    assert len(_rodar(fonte, minutos)) == 0


def test_serie_diaria_sobre_boxes_agrupa_pelo_calendario():
    """CloseD(1) e o fechamento do dia anterior mesmo quando a barra e um
    box: a compra so acontece do segundo dia em diante."""
    fonte = ("begin\n"
             "  if (CloseD(1) > 0) and not IsBought then BuyAtMarket;\n"
             "  if IsBought and (Close < Close[1]) then SellToCoverAtMarket;\n"
             "end;\n")
    boxes = _boxes(dias=3)
    trades = _rodar(fonte, para_candles(boxes, symbol="WIN"))
    primeiro_dia = boxes.index[0].date()
    assert trades
    assert min(t.entry_time.date() for t in trades) > primeiro_dia
