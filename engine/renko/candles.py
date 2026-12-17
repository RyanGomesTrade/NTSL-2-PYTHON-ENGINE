# engine/renko/candles.py
"""Boxes (DataFrame de `construir`) -> Candles do motor, com timeframe RENKO.

Um lugar so para essa conversao: o simulador e os testes usam a mesma, e o motor
recebe o box como qualquer outra barra. `data` leva o que o box tem a mais
(direcao, ambiguo) para quem quiser ler depois.
"""
from __future__ import annotations

from decimal import Decimal
from typing import List, Optional

import pandas as pd

from engine.execution.models import Candle, CandleTimeframe


def para_candles(boxes: pd.DataFrame, symbol: str,
                 n: Optional[int] = None) -> List[Candle]:
    def d(x) -> Decimal:
        return Decimal(str(x))

    candles = []
    for ts, b in zip(boxes.index, boxes.itertuples(index=False)):
        dados = {"renko_direcao": int(b.direcao), "renko_ambiguo": bool(b.ambiguo)}
        if n is not None:
            dados["renko_n"] = int(n)
        candles.append(Candle(
            symbol=symbol, timeframe=CandleTimeframe.RENKO, timestamp=ts,
            open=d(b.Open), high=d(b.High), low=d(b.Low), close=d(b.Close),
            volume=d(b.Volume), data=dados))
    return candles
