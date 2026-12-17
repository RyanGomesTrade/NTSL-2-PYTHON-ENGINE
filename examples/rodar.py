"""Roda uma estrategia .ntsl sobre um CSV de candles e mostra o resultado.

    python examples/rodar.py examples/cruzamento_medias.ntsl tests/equivalence/data/sintetico_1min.csv
    python examples/rodar.py minha.ntsl WIN_exportado_do_profit.csv --simbolo WIN --taxa 0.50
"""
import argparse
import logging
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from engine.backtest import BacktestConfig, BacktestEngine
from engine.csv_converter import convert_profit_csv_text
from engine.execution.models import Candle, CandleTimeframe
from engine.instruments.known_specs import build_known_registry
from engine.strategy.ntsl_strategy import NTSLStrategy

MINUTOS = {1: "M1", 5: "M5", 15: "M15", 30: "M30", 60: "H1", 240: "H4", 1440: "D1"}


def carregar(caminho, simbolo):
    bruto = Path(caminho).read_bytes()
    try:
        texto = bruto.decode("utf-8-sig")
    except UnicodeDecodeError:
        texto = bruto.decode("latin-1")
    if texto.startswith("timestamp,"):
        df = pd.read_csv(caminho, parse_dates=["timestamp"], index_col="timestamp").rename(columns=str.capitalize)
    else:
        df = convert_profit_csv_text(texto, filename=Path(caminho).name).sort_index()
    passo = int(df.index.to_series().diff().median().total_seconds() // 60)
    if passo not in MINUTOS:
        raise SystemExit(f"Tempo grafico de {passo} min nao suportado. Use um destes: {sorted(MINUTOS)}")
    tf = CandleTimeframe[MINUTOS[passo]]
    d = lambda x: Decimal(str(x))
    return tf, [Candle(symbol=simbolo, timeframe=tf, timestamp=t.to_pydatetime(), open=d(l.Open), high=d(l.High),
                       low=d(l.Low), close=d(l.Close), volume=d(l.Volume)) for t, l in df.iterrows()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("estrategia"); p.add_argument("candles")
    p.add_argument("--simbolo", default="WIN", choices=["WIN", "WDO"])
    p.add_argument("--taxa", default="0.50", help="R$ por contrato em cada ponta (entrada e saida)")
    p.add_argument("--capital", default="100000")
    a = p.parse_args()
    logging.disable(logging.WARNING)

    spec = build_known_registry().get(a.simbolo)
    tf, candles = carregar(a.candles, a.simbolo)
    motor = BacktestEngine(
        strategy=NTSLStrategy(ntsl_source=Path(a.estrategia).read_text(encoding="utf-8")),
        config=BacktestConfig(initial_cash=Decimal(a.capital), symbols=[a.simbolo], timeframe=tf.value, instrument_spec=spec,
                              commission_rate=Decimal(a.taxa), warmup_bars=0))
    motor.run(candles)
    operacoes, _curva, r = motor.compute_canonical_result(spec)

    print(f"{len(candles)} candles de {tf.value}, de {candles[0].timestamp} a {candles[-1].timestamp}")
    print(f"Operacoes: {r.total_trades}  |  acerto: {r.win_rate_pct:.1f}%  |  fator de lucro: {r.profit_factor:.2f}")
    print(f"Resultado liquido: R$ {r.total_net_pnl_currency:.2f}  |  taxas: R$ {r.total_commission_currency:.2f}")
    print(f"Maior queda: R$ {r.max_drawdown_currency:.2f}")
    for o in operacoes[:5]:
        print(f"  {o.entry_time:%d/%m %H:%M} {o.side.name:5} {o.quantity} x {o.entry_price} -> {o.exit_price}  R$ {o.pnl_currency:.2f} (sem taxa)")


if __name__ == "__main__":
    main()
