"""Limite diario de ganho/perda - o "Risco" do painel de automacao do Profit.

Uma estrategia real opera com limite de ganho de R$ 500 (1 contrato) ou
R$ 1.000 (2 contratos): ao bater, o Profit zera a posicao e a automacao
para ate o pregao seguinte. Nos dados reais (03, 04 e 06/11/2026) o robo
parou em ~+498 e, no 06/11, a estrategia sem o limite teria perdido uns
R$ 2.000 depois dali - sem o limite o backtest nao reproduz o robo como ele
e operado.

Regra no motor (ExecutionEngine): resultado do dia = realizado no dia +
aberto. Se o candle leva o resultado ao limite, zera no preco em que ele
e atingido e recusa ordens novas ate a data mudar. Se ganho e perda cabem
no mesmo candle, vale a perda (lado conservador).
"""
from datetime import datetime, timedelta
from decimal import Decimal

from engine.backtest import BacktestConfig, BacktestEngine
from engine.execution.models import Candle, CandleTimeframe
from engine.instruments.known_specs import build_known_registry
from engine.strategy.ntsl_strategy import NTSLStrategy

COMPRA_SEMPRE = """
begin
  if not HasPosition then BuyAtMarket(1);
end;
"""


def _dia(dia, passos, inicio=100000):
    """Candles de 15 min; cada passo e a variacao do candle (alta: L=O, H=C)."""
    out, p = [], Decimal(inicio)
    t = datetime(2026, 11, dia, 9, 0)
    for i, d in enumerate(passos):
        o, c = p, p + d
        out.append(Candle(symbol="WIN", timeframe=CandleTimeframe.M15, timestamp=t + timedelta(minutes=15 * i),
                          open=o, high=max(o, c), low=min(o, c), close=c, volume=Decimal(10)))
        p = c
    return out


def _trades(fonte, candles, **limites):
    spec = build_known_registry().get("WIN")
    cfg = BacktestConfig(initial_cash=Decimal("100000"), symbols=["WIN"], instrument_spec=spec,
                         commission_rate=Decimal("0"), warmup_bars=0, margin_requirement=Decimal("0.10"),
                         **limites)
    eng = BacktestEngine(strategy=NTSLStrategy(ntsl_source=fonte), config=cfg)
    eng.run(candles)
    trades, _, _ = eng.compute_canonical_result(spec)
    return trades


def test_limite_de_ganho_zera_no_preco_do_limite_e_para_o_dia():
    # compra a 100010 (abertura do 2o candle); R$ 10 = 50 pontos no WIN
    candles = _dia(16, [10] * 10) + _dia(17, [10] * 4, inicio=100100)
    t = _trades(COMPRA_SEMPRE, candles, limite_ganho_diario=Decimal("10"))
    do_dia = [x for x in t if x.entry_time.day == 16]
    assert len(do_dia) == 1
    assert do_dia[0].entry_price == Decimal(100010)
    assert do_dia[0].exit_price == Decimal(100060)
    assert any(x.entry_time.day == 17 for x in t)       # no dia seguinte volta a operar


def test_limite_de_perda_zera_no_preco_do_limite():
    candles = _dia(16, [-10] * 10) + _dia(17, [-10] * 4, inicio=99900)
    t = _trades(COMPRA_SEMPRE, candles, limite_perda_diaria=Decimal("10"))
    do_dia = [x for x in t if x.entry_time.day == 16]
    assert len(do_dia) == 1
    assert do_dia[0].entry_price == Decimal(99990)
    assert do_dia[0].exit_price == Decimal(99940)
    assert any(x.entry_time.day == 17 for x in t)


def test_ganho_realizado_que_ja_bateu_o_limite_bloqueia_novas_entradas():
    fonte = """
begin
  if not HasPosition then BuyAtMarket(1);
  if IsBought then SellToCoverLimit(BuyPrice + 50, 1);
end;
"""
    candles = _dia(16, [10] * 16)
    sem = _trades(fonte, candles)
    com = _trades(fonte, candles, limite_ganho_diario=Decimal("10"))
    assert len(sem) > 1
    assert len(com) == 1 and com[0].exit_price - com[0].entry_price == 50


def test_sem_limite_nada_muda():
    candles = _dia(16, [10] * 10)
    t = _trades(COMPRA_SEMPRE, candles)
    assert len(t) == 1 and t[0].exit_time == candles[-1].timestamp
