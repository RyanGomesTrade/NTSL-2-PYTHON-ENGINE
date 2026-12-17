"""Preenchimento de ordens quando a barra e um box Renko.

No Renko a abertura do box seguinte NAO e o preco do momento: num box de
reversao ela fica um box inteiro longe do fechamento do box do sinal (regra
H1: reversao comeca em A -/+ 1 tick). O preco andou continuamente ate la.
Encher a ordem a mercado nessa abertura dava de presente n ticks a toda
entrada a favor da tendencia seguida de reversao (uma estrategia real 6R em WINQ26:
208 de 1.114 entradas 30 pontos melhores, zero dia negativo em 31 pregoes).

Regras no Renko:
- ordem a mercado: fechamento do box em que ela foi enviada;
- limite/stop: o proprio preco da ordem (nao ha "gap" entre boxes).
Com candle de tempo nada muda (proxima abertura / gap real).
"""
from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal

from engine.backtest import BacktestConfig, BacktestEngine
from engine.execution.models import Candle, CandleTimeframe
from engine.instruments.known_specs import build_known_registry
from engine.strategy.ntsl_strategy import NTSLStrategy, NTSLStrategyConfig

T0 = datetime(2026, 7, 1, 10, 0)


def _boxes(pares, tf=CandleTimeframe.RENKO):
    """pares (abertura, fechamento) -> boxes sem sombra, 1 minuto entre eles."""
    out = []
    for i, (o, c) in enumerate(pares):
        o, c = Decimal(o), Decimal(c)
        out.append(Candle(symbol="WIN", timeframe=tf, timestamp=T0 + timedelta(minutes=i),
                          open=o, high=max(o, c), low=min(o, c), close=c, volume=Decimal(10)))
    return out


# 6R: corpo 25, continuacao a +5 do fechamento, reversao a A -/+ 5
SOBE_E_REVERTE = [
    (100000, 100025), (100030, 100055), (100060, 100085),   # 3 boxes de alta
    (100055, 100030),                                       # reversao: abre a A-5 = 100055
    (100025, 100000), (99995, 99970), (99965, 99940),
    (99935, 99910), (99905, 99880), (99875, 99850),
]


def _trades(fonte, candles):
    spec = build_known_registry().get("WIN")
    eng = BacktestEngine(
        strategy=NTSLStrategy(ntsl_source=fonte, config=NTSLStrategyConfig()),
        config=BacktestConfig(initial_cash=Decimal(100000), symbols=["WIN"], instrument_spec=spec,
                              commission_rate=Decimal("0"), warmup_bars=0,
                              margin_requirement=Decimal("0.10"), slippage_ticks=0))
    eng.run(candles)
    trades, _, _ = eng.compute_canonical_result(spec)
    return trades


def test_mercado_no_renko_enche_no_fechamento_do_box_do_sinal():
    # compra no fechamento do 3o box (100085); o box seguinte e reversao e
    # abre em 100055 - a compra NAO pode sair 30 pontos mais barata
    fonte = """
begin
  if (Close = 100085) and not HasPosition then BuyAtMarket(1);
  if (Close = 99880) and HasPosition then ClosePosition;
end;
"""
    t = _trades(fonte, _boxes(SOBE_E_REVERTE))
    assert len(t) == 1
    assert t[0].entry_price == Decimal(100085)
    assert t[0].exit_price == Decimal(99880)


def test_mercado_com_candle_de_tempo_continua_na_proxima_abertura():
    fonte = """
begin
  if (Close = 100085) and not HasPosition then BuyAtMarket(1);
  if (Close = 99880) and HasPosition then ClosePosition;
end;
"""
    t = _trades(fonte, _boxes(SOBE_E_REVERTE, tf=CandleTimeframe.M1))
    assert len(t) == 1
    assert t[0].entry_price == Decimal(100055)


def test_limite_no_renko_enche_no_preco_da_ordem_nao_na_abertura_da_reversao():
    # compra limite em 100070 armada no topo; a reversao abre em 100055
    # (abaixo do limite) - o preco passou por 100070 no caminho
    fonte = """
begin
  if (Close = 100085) and not HasPosition then BuyLimit(100070, 1);
  if (Close = 99880) and HasPosition then ClosePosition;
end;
"""
    t = _trades(fonte, _boxes(SOBE_E_REVERTE))
    assert len(t) == 1
    assert t[0].entry_price == Decimal(100070)


def _com_sombra(tripla):
    """(abertura, fechamento, sombra) -> box com a sombra do lado de tras:
    alta tem minima = sombra; baixa tem maxima = sombra."""
    out = []
    for i, (o, c, s) in enumerate(tripla):
        o, c, s = Decimal(o), Decimal(c), Decimal(s)
        hi, lo = (c, min(s, o)) if c > o else (max(s, o), c)
        out.append(Candle(symbol="WIN", timeframe=CandleTimeframe.RENKO, timestamp=T0 + timedelta(minutes=i),
                          open=o, high=hi, low=lo, close=c, volume=Decimal(10)))
    return out


def test_dentro_do_box_vale_a_ordem_do_caminho_alvo_antes_do_preco_medio():
    """06/11 11:10 numa estrategia real: vendido, o preco caiu 50 (alvo) e so
    depois subiu (preco medio). Box de alta com sombra: a minima veio ANTES
    do fechamento. O alvo tem de sair primeiro, mesmo a estrategia tendo
    mandado o preco medio antes na lista de ordens."""
    fonte = """
begin
  if (Close = 100055) and not HasPosition then SellShortAtMarket(1);
  if IsSold then
  begin
    SellShortLimit(SellPrice + 25, 1);
    BuyToCoverLimit(SellPrice - 50, 1);
  end;
end;
"""
    boxes = _com_sombra([(100000, 100025, 100000), (100030, 100055, 100025),
                         (100060, 100085, 100000),   # caiu a 100000, depois subiu a 100085
                         (100090, 100115, 100085), (100120, 100145, 100115)])
    t = _trades(fonte, boxes)
    assert t[0].entry_price == Decimal(100055)
    assert t[0].exit_price == Decimal(100005)
    assert t[0].quantity == 1


def test_saida_no_mesmo_box_so_vale_no_caminho_DEPOIS_da_entrada():
    """Compra limite em 100010 executada na descida de um box de baixa cuja
    sombra (maxima 100060) veio ANTES. O alvo 100050 so foi tocado antes da
    entrada: nao pode sair no mesmo box - sai no box seguinte que sobe ate la."""
    fonte = """
begin
  if (Close = 100030) and not HasPosition then BuyLimit(100010, 1);
  if IsBought then SellToCoverLimit(100050, 1);
end;
"""
    boxes = _com_sombra([(100000, 100025, 100000), (100030, 100055, 100025),
                         (100025, 100030, 100025),
                         (100025, 100000, 100060),   # subiu a 100060, depois desceu a 100000
                         (100005, 100030, 100000), (100035, 100060, 100030)])
    t = _trades(fonte, boxes)
    assert len(t) == 1
    assert t[0].entry_price == Decimal(100010)
    assert t[0].exit_price == Decimal(100050)
    assert t[0].exit_time == boxes[5].timestamp


def test_stop_no_renko_enche_no_preco_do_stop():
    # comprado no 2o box; stop de venda em 100045. A reversao abre em
    # 100055 e desce ate 100030: o stop sai em 100045, nao na abertura
    fonte = """
begin
  if (Close = 100055) and not HasPosition then BuyAtMarket(1);
  if IsBought then SellToCoverStop(100045, 100045);
end;
"""
    t = _trades(fonte, _boxes(SOBE_E_REVERTE))
    assert len(t) >= 1
    assert t[0].entry_price == Decimal(100055)
    assert t[0].exit_price == Decimal(100045)
