"""Vetores do NTSL: ``nome : Array[ini..fim] of Tipo``, ``nome[i] := x`` e ``nome[i]``.

O parser ja aceitava a declaracao, mas ``arr[i]`` virava "arr i barras atras"
(historico de variavel) e ``arr[i] := x`` derrubava o runtime com
AttributeError - uma estrategia real
nao rodava por isso.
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


def _abre_se(condicao, var_extra=""):
    """Script que so abre (e fecha) 1 trade se `condicao` for verdadeira no candle 5."""
    return f"""
Var
  arr : Array[1..6] of Float;
  n, i, j : Integer;
  tmp, soma : Float;
  {var_extra}
Begin
  {{CORPO}}
  if (CurrentBar = 5) and ({condicao}) then BuyAtMarket(1);
  if CurrentBar = 10 then ClosePosition;
End;
"""


def test_escreve_e_le_elementos():
    src = _abre_se("(arr[1] = 10) and (arr[2] = 20) and (arr[6] = 60) and (soma = 90)").replace("{CORPO}", """
  n := 0;
  n := n + 1;
  arr[n] := 10;
  arr[2] := 20;
  arr[6] := 60;
  soma := arr[1] + arr[2] + arr[6];
""")
    assert _n_trades(src) == 1


def test_elemento_nao_e_historico_da_variavel():
    # arr[1] e o elemento 1, nunca "arr 1 barra atras"
    src = _abre_se("arr[1] = Close").replace("{CORPO}", "  arr[1] := Close;\n")
    assert _n_trades(src) == 1


def test_elemento_nunca_escrito_vale_zero():
    src = _abre_se("(arr[3] = 0) and (arr[1] = 7)").replace("{CORPO}", "  arr[1] := 7;\n")
    assert _n_trades(src) == 1


def test_ordenacao_por_bolha():
    # mesmo laco de uma estrategia real
    src = _abre_se("(arr[1] = 1) and (arr[2] = 3) and (arr[3] = 5) and (arr[4] = 9)").replace("{CORPO}", """
  n := 0;
  n := n + 1; arr[n] := 9;
  n := n + 1; arr[n] := 3;
  n := n + 1; arr[n] := 5;
  n := n + 1; arr[n] := 1;
  if n > 1 then
    for i := 1 to n - 1 do
      for j := i + 1 to n do
        if arr[j] < arr[i] then
        begin
          tmp := arr[i]; arr[i] := arr[j]; arr[j] := tmp;
        end;
""")
    assert _n_trades(src) == 1


def test_laco_downto_sobre_o_vetor():
    src = _abre_se("soma = 321").replace("{CORPO}", """
  arr[1] := 1; arr[2] := 2; arr[3] := 3;
  soma := 0;
  for i := 3 downto 1 do
    soma := soma * 10 + arr[i];
""")
    assert _n_trades(src) == 1


def test_indice_fora_do_vetor_falha_em_vez_de_inventar_valor():
    src = _abre_se("arr[1] = 0").replace("{CORPO}", "  arr[7] := 1;\n")
    with pytest.raises(Exception, match="fora"):
        _n_trades(src)


def test_atribuir_com_colchete_em_variavel_comum_falha_com_mensagem():
    src = _abre_se("tmp = 0").replace("{CORPO}", "  tmp[1] := 5;\n")
    with pytest.raises(Exception, match="nao e um vetor"):
        _n_trades(src)
