"""Constantes de posicao de texto do manual (18.10 HorizontalLineCustom):
tpTopLeft, tpTopRight, tpBottomLeft, tpBottomRight.

O manual lista so os nomes; os valores 0..3 sao convencao interna do South Krenak
(o South Krenak nao desenha). Antes desta correcao, um indicador que usasse
``tpTopRight`` nao compilava no South Krenak, embora seja NTSL valido no Profit.
"""
from datetime import datetime, timedelta
from decimal import Decimal

import pytest

from engine.execution.models import Candle, CandleTimeframe
from engine.ntsl import Lexer, Parser, SemanticAnalyzer
from engine.ntsl.runtime import NTSLRuntime, RuntimeConfig


def _run(source: str, n: int) -> NTSLRuntime:
    lexer = Lexer(source)
    tokens = lexer.tokenize()
    ast = Parser(tokens, lexer.diagnostics).parse_program()
    SemanticAnalyzer(lexer.diagnostics).analyze(ast)
    assert not lexer.diagnostics.has_errors(), [str(d) for d in lexer.diagnostics.errors()]
    rt = NTSLRuntime(ast, RuntimeConfig())
    t0 = datetime(2026, 12, 1, 9, 0)
    for i in range(n):
        p = Decimal(100)
        rt.on_bar(Candle(symbol="WIN", timeframe=CandleTimeframe.M15,
                         timestamp=t0 + timedelta(minutes=15 * i),
                         open=p, high=p + 1, low=p - 1, close=p, volume=Decimal(10)))
    return rt


@pytest.mark.parametrize("nome,valor", [("tpTopLeft", 0), ("tpTopRight", 1),
                                        ("tpBottomLeft", 2), ("TPBOTTOMRIGHT", 3)])
def test_constante_compila_e_tem_valor(nome, valor):
    rt = _run(f"var x : Integer; begin x := {nome}; end", 1)
    assert rt.env.lookup("x") == Decimal(valor)


def test_horizontallinecustom_aceita_tptopright():
    rt = _run('begin HorizontalLineCustom(100, clYellow, 1, 0, "t", 8, tpTopRight, 0, 0, 5); end', 1)
    assert rt.bar_index == 0
