"""Construtor de tijolos Renko a partir de candles de 1 minuto.

As regras sao a hipotese H1 de engine/renko/construtor.py (Renko do Profit):
com n=3 e tick=5, o box desenhado tem (3-1)*5 = 10 pontos; o box seguinte
na mesma direcao nasce quando o preco anda 15 pontos alem do fechamento, e a
reversao quando anda 15 pontos alem da ABERTURA do box anterior.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from engine.renko import construir, e_renko, ler_n, VERSAO

T0 = pd.Timestamp("2026-07-01 09:00")


def _df(*candles, inicio=T0, passo="1min"):
    """candles: (O, H, L, C) ou (O, H, L, C, V); um por minuto."""
    linhas = [c if len(c) == 5 else (*c, 100) for c in candles]
    idx = pd.date_range(inicio, periods=len(linhas), freq=passo, name="Date")
    return pd.DataFrame(linhas, index=idx,
                        columns=["Open", "High", "Low", "Close", "Volume"],
                        dtype=float)


def _boxes(df, n=3, tick=5, **kw):
    r = construir(df, n=n, tick=tick, **kw)
    return [(int(o), int(c)) for o, c in zip(r.Open, r.Close)], r


# --------------------------------------------------------------------------
# periodicidade
# --------------------------------------------------------------------------

@pytest.mark.parametrize("texto,n", [("11R", 11), ("6r", 6), (" 1R ", 1), ("120R", 120)])
def test_le_a_periodicidade(texto, n):
    assert ler_n(texto) == n
    assert e_renko(texto)


@pytest.mark.parametrize("texto", ["0R", "R", "11min", "-1R", "11RR", "", "1.5R", "15"])
def test_recusa_periodicidade_invalida(texto):
    assert not e_renko(texto)
    with pytest.raises(ValueError):
        ler_n(texto)


# --------------------------------------------------------------------------
# as regras do box
# --------------------------------------------------------------------------

def test_primeiro_box_de_alta_nasce_n_ticks_acima_da_referencia():
    """Referencia = abertura do primeiro minuto (1000). Box [1005, 1015]."""
    boxes, r = _boxes(_df((1000, 1015, 1000, 1015)))
    assert boxes == [(1005, 1015)]
    assert list(r.direcao) == [1]


def test_um_tick_antes_nao_ha_box():
    boxes, _ = _boxes(_df((1000, 1010, 995, 1010)))
    assert boxes == []


def test_continuacao_exige_n_ticks_alem_do_FECHAMENTO():
    df = _df((1000, 1015, 1000, 1015),   # box [1005, 1015]
             (1015, 1025, 1015, 1025),   # 1025 < 1030: nada
             (1025, 1030, 1025, 1030))   # 1030: box [1020, 1030]
    boxes, _ = _boxes(df)
    assert boxes == [(1005, 1015), (1020, 1030)]


def test_reversao_exige_n_ticks_alem_da_ABERTURA():
    """Box de alta [1005, 1015]: a baixa nasce em 1005 - 15 = 990, e o box e
    [1000, 990] - 2n-1 = 5 ticks abaixo do fechamento."""
    quase = _df((1000, 1015, 1000, 1015), (1015, 1015, 995, 995))
    assert _boxes(quase)[0] == [(1005, 1015)]
    df = _df((1000, 1015, 1000, 1015), (1015, 1015, 990, 990))
    boxes, r = _boxes(df)
    assert boxes == [(1005, 1015), (1000, 990)]
    assert list(r.direcao) == [1, -1]


def test_reversao_de_baixa_para_alta_e_o_espelho():
    df = _df((1000, 1000, 985, 985),     # box de baixa [995, 985]
             (985, 1010, 985, 1010))     # alta em 995 + 15 = 1010: [1000, 1010]
    boxes, _ = _boxes(df)
    assert boxes == [(995, 985), (1000, 1010)]


def test_varios_boxes_no_mesmo_minuto_tem_horarios_distintos():
    boxes, r = _boxes(_df((1000, 1045, 1000, 1045, 300)))
    assert boxes == [(1005, 1015), (1020, 1030), (1035, 1045)]
    assert r.index.is_monotonic_increasing and r.index.is_unique
    assert all(t.floor("min") == T0 for t in r.index)
    assert list(r.minuto) == [T0] * 3


def test_gap_de_abertura_gera_os_boxes_do_caminho():
    df = _df((1000, 1015, 1000, 1015),   # [1005, 1015]
             (1060, 1060, 1060, 1060))   # abre 45 acima: 1030, 1045, 1060
    boxes, _ = _boxes(df)
    assert boxes == [(1005, 1015), (1020, 1030), (1035, 1045), (1050, 1060)]


def test_sem_sombra_maxima_e_minima_sao_o_corpo():
    _, r = _boxes(_df((1000, 1045, 990, 1040), (1040, 1050, 980, 990)), sombra=False)
    assert (r.High == r[["Open", "Close"]].max(axis=1)).all()
    assert (r.Low == r[["Open", "Close"]].min(axis=1)).all()


def test_sombra_e_o_extremo_desde_o_fechamento_do_box_anterior():
    """Calibrado contra os topos/fundos reais de uma estrategia (16/11/2026): com
    sombra o South Krenak reproduz 60-66% dos niveis exatos, sem sombra 12-16%.
    Box de alta: a minima e a menor cotacao desde o fechamento do anterior
    (veio ANTES do fechamento); a maxima e o fechamento. Baixa: espelho."""
    df = _df((1000, 1015, 1000, 1015),   # [1005, 1015]
             (1015, 1015, 995, 995),     # desce a 995 (reversao so em 990)
             (995, 1030, 995, 1030))     # sobe: [1020, 1030] com minima 995
    _, r = _boxes(df)
    assert list(zip(r.Open, r.Close)) == [(1005, 1015), (1020, 1030)]
    assert list(r.Low) == [1000, 995]     # 1o box: desde a referencia 1000
    assert list(r.High) == [1015, 1030]


def test_sombra_do_box_de_baixa_e_a_maxima_desde_o_anterior():
    df = _df((1000, 1000, 985, 985),     # [995, 985]
             (985, 995, 985, 995),       # sobe a 995 (reversao so em 1010)
             (995, 995, 970, 970))       # desce: [980, 970] com maxima 995
    _, r = _boxes(df)
    assert list(zip(r.Open, r.Close)) == [(995, 985), (980, 970)]
    assert list(r.High) == [1000, 995]
    assert list(r.Low) == [985, 970]


def test_varios_boxes_no_mesmo_movimento_tem_sombra_de_um_tick():
    # 1000 -> 1045 direto: cada box seguinte toca o fechamento do anterior
    _, r = _boxes(_df((1000, 1045, 1000, 1045)))
    assert list(r.Low) == [1000, 1015, 1030]


def test_n_igual_a_1_e_box_de_corpo_zero():
    boxes, _ = _boxes(_df((1000, 1010, 1000, 1010)), n=1)
    assert boxes == [(1005, 1005), (1010, 1010)]


# --------------------------------------------------------------------------
# o que 1 minuto nao conta: o caminho dentro do minuto
# --------------------------------------------------------------------------

def test_minuto_que_alcanca_os_dois_gatilhos_e_AMBIGUO_e_o_caminho_decide():
    """Depois do box [1005, 1015], o minuto vai a 1030 e a 990: os dois
    gatilhos (1030 e 990) estao dentro dele. Quem veio primeiro, 1 minuto
    nao diz."""
    base = (1000, 1015, 1000, 1015)
    alta = _df(base, (1015, 1030, 990, 1025))     # candle de alta
    baixa = _df(base, (1015, 1030, 990, 1000))    # candle de baixa

    b_alta, r_alta = _boxes(alta, caminho="cor")      # O -> L -> H -> C
    b_baixa, r_baixa = _boxes(baixa, caminho="cor")   # O -> H -> L -> C
    # minima primeiro: 990 reverte, depois 1015 e 1030 voltam a subir
    assert b_alta == [(1005, 1015), (1000, 990), (1005, 1015), (1020, 1030)]
    # maxima primeiro: 1030 continua, depois 1005 reverte e 990 continua
    assert b_baixa == [(1005, 1015), (1020, 1030), (1015, 1005), (1000, 990)]
    assert list(r_alta.ambiguo) == [False, True, True, True]
    assert list(r_baixa.ambiguo) == [False, True, True, True]


def test_ambiguo_tambem_quando_so_um_gatilho_cabe_no_inicio_do_minuto():
    """Box de alta [1005, 1015] (gatilhos 1030 e 990). O minuto vai a 1030 e
    a 995: no inicio so a alta cabe. Mas se a maxima veio primeiro, o box
    [1020, 1030] arma a reversao em 1005 e a minima 995 a dispara; se a
    minima veio primeiro, nada reverte. A ordem decide - e ambiguo."""
    df = _df((1000, 1015, 1000, 1015), (1015, 1030, 995, 1025))
    _, r = _boxes(df)
    assert list(r.ambiguo) == [False] + [True] * (len(r) - 1)


def test_minuto_largo_mas_com_a_mesma_resposta_nas_duas_ordens_nao_e_ambiguo():
    # vai a 1030 e volta so ate 1020: em qualquer ordem, um box [1020, 1030]
    df = _df((1000, 1015, 1000, 1015), (1015, 1030, 1015, 1020))
    _, r = _boxes(df, sombra=False)
    assert list(r.ambiguo) == [False, False]


def test_extremo_proximo_vai_primeiro_ao_extremo_mais_perto_da_abertura():
    base = (1000, 1015, 1000, 1015)
    df = _df(base, (1015, 1030, 990, 1025))       # 1030 esta a 15, 990 a 25
    boxes, _ = _boxes(df, caminho="extremo_proximo")
    assert boxes[1] == (1020, 1030)


def test_sorteio_escolhe_uma_das_duas_ordens_por_minuto_com_semente():
    """caminho="sorteio": cada minuto vai O-L-H-C ou O-H-L-C, sorteado com
    semente. Mesma semente, mesmos boxes; sementes diferentes cobrem as duas
    ordens do minuto ambiguo."""
    base = (1000, 1015, 1000, 1015)
    df = _df(base, (1015, 1030, 990, 1025))
    minima_antes = [(1005, 1015), (1000, 990), (1005, 1015), (1020, 1030)]
    # maxima primeiro: 1030, reverte em 1005 e 990, e o fechamento 1025 sobe de novo
    maxima_antes = [(1005, 1015), (1020, 1030), (1015, 1005), (1000, 990), (1005, 1015)]
    vistos = set()
    for s in range(20):
        b1, _ = _boxes(df, caminho="sorteio", semente=s)
        b2, _ = _boxes(df, caminho="sorteio", semente=s)
        assert b1 == b2
        assert b1 in (minima_antes, maxima_antes)
        vistos.add(tuple(b1))
    assert len(vistos) == 2


def test_sorteio_nao_muda_minuto_que_nao_e_ambiguo():
    # vai a 1030 e volta so ate 1015/1020: nenhuma ordem reverte
    df = _df((1000, 1015, 1000, 1015), (1015, 1030, 1015, 1020))
    cor, r = _boxes(df, caminho="cor")
    assert not r.ambiguo.any()
    for s in range(5):
        assert _boxes(df, caminho="sorteio", semente=s)[0] == cor


def test_sorteio_sem_semente_e_recusado():
    with pytest.raises(ValueError, match="semente"):
        construir(_df((1000, 1015, 1000, 1015)), n=3, tick=5, caminho="sorteio")


def test_ancora_fixa_o_inicio_mesmo_com_historico_anterior():
    """Ancora (minuto, preco): a serie comeca ali, com aquele preco de
    referencia - acrescentar minutos ANTES nao muda nenhum box."""
    depois = _df((1000, 1015, 1000, 1015), (1015, 1030, 1015, 1030), inicio=T0)
    antes = _df((990, 1000, 985, 995), (995, 1005, 990, 1000),
                inicio=T0 - pd.Timedelta(minutes=2))
    tudo = pd.concat([antes, depois])
    ancora = (T0, 1000)
    a, _ = _boxes(depois, ancora=ancora)
    b, _ = _boxes(tudo, ancora=ancora)
    assert a == b == [(1005, 1015), (1020, 1030)]
    sem_ancora, _ = _boxes(tudo)
    assert sem_ancora != a                       # sem ancora, comeca no 1o minuto do df


def test_ancora_que_nao_esta_nos_dados_e_recusada():
    df = _df((1000, 1015, 1000, 1015), inicio=T0)
    with pytest.raises(ValueError, match="ancora"):
        construir(df, n=3, tick=5, ancora=(T0 - pd.Timedelta(minutes=5), 1000))


def test_caminho_desconhecido_e_recusado():
    with pytest.raises(ValueError, match="caminho"):
        construir(_df((1000, 1015, 1000, 1015)), n=3, tick=5, caminho="sei-la")


# --------------------------------------------------------------------------
# volume
# --------------------------------------------------------------------------

def test_volume_acumula_ate_o_box_e_divide_no_mesmo_minuto():
    df = _df((1000, 1010, 1000, 1010, 100),    # sem box
             (1010, 1010, 1005, 1005, 50),     # sem box
             (1005, 1030, 1005, 1030, 60))     # 2 boxes: (100+50+60)/2 cada
    _, r = _boxes(df)
    assert list(r.Volume) == [105.0, 105.0]


# --------------------------------------------------------------------------
# recusas
# --------------------------------------------------------------------------

def test_recusa_candles_que_nao_sao_de_1_minuto():
    df = _df((1000, 1015, 1000, 1015), (1015, 1030, 1015, 1030), passo="15min")
    with pytest.raises(ValueError, match="1 minuto"):
        construir(df, n=3, tick=5)


def test_recusa_preco_fora_do_tick():
    with pytest.raises(ValueError, match="tick"):
        construir(_df((1000, 1017, 1000, 1017)), n=3, tick=5)


def test_recusa_n_menor_que_1():
    with pytest.raises(ValueError):
        construir(_df((1000, 1015, 1000, 1015)), n=0, tick=5)


def test_df_vazio_da_zero_boxes():
    vazio = _df((1000, 1000, 1000, 1000)).iloc[:0]
    assert len(construir(vazio, n=3, tick=5)) == 0


def test_a_versao_do_construtor_e_texto():
    assert isinstance(VERSAO, str) and VERSAO


# --------------------------------------------------------------------------
# serie longa: as invariantes de H1 valem em todo box
# --------------------------------------------------------------------------

def test_invariantes_em_serie_longa_de_11R():
    p = Path(__file__).resolve().parents[1] / "equivalence" / "data" / "sintetico_1min.csv"
    df = pd.read_csv(p, parse_dates=["timestamp"], index_col="timestamp").rename(columns=str.capitalize)
    r = construir(df, n=11, tick=5)

    assert len(r) > 100
    corpo = (r.Close - r.Open) * r.direcao
    assert (corpo == 50).all()                       # (11 - 1) * 5
    o, c, d = r.Open.to_numpy(), r.Close.to_numpy(), r.direcao.to_numpy()
    for i in range(1, len(r)):
        if d[i] == d[i - 1]:
            assert o[i] == c[i - 1] + 5 * d[i]        # continuacao: 1 tick alem
        else:
            assert o[i] == o[i - 1] + 5 * d[i]        # reversao: 1 tick alem da abertura
    assert r.index.is_unique and r.index.is_monotonic_increasing
    assert 0 <= r.ambiguo.mean() < 1
