# engine/renko/construtor.py
"""Tijolos Renko no padrao do Profit, a partir de candles de 1 minuto.

AS REGRAS (hipotese H1, engine/renko/construtor.py). Tudo em ticks inteiros. Com
`n` ticks por periodo e o ultimo box de abertura A e fechamento F:

- o box desenhado tem n-1 ticks (a Nelogica: "n x tick - 1 tick"; WIN 5R =
  20 pontos);
- na mesma direcao, o box seguinte nasce quando o preco chega a n ticks
  alem de F, e vai de F+1 tick ate F+n ticks ("o rompimento e o tick
  seguinte");
- a reversao nasce quando o preco chega a n ticks alem de A, no sentido
  contrario, e vai de A-1 tick ate A-n ticks (2n-1 ticks a partir de F, "o
  dobro").
- SOMBRA (padrao, VERSAO 2): o box de alta tem minima = a menor cotacao
  desde o fechamento do box anterior (ela veio ANTES do fechamento) e
  maxima = o fechamento; o de baixa e o espelho. Calibrado em 16/11/2026
  contra os topos/fundos reais de uma estrategia (exports do Profit, WINZ26):
  com sombra o South Krenak reproduz 60-66% dos niveis exatos, sem sombra 12-16%
  - o Renko do Profit tem sombra. `sombra=False` da o corpo puro (VERSAO 1).
- antes do primeiro box a referencia e a abertura do primeiro minuto, e o
  primeiro box nasce n ticks acima ou abaixo dela.

O QUE 1 MINUTO NAO CONTA. O Profit monta o Renko negocio a negocio; aqui so
existem Open/High/Low/Close de cada minuto. O caminho dentro do minuto e uma
suposicao (`caminho`):

- "cor": candle de alta faz O -> L -> H -> C; de baixa, O -> H -> L -> C;
- "extremo_proximo": O -> extremo mais perto da abertura -> o outro -> C;
- "sorteio": cada minuto sorteia uma das duas ordens, com `semente` - uma
  trajetoria plausivel e reproduzivel. Rodar varias sementes da a FAIXA de
  resultados que o dado de 1 minuto admite; minuto
  nao ambiguo da o mesmo box em qualquer sorteio.

Um minuto e AMBIGUO quando as duas ordens possiveis dos extremos
(O -> L -> H -> C e O -> H -> L -> C) dao boxes diferentes (com sombra, a
sombra conta): a ordem real decide o resultado. Todo box nascido nele sai
com `ambiguo=True`, e quem usa os boxes sabe quanto da serie e suposicao.
(Ate a VERSAO 1 so se olhavam os gatilhos do inicio do minuto, o que
deixava de fora ~9 de cada 10 minutos ambiguos: um box nascido no meio do
minuto arma gatilhos novos que o outro extremo pode disparar.)

HORARIO E VOLUME. O box leva o horario do minuto em que nasceu; o k-esimo box
do mesmo minuto leva +k milissegundos, para o indice ser crescente e unico
(`Time` do NTSL, em HHMM, nao ve a diferenca). O volume e o acumulado desde o
box anterior, dividido igualmente entre os boxes do minuto.

Mudou alguma regra? Suba `VERSAO`: ela vai para o config da simulacao e e
o que diz com qual construtor uma run Renko foi feita.
"""
from __future__ import annotations

import random
from typing import List, Optional, Tuple

import pandas as pd

VERSAO = "2"
CAMINHOS = ("cor", "extremo_proximo", "sorteio")
COLUNAS = ["Open", "High", "Low", "Close", "Volume", "direcao", "ambiguo", "minuto"]

_TOLERANCIA_TICK = 1e-6


def _em_ticks(valor: float, tick: float, onde) -> int:
    q = valor / tick
    inteiro = round(q)
    if abs(q - inteiro) > _TOLERANCIA_TICK:
        raise ValueError(
            "preco %s em %s nao e multiplo do tick %s - Renko em ticks exige "
            "precos na grade do ativo" % (valor, onde, tick))
    return int(inteiro)


def _conferir_1min(indice: pd.DatetimeIndex) -> None:
    if len(indice) < 2:
        return
    passos = indice.to_series().diff().dropna()
    no_pregao = passos[passos < pd.Timedelta(hours=1)]
    if len(no_pregao) and no_pregao.median() != pd.Timedelta(minutes=1):
        raise ValueError(
            "Renko precisa de candles de 1 minuto; estes tem passo mediano de "
            "%s. Com candles maiores a ordem dos boxes dentro de cada candle "
            "fica desconhecida" % no_pregao.median())


def _caminho(o: int, h: int, l: int, c: int, modo: str,
             sorteio: Optional["random.Random"] = None) -> Tuple[int, ...]:
    if modo == "cor":
        return (o, l, h, c) if c >= o else (o, h, l, c)
    if modo == "sorteio":
        return (o, l, h, c) if sorteio.random() < 0.5 else (o, h, l, c)
    # extremo_proximo; empate vai para a maxima
    return (o, h, l, c) if (h - o) <= (o - l) else (o, l, h, c)


class _Estado:
    """O ultimo box (em ticks), os dois gatilhos que ele arma e os extremos
    atingidos desde o fechamento dele (a sombra do proximo box)."""

    def __init__(self, n: int, referencia: int):
        self.n = n
        self.abertura: Optional[int] = None
        self.fechamento = referencia      # antes do 1o box: a referencia
        self.direcao = 0
        self.minimo = referencia
        self.maximo = referencia

    def copia(self) -> "_Estado":
        e = _Estado(self.n, self.fechamento)
        e.abertura, e.direcao = self.abertura, self.direcao
        e.minimo, e.maximo = self.minimo, self.maximo
        return e

    def gatilhos(self) -> Tuple[int, int]:
        n = self.n
        if self.direcao == 0:
            return self.fechamento + n, self.fechamento - n
        if self.direcao > 0:
            return self.fechamento + n, self.abertura - n
        return self.abertura + n, self.fechamento - n

    def avancar(self, preco: int) -> List[Tuple[int, int, int, int, int]]:
        """Boxes (abertura, fechamento, direcao, maxima, minima) que o preco
        `preco` fecha, vindo do preco anterior em linha reta. Maxima/minima
        com sombra; quem nao quer sombra usa so abertura/fechamento."""
        boxes = []
        while True:
            alta, baixa = self.gatilhos()
            if preco >= alta:
                if self.direcao < 0:
                    base = self.abertura          # reversao: alem da abertura
                else:
                    base = self.fechamento        # continuacao (ou 1o box)
                ab, fe, d = base + 1, base + self.n, 1
                novo = (ab, fe, d, fe, min(self.minimo, ab))
            elif preco <= baixa:
                if self.direcao > 0:
                    base = self.abertura
                else:
                    base = self.fechamento
                ab, fe, d = base - 1, base - self.n, -1
                novo = (ab, fe, d, max(self.maximo, ab), fe)
            else:
                self.minimo = min(self.minimo, preco)
                self.maximo = max(self.maximo, preco)
                return boxes
            self.abertura, self.fechamento, self.direcao = ab, fe, d
            self.minimo = self.maximo = fe
            boxes.append(novo)


def _percorrer(estado: "_Estado", pontos) -> list:
    out: list = []
    for preco in pontos:
        out.extend(estado.avancar(preco))
    return out


def construir(df: pd.DataFrame, n: int, tick: float,
              caminho: str = "cor", sombra: bool = True,
              semente: Optional[int] = None,
              ancora: Optional[Tuple[object, float]] = None) -> pd.DataFrame:
    """Boxes Renko `n`R de `df` (candles de 1 minuto, colunas Open/High/Low/
    Close/Volume, indice de datas). Devolve um DataFrame com as colunas de
    `COLUNAS`, indice crescente e unico. `sombra=False`: High/Low = corpo.
    `semente`: obrigatoria com caminho="sorteio".

    `ancora` = (minuto, preco): a serie comeca NESSE minuto (que tem de
    estar em `df`) com esse preco de referencia; os minutos anteriores sao
    ignorados. O Renko depende de onde comeca; com a ancora fixa,
    acrescentar historico antes nao muda nenhum box. Sem ancora: o 1o
    minuto de `df` e a abertura dele."""
    n = int(n)
    if n < 1:
        raise ValueError("n deve ser >= 1 (recebido %r)" % (n,))
    if caminho not in CAMINHOS:
        raise ValueError("caminho %r desconhecido; use um de %s" % (caminho, CAMINHOS))
    if caminho == "sorteio" and semente is None:
        raise ValueError("caminho 'sorteio' precisa de semente (a trajetoria tem de se reproduzir)")
    sorteio = random.Random(semente) if caminho == "sorteio" else None
    tick = float(tick)
    if tick <= 0:
        raise ValueError("tick deve ser positivo (recebido %r)" % (tick,))

    vazio = pd.DataFrame(columns=COLUNAS, index=pd.DatetimeIndex([], name="Date"))
    if df is None or len(df) == 0:
        return vazio
    df = df.sort_index()
    _conferir_1min(df.index)

    if ancora is not None:
        minuto, preco = pd.Timestamp(ancora[0]), float(ancora[1])
        if minuto not in df.index:
            raise ValueError("o minuto da ancora %s nao esta nos dados - a serie nao "
                             "pode comecar no lugar combinado" % (minuto,))
        df = df[df.index >= minuto]
        referencia = _em_ticks(preco, tick, "ancora")
    else:
        referencia = _em_ticks(float(df.iloc[0]["Open"]), tick, df.index[0])
    estado = _Estado(n, referencia)
    tem_volume = "Volume" in df.columns

    saida: list = []
    horarios: list = []
    volume_pendente = 0.0
    for ts, linha in zip(df.index, df.itertuples(index=False)):
        o = _em_ticks(float(linha.Open), tick, ts)
        h = _em_ticks(float(linha.High), tick, ts)
        lo = _em_ticks(float(linha.Low), tick, ts)
        c = _em_ticks(float(linha.Close), tick, ts)
        volume_pendente += float(linha.Volume) if tem_volume else 0.0

        # As duas ordens possiveis dos extremos dao o mesmo resultado?
        corte = slice(None) if sombra else slice(0, 3)
        minima_antes = [b[corte] for b in _percorrer(estado.copia(), (o, lo, h, c))]
        maxima_antes = [b[corte] for b in _percorrer(estado.copia(), (o, h, lo, c))]
        ambiguo = minima_antes != maxima_antes

        do_minuto = _percorrer(estado, _caminho(o, h, lo, c, caminho, sorteio))
        if not do_minuto:
            continue

        fatia = volume_pendente / len(do_minuto)
        volume_pendente = 0.0
        for k, (ab, fe, d, mx, mn) in enumerate(do_minuto):
            if not sombra:
                mx, mn = max(ab, fe), min(ab, fe)
            saida.append((ab * tick, mx * tick, mn * tick,
                          fe * tick, fatia, d, ambiguo, ts))
            horarios.append(ts + pd.Timedelta(milliseconds=k))

    if not saida:
        return vazio
    r = pd.DataFrame(saida, columns=COLUNAS,
                     index=pd.DatetimeIndex(horarios, name="Date"))
    r["direcao"] = r["direcao"].astype(int)
    r["ambiguo"] = r["ambiguo"].astype(bool)
    return r
