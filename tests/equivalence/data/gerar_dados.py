"""Gera os candles de 1 minuto usados nos testes e no exemplo.

Os dados sao SINTETICOS (passeio aleatorio com semente fixa, passo de 5
pontos, pregao das 9:00 as 17:59). Nao sao cotacoes de mercado: servem para
conferir a mecanica do motor, nunca para avaliar uma estrategia.

    python tests/equivalence/data/gerar_dados.py
"""
import random
from datetime import datetime, timedelta
from pathlib import Path

AQUI = Path(__file__).resolve().parent
SEMENTE, DIAS, PASSO = 7, 11, 5


def gerar():
    rng = random.Random(SEMENTE)
    preco, dia, linhas = 130_000, datetime(2030, 1, 7, 9, 0), []
    while len(linhas) < DIAS * 540:
        if dia.weekday() < 5:
            for m in range(540):
                volatilidade = 14 if m < 90 or m > 450 else 8
                caminho = [preco]
                for _ in range(12):
                    caminho.append(caminho[-1] + PASSO * round(rng.gauss(0, volatilidade) / PASSO))
                preco = caminho[-1]
                linhas.append((dia + timedelta(minutes=m), caminho[0], max(caminho), min(caminho), preco, rng.randint(500, 5000)))
        dia += timedelta(days=1)
    return linhas


def gravar(nome, linhas):
    with open(AQUI / nome, "w", encoding="utf-8", newline="\n") as f:
        f.write("timestamp,open,high,low,close,volume\n")
        for t, o, h, l, c, v in linhas:
            f.write(f"{t.isoformat()},{o},{h},{l},{c},{v}\n")


if __name__ == "__main__":
    candles = gerar()
    gravar("sintetico_1min.csv", candles)
    gravar("sintetico_200.csv", candles[:200])
    print(len(candles), "candles", candles[0][0], "->", candles[-1][0])
