# engine/renko/periodicidade.py
"""Periodicidade Renko no formato do Profit: `nR`, com n em ticks (11R, 6R)."""
from __future__ import annotations

import re

_NR = re.compile(r"^\s*([1-9][0-9]*)\s*[rR]\s*$")


def e_renko(texto) -> bool:
    """True para `11R`, `6r`, ` 1R `; False para `15min`, `0R`, `R`."""
    return isinstance(texto, str) and bool(_NR.match(texto))


def pede_renko(texto) -> bool:
    """Termina em R: e pedido de Renko, valido ou nao. Quem recebe o pedido
    usa esta, e nao `e_renko`, para que `0R` falhe em `ler_n` em vez de
    virar "timeframe comum" e rodar em minutos."""
    return isinstance(texto, str) and texto.strip()[-1:] in ("R", "r")


def ler_n(texto) -> int:
    """`"11R"` -> 11. Levanta ValueError para qualquer outra coisa."""
    m = _NR.match(texto) if isinstance(texto, str) else None
    if not m:
        raise ValueError(
            "periodicidade Renko invalida: %r - use o formato do Profit, "
            "n seguido de R, com n >= 1 (ex: 11R)" % (texto,))
    return int(m.group(1))


def rotulo(n: int) -> str:
    """11 -> `"11R"`, o texto que vai para o campo timeframe da run."""
    return "%dR" % int(n)
