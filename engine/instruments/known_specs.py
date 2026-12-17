"""Instrument specs actually confirmed by real evidence.

Every value here must be traceable to a real source - never estimated
or invented. Add a new symbol only alongside the evidence that
justifies its point_value/tick_size, the same way WIN was validated.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Dict

from .registry import InstrumentRegistry
from .spec import AssetType, InstrumentSpec

# point_value: confirmed via checksum against a real Profit Pro trade
# export (resultadodia23/24.csv) - see the development history,
# Rodada 21. The "(%)" columns in that export are mislabeled and
# actually contain raw point differences; the R$ columns divided by
# those point differences gave exactly 0.20 across all 24 real trades.
#
# tick_size: confirmed by checking every Open/High/Low/Close value
# across the full real WIN dataset (data/win_2days.csv, 1125 bars,
# 631 distinct prices) - all are exact multiples of 5, zero exceptions.
WIN = InstrumentSpec(
    symbol="WIN",
    asset_type=AssetType.FUTURES,
    point_value=Decimal("0.20"),
    tick_size=Decimal("5"),
    standard_lot_size=1,
    currency="BRL",
    description="Mini Indice Bovespa (B3) - contrato futuro",
)

# Instrumento sintetico (1 ponto = 1 unidade de moeda), SOMENTE PARA
# TESTES. Nome deliberadamente prefixado com TEST_ para que
# "registry.get('TEST_GENERIC_SPEC')" num backtest real seja
# obviamente estranho de se escrever/ler - ao contrario de um nome
# como "GENERIC", que poderia passar despercebido numa revisao de
# codigo apressada como se fosse um ativo de verdade.
#
# Deliberadamente NAO esta em KNOWN_SPECS/build_known_registry(): a
# garantia real contra uso indevido em producao nao e so o nome
# estranho, e o fato de que o registry que a API usa em producao nem
# sequer o conhece - registry.get("TEST_GENERIC_SPEC") num backtest
# real levantaria InstrumentNotRegisteredError. Testes que precisarem
# dele importam a constante diretamente ou o registram no proprio
# InstrumentRegistry isolado do teste.
TEST_GENERIC_SPEC = InstrumentSpec(
    symbol="TEST_GENERIC_SPEC",
    asset_type=AssetType.OTHER,
    point_value=Decimal("1"),
    tick_size=Decimal("0.01"),
    standard_lot_size=1,
    currency="BRL",
    description="Instrumento sintetico SOMENTE PARA TESTES - 1 ponto = 1 unidade de moeda",
)

# point_value/tick_size: confirmed against B3's own official contract
# specification page (Futuro Mini de Taxa de Cambio de Reais por Dolar
# Comercial - https://www.b3.com.br/pt_br/produtos-e-servicos/negociacao/
# moedas/futuro-mini-de-taxa-de-cambio-de-reais-por-dolar-comercial.htm,
# fetched 2026-08-04): contract size USD 10,000.00, quoted in BRL per
# USD 1,000.00, minimum price movement (tick) BRL 0.50 per USD 1,000.00.
# Deriving from that: 1 full point = BRL 1.00 per USD 1,000.00 of the
# quote = BRL 10.00 per contract (USD 10,000 / USD 1,000); the tick
# itself (0.5 point) is worth BRL 5.00 per contract. Independently
# corroborated by several Brazilian brokerage/education sources (Nova
# Futura, CM Capital, Toro, Genial, C6 Bank) - all state the same
# "cada ponto vale R$10,00, tick minimo de 0,5 ponto (R$5,00)" figures,
# with no discrepancy against the official B3 page found.
#
# Unlike WIN, there is no real Profit Pro trade export for WDO anywhere
# in this repository to checksum against (confirmed by a repo-wide
# search before adding this spec) - the evidence here is the published
# official contract specification itself, not an internal cross-check
# against real trade data. If a real WDO trade export ever becomes
# available, it should be checksummed the same way WIN's was (Rodada 21).
WDO = InstrumentSpec(
    symbol="WDO",
    asset_type=AssetType.FUTURES,
    point_value=Decimal("10.00"),
    tick_size=Decimal("0.5"),
    standard_lot_size=1,
    currency="BRL",
    description="Mini contrato futuro de taxa de cambio de reais por dolar comercial (B3)",
)

KNOWN_SPECS: Dict[str, InstrumentSpec] = {
    WIN.symbol: WIN,
    WDO.symbol: WDO,
}


def build_known_registry() -> InstrumentRegistry:
    """Convenience factory - NOT a global singleton. Callers (the API
    app's startup, or a test) invoke this to get a fresh, independent
    registry seeded with the confirmed specs above."""
    return InstrumentRegistry(dict(KNOWN_SPECS))
