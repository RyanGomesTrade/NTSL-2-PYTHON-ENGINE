"""InstrumentSpec - the financial metadata of one tradeable instrument."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import Enum


class AssetType(Enum):
    FUTURES = "futures"
    EQUITY = "equity"
    FX = "fx"
    INDEX = "index"
    OTHER = "other"


@dataclass(frozen=True)
class InstrumentSpec:
    """Financial specification of a tradeable instrument - the only
    source PnLCalculator (or anything else) is allowed to read a
    point-value/tick-size/lot-size from.

    Immutable (frozen) on purpose: this describes a fact about the
    real contract, not execution state, so it should never be mutated
    mid-backtest.

    point_value: currency units per 1.0 point of price movement, per
    single contract/share (e.g. WIN futures = Decimal("0.20") - R$0.20
    per point per contract, confirmed via checksum against a real
    Profit Pro export in the development history's Rodada 21;
    an equity like PETR4 = Decimal("1.00"), since 1 point of price *is*
    1 unit of currency for a stock).
    """

    symbol: str
    asset_type: AssetType
    point_value: Decimal
    tick_size: Decimal
    standard_lot_size: int = 1
    currency: str = "BRL"
    description: str = ""

    def __post_init__(self) -> None:
        if self.point_value <= 0:
            raise ValueError(
                f"InstrumentSpec({self.symbol!r}): point_value deve ser positivo, recebido {self.point_value!r}"
            )
        if self.tick_size <= 0:
            raise ValueError(
                f"InstrumentSpec({self.symbol!r}): tick_size deve ser positivo, recebido {self.tick_size!r}"
            )
        if self.standard_lot_size <= 0:
            raise ValueError(
                f"InstrumentSpec({self.symbol!r}): standard_lot_size deve ser positivo, "
                f"recebido {self.standard_lot_size!r}"
            )
