"""Instrument specification and PnL/equity/drawdown conversion.

This package is the single place South Krenak is allowed to convert a raw
price-point figure into a currency figure. It exists because an audit
(the development history's Rodada 21/22 history) found FOUR
independent, redundant reimplementations of `(exit - entry) * qty`
scattered across engine/ntsl/runtime.py, engine/execution/*,
engine/backtest.py/backtest_v2.py, and the third-party `backtesting.py`
library - none of which had any concept of a futures contract's point
value, silently treating 1 index point as R$1.00.

See:
- spec.py       - InstrumentSpec (immutable per-asset financial metadata)
- registry.py   - InstrumentRegistry (explicit lookup, never a silent default)
- known_specs.py - the specs actually confirmed by real evidence so far
- pnl_calculator.py - PnLCalculator (the only place point_value is multiplied)
"""
from .spec import AssetType, InstrumentSpec
from .registry import InstrumentNotRegisteredError, InstrumentRegistry
from .pnl_calculator import DrawdownResult, PnLCalculator, Side

__all__ = [
    "AssetType",
    "InstrumentSpec",
    "InstrumentRegistry",
    "InstrumentNotRegisteredError",
    "PnLCalculator",
    "DrawdownResult",
    "Side",
]
