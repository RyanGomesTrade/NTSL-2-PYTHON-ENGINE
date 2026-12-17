"""InstrumentRegistry - explicit symbol -> InstrumentSpec lookup.

Deliberately NOT a module-level singleton. An application (or a test)
constructs its own instance, seeds it with whatever specs it needs,
and resolves a symbol to a spec exactly once, at the boundary where a
request/config first names a symbol (see engine/instruments/__init__.py's
module docstring). The resolved InstrumentSpec then flows down as
config (RuntimeConfig.instrument_spec / BacktestConfig.instrument_spec)
- nothing downstream ever queries the registry again.
"""
from __future__ import annotations

from typing import Dict, Optional

from .spec import InstrumentSpec


class InstrumentNotRegisteredError(KeyError):
    """Raised when a symbol has no registered InstrumentSpec.

    Never silently replaced by a guessed spec (e.g. point_value=1) -
    that exact silent assumption is what caused WIN's P&L to be
    reported 5x too large. Callers must register the instrument (or
    handle the error) before any currency figure can be produced for
    it.
    """

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol
        super().__init__(
            f"Nenhum InstrumentSpec cadastrado para o simbolo {symbol!r}. "
            f"Registre um InstrumentSpec explicito para este ativo antes de calcular "
            f"qualquer valor monetario - nunca assuma point_value=1."
        )


class InstrumentRegistry:
    def __init__(self, specs: Optional[Dict[str, InstrumentSpec]] = None) -> None:
        self._specs: Dict[str, InstrumentSpec] = dict(specs or {})

    def register(self, spec: InstrumentSpec) -> None:
        self._specs[spec.symbol] = spec

    def get(self, symbol: str) -> InstrumentSpec:
        try:
            return self._specs[symbol]
        except KeyError:
            raise InstrumentNotRegisteredError(symbol) from None

    def __contains__(self, symbol: str) -> bool:
        return symbol in self._specs

    def symbols(self) -> list:
        return sorted(self._specs.keys())
