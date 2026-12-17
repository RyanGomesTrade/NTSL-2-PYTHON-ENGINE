"""PnLCalculator - the single source of truth for converting a trade's
points-based result into currency, plus the equity/drawdown/expectancy/
Sharpe figures derived from it.

Strict contract (enforced by tests/instruments/test_pnl_calculator.py's
delegation-chain tests, not just by convention):
  - Every `*_points()` method never reads self.spec.point_value.
  - `points_to_currency()`/`currency_to_points()` are the ONLY methods
    allowed to multiply/divide by self.spec.point_value.
  - Every `*_currency()` method delegates to its `*_points()`
    counterpart and passes the result through points_to_currency() -
    it never recomputes the formula with the multiplier folded in.

This is what actually eliminates the duplication the four independent
engines had (see the development history's Rodada 21/22
history): there is exactly one place the point-to-money formula is
written down.

InstrumentSpec is injected via the constructor, immutable, and never
looked up from a global registry here - whoever resolves a symbol to a
spec (the API layer, once, at the request boundary) is responsible for
handing it to whichever engine needs a PnLCalculator.

Currently holds only the (immutable) spec as instance state, so an
instance is already safe to share/reuse across calls; a fully static/
classmethod-based API (spec passed per-call instead of at construction)
was considered and intentionally deferred - worth revisiting once this
has a few real call sites to judge which shape reads better in
practice.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import Sequence

from .spec import InstrumentSpec


class Side(Enum):
    LONG = "long"
    SHORT = "short"


@dataclass(frozen=True)
class DrawdownResult:
    pct: Decimal
    value: Decimal  # points or currency, matching whichever method produced it


class PnLCalculator:
    def __init__(self, spec: InstrumentSpec) -> None:
        self.spec = spec

    # ------------------------------------------------------------------
    # Points - must never read self.spec.point_value
    # ------------------------------------------------------------------

    def realized_pnl_points(
        self, entry_price: Decimal, exit_price: Decimal, quantity: Decimal, side: Side
    ) -> Decimal:
        diff = (exit_price - entry_price) if side is Side.LONG else (entry_price - exit_price)
        return diff * quantity

    def unrealized_pnl_points(
        self, entry_price: Decimal, current_price: Decimal, quantity: Decimal, side: Side
    ) -> Decimal:
        diff = (current_price - entry_price) if side is Side.LONG else (entry_price - current_price)
        return diff * quantity

    def drawdown_points(self, equity_curve_points: Sequence[Decimal]) -> DrawdownResult:
        peak = Decimal("-Infinity")
        worst_abs = Decimal("0")
        worst_pct = Decimal("0")
        for point in equity_curve_points:
            if point > peak:
                peak = point
            if peak > 0:
                dd_abs = peak - point
                if dd_abs > worst_abs:
                    worst_abs = dd_abs
                    worst_pct = (dd_abs / peak) * 100
        return DrawdownResult(pct=worst_pct, value=worst_abs)

    def expectancy_points(self, trade_pnls_points: Sequence[Decimal]) -> Decimal:
        if not trade_pnls_points:
            return Decimal("0")
        return sum(trade_pnls_points, Decimal("0")) / len(trade_pnls_points)

    # ------------------------------------------------------------------
    # Conversion - the only methods allowed to touch self.spec.point_value
    # ------------------------------------------------------------------

    def points_to_currency(self, points: Decimal) -> Decimal:
        return points * self.spec.point_value

    def currency_to_points(self, currency: Decimal) -> Decimal:
        return currency / self.spec.point_value

    # ------------------------------------------------------------------
    # Currency - always delegates to points + conversion, never a
    # second independent formula
    # ------------------------------------------------------------------

    def realized_pnl_currency(
        self, entry_price: Decimal, exit_price: Decimal, quantity: Decimal, side: Side
    ) -> Decimal:
        return self.points_to_currency(
            self.realized_pnl_points(entry_price, exit_price, quantity, side)
        )

    def unrealized_pnl_currency(
        self, entry_price: Decimal, current_price: Decimal, quantity: Decimal, side: Side
    ) -> Decimal:
        return self.points_to_currency(
            self.unrealized_pnl_points(entry_price, current_price, quantity, side)
        )

    def drawdown_currency(self, equity_curve_points: Sequence[Decimal]) -> DrawdownResult:
        points_result = self.drawdown_points(equity_curve_points)
        return DrawdownResult(pct=points_result.pct, value=self.points_to_currency(points_result.value))

    def expectancy_currency(self, trade_pnls_points: Sequence[Decimal]) -> Decimal:
        return self.points_to_currency(self.expectancy_points(trade_pnls_points))

    # ------------------------------------------------------------------
    # Equity - inherently a currency concept (initial cash has no
    # "points" equivalent), so there is no equity_points() counterpart
    # ------------------------------------------------------------------

    def equity_currency(
        self,
        initial_cash: Decimal,
        realized_currency: Decimal,
        unrealized_currency: Decimal,
        commission_currency: Decimal = Decimal("0"),
    ) -> Decimal:
        return initial_cash + realized_currency - commission_currency + unrealized_currency

    # NOTE: an earlier version of this class had a sharpe_ratio() method
    # here. Per the responsibility table in tests/equivalence/cases/
    # README.md's Rodada 22 (agreed with the user before implementing
    # the statistics pipeline), Sharpe/Sortino/Calmar/CAGR and every
    # other equity-curve-derived risk metric belong exclusively to
    # engine.statistics.engine.StatisticsEngine.compute() - having it
    # here too would be exactly the "same responsibility in two
    # classes" duplication this whole architecture exists to eliminate.
    # Removed rather than left as a second, competing implementation.
