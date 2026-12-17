"""Tests for engine/instruments - InstrumentSpec, InstrumentRegistry,
and PnLCalculator.

Covers the matrix agreed for Fase 0.5 (LONG/SHORT x lucro/prejuizo,
quantidade decimal/inteira, WIN e um ativo R$1,00/ponto, expectancy,
drawdown, equity, Sharpe) plus, critically, a set of structural
delegation-chain tests: they assert that every *_currency() method
LITERALLY calls its *_points() counterpart followed by
points_to_currency() - not just that the numeric result happens to be
right. A duplicated formula that coincidentally produces the same
number for one test case would still fail these.
"""
from __future__ import annotations

import pickle
from decimal import Decimal
from unittest.mock import patch

import pytest

from engine.instruments import (
    AssetType,
    DrawdownResult,
    InstrumentNotRegisteredError,
    InstrumentRegistry,
    InstrumentSpec,
    PnLCalculator,
    Side,
)

WIN = InstrumentSpec(
    symbol="WIN",
    asset_type=AssetType.FUTURES,
    point_value=Decimal("0.20"),
    tick_size=Decimal("5"),
    description="Mini Indice - contrato futuro",
)

ONE_TO_ONE = InstrumentSpec(
    symbol="TESTE1PT",
    asset_type=AssetType.EQUITY,
    point_value=Decimal("1.00"),
    tick_size=Decimal("0.01"),
    description="Ativo hipotetico onde 1 ponto = R$1,00",
)


# ---------------------------------------------------------------------------
# InstrumentSpec
# ---------------------------------------------------------------------------

class TestInstrumentSpec:
    def test_is_frozen(self) -> None:
        with pytest.raises(Exception):
            WIN.point_value = Decimal("1")  # type: ignore[misc]

    def test_rejects_non_positive_point_value(self) -> None:
        with pytest.raises(ValueError):
            InstrumentSpec(symbol="X", asset_type=AssetType.OTHER, point_value=Decimal("0"), tick_size=Decimal("1"))
        with pytest.raises(ValueError):
            InstrumentSpec(symbol="X", asset_type=AssetType.OTHER, point_value=Decimal("-1"), tick_size=Decimal("1"))

    def test_rejects_non_positive_tick_size(self) -> None:
        with pytest.raises(ValueError):
            InstrumentSpec(symbol="X", asset_type=AssetType.OTHER, point_value=Decimal("1"), tick_size=Decimal("0"))

    def test_rejects_non_positive_lot_size(self) -> None:
        with pytest.raises(ValueError):
            InstrumentSpec(
                symbol="X", asset_type=AssetType.OTHER, point_value=Decimal("1"),
                tick_size=Decimal("1"), standard_lot_size=0,
            )

    def test_pickle_roundtrip(self) -> None:
        """Not needed today, but these objects will likely end up
        crossing process boundaries eventually (multiprocessing in the
        optimizer, walk-forward, Monte Carlo workers, or a cache) -
        better to know now that InstrumentSpec survives that than to
        discover it later as a hard-to-diagnose worker-process error."""
        restored = pickle.loads(pickle.dumps(WIN))
        assert restored == WIN
        assert restored is not WIN
        assert restored.symbol == WIN.symbol
        assert restored.asset_type == WIN.asset_type
        assert restored.point_value == WIN.point_value
        assert restored.tick_size == WIN.tick_size


# ---------------------------------------------------------------------------
# InstrumentRegistry
# ---------------------------------------------------------------------------

class TestInstrumentRegistry:
    def test_get_unregistered_symbol_raises(self) -> None:
        registry = InstrumentRegistry()
        with pytest.raises(InstrumentNotRegisteredError):
            registry.get("WIN")

    def test_register_then_get_roundtrip(self) -> None:
        registry = InstrumentRegistry()
        registry.register(WIN)
        assert registry.get("WIN") is WIN

    def test_seeded_constructor(self) -> None:
        registry = InstrumentRegistry({"WIN": WIN})
        assert registry.get("WIN") is WIN

    def test_contains(self) -> None:
        registry = InstrumentRegistry({"WIN": WIN})
        assert "WIN" in registry
        assert "WDO" not in registry

    def test_two_instances_do_not_share_state(self) -> None:
        """No global singleton - registering in one instance must not
        leak into another, so concurrent backtests on different assets
        never interfere with each other."""
        a = InstrumentRegistry()
        b = InstrumentRegistry()
        a.register(WIN)
        assert "WIN" in a
        assert "WIN" not in b


# ---------------------------------------------------------------------------
# PnLCalculator - matriz de casos (LONG/SHORT x lucro/prejuizo x
# quantidade decimal/inteira x WIN/ativo 1:1)
# ---------------------------------------------------------------------------

class TestRealizedPnl:
    @pytest.mark.parametrize("spec,entry,exit_,qty,side,expected_points,expected_currency", [
        # WIN (0,20/ponto)
        (WIN, "100000", "100100", "1", Side.LONG, "100", "20.00"),      # LONG lucro, qtd inteira
        (WIN, "100000", "99900", "1", Side.LONG, "-100", "-20.00"),     # LONG prejuizo
        (WIN, "100000", "99900", "1", Side.SHORT, "100", "20.00"),      # SHORT lucro
        (WIN, "100000", "100100", "1", Side.SHORT, "-100", "-20.00"),   # SHORT prejuizo
        (WIN, "100000", "100100", "2.5", Side.LONG, "250", "50.00"),    # quantidade decimal
        (WIN, "100000", "100100", "3", Side.LONG, "300", "60.00"),      # quantidade inteira > 1
        # ativo onde 1 ponto = R$1,00
        (ONE_TO_ONE, "50.00", "55.00", "10", Side.LONG, "50", "50.00"),
        (ONE_TO_ONE, "50.00", "45.00", "10", Side.SHORT, "50", "50.00"),
    ])
    def test_matrix(self, spec, entry, exit_, qty, side, expected_points, expected_currency) -> None:
        calc = PnLCalculator(spec)
        points = calc.realized_pnl_points(Decimal(entry), Decimal(exit_), Decimal(qty), side)
        currency = calc.realized_pnl_currency(Decimal(entry), Decimal(exit_), Decimal(qty), side)
        assert points == Decimal(expected_points)
        assert currency == Decimal(expected_currency)

    def test_points_never_depend_on_point_value(self) -> None:
        """Same entry/exit/qty/side, two different specs - points must
        be identical; only currency should differ."""
        win_calc = PnLCalculator(WIN)
        one_calc = PnLCalculator(ONE_TO_ONE)
        args = (Decimal("100"), Decimal("110"), Decimal("1"), Side.LONG)
        assert win_calc.realized_pnl_points(*args) == one_calc.realized_pnl_points(*args)
        assert win_calc.realized_pnl_currency(*args) != one_calc.realized_pnl_currency(*args)


class TestUnrealizedPnl:
    def test_long_profit(self) -> None:
        calc = PnLCalculator(WIN)
        assert calc.unrealized_pnl_points(Decimal("100000"), Decimal("100200"), Decimal("1"), Side.LONG) == Decimal("200")
        assert calc.unrealized_pnl_currency(Decimal("100000"), Decimal("100200"), Decimal("1"), Side.LONG) == Decimal("40.00")

    def test_short_loss(self) -> None:
        calc = PnLCalculator(WIN)
        assert calc.unrealized_pnl_points(Decimal("100000"), Decimal("100200"), Decimal("1"), Side.SHORT) == Decimal("-200")
        assert calc.unrealized_pnl_currency(Decimal("100000"), Decimal("100200"), Decimal("1"), Side.SHORT) == Decimal("-40.00")


class TestExpectancy:
    def test_points_and_currency(self) -> None:
        calc = PnLCalculator(WIN)
        trade_pnls_points = [Decimal("100"), Decimal("-50"), Decimal("200")]
        assert calc.expectancy_points(trade_pnls_points) == Decimal("250") / 3
        assert calc.expectancy_currency(trade_pnls_points) == (Decimal("250") / 3) * Decimal("0.20")

    def test_empty_trade_list(self) -> None:
        calc = PnLCalculator(WIN)
        assert calc.expectancy_points([]) == Decimal("0")
        assert calc.expectancy_currency([]) == Decimal("0")


class TestDrawdown:
    def test_points_and_currency(self) -> None:
        calc = PnLCalculator(WIN)
        equity_curve_points = [Decimal("100000"), Decimal("100500"), Decimal("100200"), Decimal("100800"), Decimal("100100")]
        dd_points = calc.drawdown_points(equity_curve_points)
        dd_currency = calc.drawdown_currency(equity_curve_points)
        # pico 100800, pior vale depois do pico = 100100 -> dd = 700
        assert dd_points.value == Decimal("700")
        assert dd_points.pct == (Decimal("700") / Decimal("100800")) * 100
        assert dd_currency.value == Decimal("700") * Decimal("0.20")
        assert dd_currency.pct == dd_points.pct  # percentual nao muda com o multiplicador

    def test_no_drawdown_on_monotonic_curve(self) -> None:
        calc = PnLCalculator(WIN)
        result = calc.drawdown_points([Decimal("100"), Decimal("110"), Decimal("120")])
        assert result.value == Decimal("0")
        assert result.pct == Decimal("0")


class TestEquity:
    def test_basic(self) -> None:
        calc = PnLCalculator(WIN)
        equity = calc.equity_currency(
            initial_cash=Decimal("50000"),
            realized_currency=Decimal("1000"),
            unrealized_currency=Decimal("-200"),
            commission_currency=Decimal("50"),
        )
        assert equity == Decimal("50750")


# NOTE: PnLCalculator no longer has a sharpe_ratio() method - Sharpe
# now lives exclusively in engine.statistics.engine.StatisticsEngine
# (see tests/statistics/test_engine_compute.py), per the responsibility
# table agreed before implementing the statistics pipeline.


# ---------------------------------------------------------------------------
# Cadeia de delegacao - a parte que realmente protege contra formulas
# duplicadas reaparecendo. Cada teste confirma que o metodo *_currency
# CHAMA o *_points equivalente seguido de points_to_currency(), nao que
# ele so "da o numero certo".
# ---------------------------------------------------------------------------

class TestDelegationChain:
    def test_realized_pnl_currency_delegates(self) -> None:
        calc = PnLCalculator(WIN)
        args = (Decimal("100000"), Decimal("100100"), Decimal("2"), Side.LONG)
        expected_points = calc.realized_pnl_points(*args)
        with patch.object(calc, "points_to_currency", wraps=calc.points_to_currency) as mock_convert, \
             patch.object(calc, "realized_pnl_points", wraps=calc.realized_pnl_points) as mock_points:
            result = calc.realized_pnl_currency(*args)
        mock_points.assert_called_once_with(*args)
        mock_convert.assert_called_once_with(expected_points)
        assert result == expected_points * WIN.point_value

    def test_unrealized_pnl_currency_delegates(self) -> None:
        calc = PnLCalculator(WIN)
        args = (Decimal("100000"), Decimal("100050"), Decimal("1"), Side.SHORT)
        expected_points = calc.unrealized_pnl_points(*args)
        with patch.object(calc, "points_to_currency", wraps=calc.points_to_currency) as mock_convert, \
             patch.object(calc, "unrealized_pnl_points", wraps=calc.unrealized_pnl_points) as mock_points:
            result = calc.unrealized_pnl_currency(*args)
        mock_points.assert_called_once_with(*args)
        mock_convert.assert_called_once_with(expected_points)
        assert result == expected_points * WIN.point_value

    def test_expectancy_currency_delegates(self) -> None:
        calc = PnLCalculator(WIN)
        trades = [Decimal("100"), Decimal("-40"), Decimal("60")]
        expected_points = calc.expectancy_points(trades)
        with patch.object(calc, "points_to_currency", wraps=calc.points_to_currency) as mock_convert, \
             patch.object(calc, "expectancy_points", wraps=calc.expectancy_points) as mock_points:
            result = calc.expectancy_currency(trades)
        mock_points.assert_called_once_with(trades)
        mock_convert.assert_called_once_with(expected_points)
        assert result == expected_points * WIN.point_value

    def test_drawdown_currency_delegates(self) -> None:
        calc = PnLCalculator(WIN)
        curve = [Decimal("100000"), Decimal("100500"), Decimal("100100")]
        expected_points_result = calc.drawdown_points(curve)
        with patch.object(calc, "points_to_currency", wraps=calc.points_to_currency) as mock_convert, \
             patch.object(calc, "drawdown_points", wraps=calc.drawdown_points) as mock_points:
            result = calc.drawdown_currency(curve)
        mock_points.assert_called_once_with(curve)
        mock_convert.assert_called_once_with(expected_points_result.value)
        assert result.value == expected_points_result.value * WIN.point_value
        assert result.pct == expected_points_result.pct

    def test_points_to_currency_is_the_only_multiplier_site(self) -> None:
        """Se algum *_currency for reescrito para multiplicar por
        spec.point_value diretamente (bypassando points_to_currency),
        este teste nao pega isso sozinho - mas os quatro testes acima
        pegam, porque cada um exige que points_to_currency tenha sido
        chamado. Este teste adicional so documenta a intencao: chamar
        points_to_currency isoladamente deve bater com a formula
        canonica."""
        calc = PnLCalculator(WIN)
        assert calc.points_to_currency(Decimal("500")) == Decimal("500") * WIN.point_value
        assert calc.currency_to_points(calc.points_to_currency(Decimal("500"))) == Decimal("500")
