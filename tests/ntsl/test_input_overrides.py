"""Tests for NTSLRuntime input_overrides parameter injection.

These tests verify that the NTSLRuntime's ``input_overrides`` constructor
parameter correctly overrides ``input Name(value)`` declarations in NTSL
source code.  This is the interface the Optimization Engine uses to inject
parameter combinations at runtime — no source patching, no recompilation.

Covers:
- Override replaces declared default value
- Override is case-insensitive (NTSL convention)
- Multiple inputs overridden simultaneously
- Override with Decimal value
- Override with int value (auto-converted to Decimal)
- Override with float value (auto-converted via str())
- Nonexistent input names silently ignored
- No overrides → original defaults used (backward compat)
- Override value used in trading logic (end-to-end)
"""
from __future__ import annotations

from decimal import Decimal
from typing import List

import pytest

from engine.execution.models import Candle, CandleTimeframe
from engine.ntsl.runtime import NTSLRuntime, RuntimeConfig


# ---------------------------------------------------------------------------
# Helpers (mirrors test_runtime.py patterns)
# ---------------------------------------------------------------------------

def _make_candle(
    o: float, h: float, l: float, c: float, v: float = 100,
    idx: int = 0,
) -> Candle:
    """Create a test candle."""
    from datetime import datetime, timedelta
    return Candle(
        symbol="TEST",
        timeframe=CandleTimeframe.M5,
        timestamp=datetime(2026, 1, 1) + timedelta(minutes=5 * idx),
        open=Decimal(str(o)),
        high=Decimal(str(h)),
        low=Decimal(str(l)),
        close=Decimal(str(c)),
        volume=Decimal(str(v)),
        trades=10,
    )


def _compile(source: str):
    """Compile NTSL source to AST."""
    from engine.ntsl import Lexer, Parser, SemanticAnalyzer
    lexer = Lexer(source)
    tokens = lexer.tokenize()
    parser = Parser(tokens, lexer.diagnostics)
    ast = parser.parse_program()
    SemanticAnalyzer(lexer.diagnostics).analyze(ast)
    assert not lexer.diagnostics.has_errors(), (
        f"Compile errors: {[str(d) for d in lexer.diagnostics.errors()]}"
    )
    return ast


def _run_with_overrides(
    source: str,
    input_overrides: dict,
    candles: List[Candle] = None,
) -> NTSLRuntime:
    """Compile source, create runtime with overrides, run bars.

    Args:
        source: NTSL source code.
        input_overrides: Dict of input name → override value.
        candles: Candles to feed (default: single bar).

    Returns:
        The NTSLRuntime after execution.
    """
    ast = _compile(source)
    rt = NTSLRuntime(
        ast,
        RuntimeConfig(),
        input_overrides=input_overrides,
    )
    for candle in (candles or [_make_candle(10, 11, 9, 10)]):
        rt.on_bar(candle)
    return rt


# ---------------------------------------------------------------------------
# Override application tests
# ---------------------------------------------------------------------------

class TestInputOverrides:
    """Tests for input_overrides parameter in NTSLRuntime."""

    def test_override_replaces_default(self) -> None:
        """Override value replaces the declared default."""
        source = (
            "input Periodo(14); "
            "var x : Float; "
            "begin x := Periodo; end"
        )
        rt = _run_with_overrides(source, {"Periodo": 21})
        assert rt.env.lookup("x") == Decimal("21")

    def test_override_preserves_default_when_no_override(self) -> None:
        """Without overrides, the declared default is used (backward compat)."""
        source = (
            "input Periodo(14); "
            "var x : Float; "
            "begin x := Periodo; end"
        )
        ast = _compile(source)
        rt = NTSLRuntime(ast, RuntimeConfig())
        rt.on_bar(_make_candle(10, 11, 9, 10))
        assert rt.env.lookup("x") == Decimal("14")

    def test_override_boolean(self) -> None:
        """Entrada True/False aceita sobrescrita booleana (antes: o motor fazia
        Decimal("False") e o script nem inicializava)."""
        source = (
            "input Ligado(True); "
            "var x : Float; "
            "begin if Ligado then x := 1 else x := 2; end"
        )
        assert _run_with_overrides(source, {"Ligado": False}).env.lookup("x") == Decimal("2")
        assert _run_with_overrides(source, {"Ligado": True}).env.lookup("x") == Decimal("1")

    def test_override_case_insensitive(self) -> None:
        """Override keys are matched case-insensitively."""
        source = (
            "input Periodo(14); "
            "var x : Float; "
            "begin x := Periodo; end"
        )
        rt = _run_with_overrides(source, {"periodo": 30})
        assert rt.env.lookup("x") == Decimal("30")

    def test_override_case_insensitive_upper(self) -> None:
        """Override with uppercase key matches lowercase input name."""
        source = (
            "input stoploss(2.0); "
            "var x : Float; "
            "begin x := stoploss; end"
        )
        rt = _run_with_overrides(source, {"STOPLOSS": 5})
        assert rt.env.lookup("x") == Decimal("5")

    def test_multiple_overrides(self) -> None:
        """Multiple inputs overridden simultaneously."""
        source = (
            "input Periodo(14); "
            "StopLoss(2.0); "
            "var p : Float; "
            "var s : Float; "
            "begin p := Periodo; s := StopLoss; end"
        )
        rt = _run_with_overrides(
            source, {"Periodo": 30, "StopLoss": 5.0}
        )
        assert rt.env.lookup("p") == Decimal("30")
        assert rt.env.lookup("s") == Decimal("5")

    def test_override_with_decimal_value(self) -> None:
        """Override with Decimal value is preserved exactly."""
        source = (
            "input Price(100.0); "
            "var x : Float; "
            "begin x := Price; end"
        )
        rt = _run_with_overrides(
            source, {"Price": Decimal("250.5")}
        )
        assert rt.env.lookup("x") == Decimal("250.5")

    def test_override_with_int_value(self) -> None:
        """Override with int is auto-converted to Decimal."""
        source = (
            "input Periodo(14); "
            "var x : Float; "
            "begin x := Periodo; end"
        )
        rt = _run_with_overrides(source, {"Periodo": 42})
        assert rt.env.lookup("x") == Decimal("42")

    def test_override_with_float_value(self) -> None:
        """Override with float is converted via str() to Decimal."""
        source = (
            "input Factor(1.0); "
            "var x : Float; "
            "begin x := Factor; end"
        )
        rt = _run_with_overrides(source, {"Factor": 2.5})
        assert rt.env.lookup("x") == Decimal("2.5")

    def test_nonexistent_input_ignored(self) -> None:
        """Override for a name not declared as input is silently ignored."""
        source = (
            "input Periodo(14); "
            "var x : Float; "
            "begin x := Periodo; end"
        )
        # NonexistentParam is not an input — should be ignored
        rt = _run_with_overrides(
            source, {"NonexistentParam": 99, "Periodo": 21}
        )
        assert rt.env.lookup("x") == Decimal("21")
        # NonexistentParam should NOT be in the environment
        assert rt.env.lookup("NonexistentParam") is None

    def test_empty_overrides_dict(self) -> None:
        """Empty overrides dict is equivalent to no overrides."""
        source = (
            "input Periodo(14); "
            "var x : Float; "
            "begin x := Periodo; end"
        )
        rt = _run_with_overrides(source, {})
        assert rt.env.lookup("x") == Decimal("14")

    def test_none_overrides(self) -> None:
        """None overrides is equivalent to no overrides (backward compat)."""
        source = (
            "input Periodo(14); "
            "var x : Float; "
            "begin x := Periodo; end"
        )
        ast = _compile(source)
        rt = NTSLRuntime(ast, RuntimeConfig(), input_overrides=None)
        rt.on_bar(_make_candle(10, 11, 9, 10))
        assert rt.env.lookup("x") == Decimal("14")

    def test_override_used_in_trading_logic(self) -> None:
        """Override value affects trading decisions (end-to-end)."""
        # Strategy: buy when close < BuyPrice input
        source = (
            "input BuyPrice(10.0); "
            "begin "
            "  if Close < BuyPrice then BuyAtMarket; "
            "end"
        )
        # Bar with close=8 (< 10 default, > 5 override)
        candle = _make_candle(10, 11, 7, 8, idx=0)
        # A market order decided on `candle` can only fill on the NEXT
        # bar's Open (Round 20 - see PendingOrder's docstring in
        # engine/ntsl/runtime.py), so a second bar is needed to observe
        # the fill.
        next_candle = _make_candle(20, 21, 19, 20, idx=1)

        # With default BuyPrice=10, close=8 < 10 → buy
        ast = _compile(source)
        rt_default = NTSLRuntime(ast, RuntimeConfig())
        rt_default.on_bar(candle)
        rt_default.on_bar(next_candle)
        assert rt_default._position_side == "buy"

        # With override BuyPrice=5, close=8 > 5 → no buy
        ast2 = _compile(source)
        rt_override = NTSLRuntime(
            ast2, RuntimeConfig(), input_overrides={"BuyPrice": 5}
        )
        rt_override.on_bar(candle)
        rt_override.on_bar(next_candle)
        assert rt_override._position_side is None

    def test_override_does_not_affect_non_input_variables(self) -> None:
        """Overrides only affect input declarations, not var/const."""
        source = (
            "input Periodo(14); "
            "const MyConst = 3; "
            "var x : Float; "
            "begin x := Periodo + MyConst; end"
        )
        rt = _run_with_overrides(source, {"Periodo": 20, "MyConst": 99})
        # MyConst is a const, not an input — override should NOT apply
        assert rt.env.lookup("x") == Decimal("23")  # 20 + 3
