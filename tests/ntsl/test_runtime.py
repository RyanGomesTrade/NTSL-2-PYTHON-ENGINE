"""Tests for the NTSL Runtime engine (Sprint 11.6).

Covers bar-by-bar execution, variable management, expression
evaluation, series indexing, built-in function dispatch, trading
order placement, control flow (if/for/while/repeat), user-defined
functions, and execution tracing.
"""
from __future__ import annotations

from decimal import Decimal
from typing import List

import pytest

from engine.execution.models import Candle, CandleTimeframe
from engine.ntsl import Lexer, Parser, SemanticAnalyzer
from engine.ntsl.runtime import (
    BuiltinDispatcher,
    DebuggerHooks,
    NTSLRuntime,
    RuntimeConfig,
    RuntimeEnvironment,
    RuntimeValue,
    SeriesBuffer,
    TraceEntry,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _compile(source: str):
    """Compile NTSL source to AST."""
    lexer = Lexer(source)
    tokens = lexer.tokenize()
    parser = Parser(tokens, lexer.diagnostics)
    ast = parser.parse_program()
    SemanticAnalyzer(lexer.diagnostics).analyze(ast)
    assert not lexer.diagnostics.has_errors(), (
        f"Compile errors: {[str(d) for d in lexer.diagnostics.errors()]}"
    )
    return ast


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


def _run_bars(
    source: str,
    candles: List[Candle],
    config: RuntimeConfig = None,
) -> NTSLRuntime:
    """Compile and run a strategy over a list of candles."""
    ast = _compile(source)
    rt = NTSLRuntime(ast, config or RuntimeConfig())
    for candle in candles:
        rt.on_bar(candle)
    return rt


def _price_bars(prices: List[float]) -> List[Candle]:
    """Create candles from a list of close prices."""
    result = []
    for i, p in enumerate(prices):
        result.append(_make_candle(o=p, h=p + 1, l=p - 1, c=p, v=100, idx=i))
    return result


# ---------------------------------------------------------------------------
# SeriesBuffer tests
# ---------------------------------------------------------------------------

class TestSeriesBuffer:
    """Tests for the SeriesBuffer."""

    def test_push_and_current(self) -> None:
        """Push values and get current (newest)."""
        buf = SeriesBuffer(name="close", max_size=10)
        buf.push(Decimal("10"))
        buf.push(Decimal("20"))
        assert buf.current == Decimal("20")

    def test_push_and_get_offset(self) -> None:
        """Push values and access by offset."""
        buf = SeriesBuffer(name="close", max_size=10)
        buf.push(Decimal("10"))
        buf.push(Decimal("20"))
        buf.push(Decimal("30"))
        # values = [10, 20, 30], get(0) = 30, get(1) = 20, get(2) = 10
        assert buf.get(0) == Decimal("30")
        assert buf.get(1) == Decimal("20")
        assert buf.get(2) == Decimal("10")

    def test_max_size_evicts_oldest(self) -> None:
        """Buffer evicts oldest values beyond max_size."""
        buf = SeriesBuffer(name="test", max_size=3)
        buf.push(Decimal("1"))
        buf.push(Decimal("2"))
        buf.push(Decimal("3"))
        buf.push(Decimal("4"))
        assert buf.bar_count == 3
        # values = [2, 3, 4], get(2) = 2 (oldest remaining)
        assert buf.get(2) == Decimal("2")

    def test_out_of_range_returns_zero(self) -> None:
        """Out-of-range access returns zero."""
        buf = SeriesBuffer(name="test", max_size=10)
        buf.push(Decimal("1"))
        assert buf.get(1) == Decimal("0")
        assert buf.get(-1) == Decimal("0")


# ---------------------------------------------------------------------------
# RuntimeEnvironment tests
# ---------------------------------------------------------------------------

class TestRuntimeEnvironment:
    """Tests for the RuntimeEnvironment."""

    def test_declare_and_lookup(self) -> None:
        """Declare and lookup a variable."""
        env = RuntimeEnvironment()
        env.declare("x", Decimal("42"))
        assert env.lookup("x") == Decimal("42")

    def test_lookup_case_insensitive(self) -> None:
        """Variable lookup is case-insensitive."""
        env = RuntimeEnvironment()
        env.declare("MyVar", Decimal("10"))
        assert env.lookup("myvar") == Decimal("10")
        assert env.lookup("MYVAR") == Decimal("10")

    def test_assign(self) -> None:
        """Assign to existing variable."""
        env = RuntimeEnvironment()
        env.declare("x", Decimal("1"))
        env.assign("x", Decimal("99"))
        assert env.lookup("x") == Decimal("99")

    def test_push_pop_scope(self) -> None:
        """Push and pop scope isolates variables."""
        env = RuntimeEnvironment()
        env.declare("global", Decimal("1"))
        env.push_scope()
        env.declare("local", Decimal("2"))
        assert env.lookup("local") == Decimal("2")
        assert env.lookup("global") == Decimal("1")
        popped = env.pop_scope()
        assert "local" in popped
        assert env.lookup("local") is None

    def test_assign_traverses_scopes(self) -> None:
        """Assign updates the scope where the variable was declared."""
        env = RuntimeEnvironment()
        env.declare("x", Decimal("1"))
        env.push_scope()
        env.assign("x", Decimal("42"))
        env.pop_scope()
        assert env.lookup("x") == Decimal("42")


# ---------------------------------------------------------------------------
# Basic execution tests
# ---------------------------------------------------------------------------

class TestBasicExecution:
    """Tests for basic bar-by-bar execution."""

    def test_assignment(self) -> None:
        """Variable assignment works."""
        source = "var x : Float; begin x := 42.0; end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == Decimal("42")

    def test_arithmetic(self) -> None:
        """Arithmetic expressions evaluate correctly."""
        source = "var x : Float; begin x := 2 + 3 * 4; end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == Decimal("14")

    def test_subtraction(self) -> None:
        """Subtraction works."""
        source = "var x : Float; begin x := 10 - 3; end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == Decimal("7")

    def test_division(self) -> None:
        """Division works."""
        source = "var x : Float; begin x := 10 / 2; end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == Decimal("5")

    def test_input_default(self) -> None:
        """Input default values are used."""
        source = "input Periodo(14); var x : Float; begin x := Periodo; end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("Periodo") == Decimal("14")

    def test_const_declaration(self) -> None:
        """Constants are evaluated at init."""
        source = "const MY_CONST = 100; var x : Float; begin x := MY_CONST; end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == Decimal("100")

    def test_close_reference(self) -> None:
        """Close price series is accessible."""
        source = "var x : Float; begin x := Close; end"
        rt = _run_bars(source, [_make_candle(10, 43, 9, 42)])
        assert rt.env.lookup("x") == Decimal("42")

    def test_series_offset(self) -> None:
        """Close[1] accesses previous bar."""
        source = "var x : Float; begin x := Close[1]; end"
        candles = _price_bars([10, 20, 30])
        rt = _run_bars(source, candles)
        # After 3 bars, Close[1] should be 20 (previous bar)
        assert rt.env.lookup("x") == Decimal("20")

    def test_multiple_bars(self) -> None:
        """Multiple bars update the state."""
        source = "var x : Float; begin x := Close; end"
        candles = _price_bars([10, 20, 30])
        rt = _run_bars(source, candles)
        assert rt.bar_count == 3
        assert rt.env.lookup("x") == Decimal("30")


# ---------------------------------------------------------------------------
# Control flow tests
# ---------------------------------------------------------------------------

class TestControlFlow:
    """Tests for control flow statements."""

    def test_if_then(self) -> None:
        """If-then executes when condition is true."""
        source = """
        var x : Float;
        begin
        x := 0;
        if (1 > 0) then x := 42;
        end
        """
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == Decimal("42")

    def test_if_then_else(self) -> None:
        """If-then-else executes correct branch."""
        source = """
        var x : Float;
        begin
        x := 0;
        if (1 > 2) then x := 1; else x := 99;
        end
        """
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == Decimal("99")

    def test_for_loop(self) -> None:
        """For-to-do loop iterates correctly."""
        source = """
        var x : Float;
        var i : Integer;
        begin
        x := 0;
        for i := 1 to 5 do
        x := x + 1;
        end
        """
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == Decimal("5")

    def test_for_downto_loop(self) -> None:
        """For-downto-do loop iterates correctly."""
        source = """
        var x : Float;
        var i : Integer;
        begin
        x := 0;
        for i := 5 downto 1 do
        x := x + 1;
        end
        """
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == Decimal("5")

    def test_while_loop(self) -> None:
        """While-do loop iterates correctly."""
        source = """
        var x : Float;
        begin
        x := 0;
        while (x < 10) do
        x := x + 1;
        end
        """
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == Decimal("10")

    def test_repeat_until(self) -> None:
        """Repeat-until loop iterates correctly."""
        source = """
        var x : Float;
        begin
        x := 0;
        repeat
        begin
        x := x + 1;
        end
        until (x >= 5)
        end
        """
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == Decimal("5")


# ---------------------------------------------------------------------------
# Built-in function tests
# ---------------------------------------------------------------------------

class TestBuiltinFunctions:
    """Tests for built-in function evaluation."""

    def test_abs(self) -> None:
        """Abs function works."""
        source = "var x : Float; begin x := Abs(-42); end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == Decimal("42")

    def test_max(self) -> None:
        """Max function works."""
        source = "var x : Float; begin x := Max(10, 20); end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == Decimal("20")

    def test_min(self) -> None:
        """Min function works."""
        source = "var x : Float; begin x := Min(10, 20); end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == Decimal("10")

    def test_square(self) -> None:
        """Square function works."""
        source = "var x : Float; begin x := Square(5); end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == Decimal("25")

    def test_floor(self) -> None:
        """Floor function works."""
        source = "var x : Float; begin x := Floor(3.7); end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == Decimal("3")

    def test_ceiling(self) -> None:
        """Ceiling function works."""
        source = "var x : Float; begin x := Ceiling(3.2); end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == Decimal("4")

    def test_currentbar(self) -> None:
        """CurrentBar returns the bar index."""
        source = "var x : Integer; begin x := CurrentBar; end"
        candles = _price_bars([10, 20, 30])
        rt = _run_bars(source, candles)
        # bar_index is 0-based, so last bar has index 2
        assert rt.env.lookup("x") == 2

    def test_isbought_false_initially(self) -> None:
        """IsBought is False initially."""
        source = "var x : Boolean; begin x := IsBought; end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == False or rt.env.lookup("x") is False

    def test_sma(self) -> None:
        """Media (SMA) computes correctly over multiple bars."""
        source = "var x : Float; begin x := Media(3, Close); end"
        candles = _price_bars([10, 20, 30])
        rt = _run_bars(source, candles)
        # SMA(3) of [10, 20, 30] = 20
        assert rt.env.lookup("x") == Decimal("20")

    def test_highest(self) -> None:
        """Highest function works."""
        source = "var x : Float; begin x := Highest(Close, 3); end"
        candles = _price_bars([10, 20, 30])
        rt = _run_bars(source, candles)
        assert rt.env.lookup("x") == Decimal("30")

    def test_lowest(self) -> None:
        """Lowest function works."""
        source = "var x : Float; begin x := Lowest(Close, 3); end"
        candles = _price_bars([10, 20, 30])
        rt = _run_bars(source, candles)
        assert rt.env.lookup("x") == Decimal("10")


# ---------------------------------------------------------------------------
# Trading order tests
# ---------------------------------------------------------------------------

class TestTradingOrders:
    """Tests for trading order placement."""

    def test_buy_at_market(self) -> None:
        """BuyAtMarket opens a buy position - on the NEXT bar's Open, not
        the bar it was decided on (Round 20: a market order can't reach
        the market within the same bar the signal fired - see
        PendingOrder's docstring in engine/ntsl/runtime.py)."""
        source = "begin if not HasPosition then BuyAtMarket; end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10, idx=0), _make_candle(20, 21, 19, 20, idx=1)])
        assert rt._position_side == "buy"
        assert rt._entry_price == Decimal("20")  # 2nd bar's Open

    def test_sell_at_market(self) -> None:
        """SellAtMarket opens a sell position (see test_buy_at_market for
        the next-bar fill timing)."""
        source = "begin if not HasPosition then SellAtMarket; end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10, idx=0), _make_candle(20, 21, 19, 20, idx=1)])
        assert rt._position_side == "sell"

    def test_buy_with_quantity(self) -> None:
        """BuyAtMarket with quantity (see test_buy_at_market for the
        next-bar fill timing)."""
        source = "begin if not HasPosition then BuyAtMarket(5); end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10, idx=0), _make_candle(20, 21, 19, 20, idx=1)])
        assert rt._position_side == "buy"
        assert rt._position_size == Decimal("5")

    def test_close_position(self) -> None:
        """ClosePosition clears position."""
        source = """
        begin
        BuyAtMarket;
        ClosePosition;
        end
        """
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt._position_side is None

    def test_isbought_after_buy(self) -> None:
        """IsBought is True once the order fills, on the bar AFTER
        BuyAtMarket was decided (see test_buy_at_market)."""
        source = """
        var x : Boolean;
        begin
        if not HasPosition then BuyAtMarket;
        x := IsBought;
        end
        """
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10, idx=0), _make_candle(20, 21, 19, 20, idx=1)])
        assert rt.env.lookup("x") == True or rt.env.lookup("x") is True

    def test_has_position(self) -> None:
        """HasPosition is True once the order fills, on the bar AFTER
        BuyAtMarket was decided (see test_buy_at_market)."""
        source = """
        var x : Boolean;
        begin
        if not HasPosition then BuyAtMarket;
        x := HasPosition;
        end
        """
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10, idx=0), _make_candle(20, 21, 19, 20, idx=1)])
        assert rt.env.lookup("x") == True or rt.env.lookup("x") is True

    def test_cancel_pending_orders(self) -> None:
        """CancelPendingOrders clears pending orders."""
        source = """
        var x : Boolean;
        begin
        CancelPendingOrders;
        x := HasPendingOrders;
        end
        """
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == False or rt.env.lookup("x") is False


# ---------------------------------------------------------------------------
# Logical and relational operator tests
# ---------------------------------------------------------------------------

class TestOperators:
    """Tests for logical and relational operators."""

    def test_and_operator(self) -> None:
        """AND operator works."""
        source = "var x : Boolean; begin x := (1 > 0) and (2 > 1); end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == True or rt.env.lookup("x") is True

    def test_or_operator(self) -> None:
        """OR operator works."""
        source = "var x : Boolean; begin x := (1 > 2) or (2 > 1); end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == True or rt.env.lookup("x") is True

    def test_not_operator(self) -> None:
        """NOT operator works."""
        source = "var x : Boolean; begin x := not (1 > 0); end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == False or rt.env.lookup("x") is False

    def test_equal_operator(self) -> None:
        """Equality operator works."""
        source = "var x : Boolean; begin x := (5 = 5); end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == True or rt.env.lookup("x") is True

    def test_not_equal_operator(self) -> None:
        """Not-equal operator works."""
        source = "var x : Boolean; begin x := (5 <> 3); end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == True or rt.env.lookup("x") is True

    def test_less_equal(self) -> None:
        """Less-or-equal works."""
        source = "var x : Boolean; begin x := (3 <= 3); end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == True or rt.env.lookup("x") is True

    def test_greater_equal(self) -> None:
        """Greater-or-equal works."""
        source = "var x : Boolean; begin x := (5 >= 5); end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == True or rt.env.lookup("x") is True


# ---------------------------------------------------------------------------
# User-defined function tests
# ---------------------------------------------------------------------------

class TestUserFunctions:
    """Tests for user-defined function calls."""

    def test_user_function(self) -> None:
        """User function can be called."""
        source = """
        function MyFunc : Float;
        begin
        MyFunc := 42;
        end;
        var x : Float;
        begin
        x := MyFunc;
        end
        """
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == Decimal("42")


# ---------------------------------------------------------------------------
# Configuration and tracing tests
# ---------------------------------------------------------------------------

class TestConfigTracing:
    """Tests for runtime config, tracing, and debugger hooks."""

    def test_tracing_enabled(self) -> None:
        """Tracing records execution entries."""
        source = "var x : Float; begin x := 42; end"
        config = RuntimeConfig(enable_tracing=True)
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)], config)
        assert len(rt.trace) > 0
        assert any(isinstance(e, TraceEntry) for e in rt.trace)

    def test_tracing_disabled(self) -> None:
        """Tracing is disabled by default."""
        source = "var x : Float; begin x := 42; end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert len(rt.trace) == 0

    def test_debugger_on_bar_start(self) -> None:
        """Debugger on_bar_start is called."""
        source = "var x : Float; begin x := 1; end"
        config = RuntimeConfig(enable_debugger=True)
        calls = []
        hooks = DebuggerHooks(on_bar_start=lambda i: calls.append(i))
        rt = NTSLRuntime(_compile(source), config)
        rt.debugger = hooks
        rt.on_bar(_make_candle(10, 11, 9, 10))
        assert len(calls) == 1
        assert calls[0] == 0

    def test_debugger_on_order(self) -> None:
        """Debugger on_order is called when order placed."""
        source = "begin BuyAtMarket; end"
        config = RuntimeConfig(enable_debugger=True)
        orders = []
        hooks = DebuggerHooks(on_order=lambda s, q: orders.append((s, q)))
        rt = NTSLRuntime(_compile(source), config)
        rt.debugger = hooks
        rt.on_bar(_make_candle(10, 11, 9, 10))
        assert len(orders) == 1
        assert orders[0][0] == "buy"

    def test_default_quantity_config(self) -> None:
        """Default quantity is used when not specified (see
        test_buy_at_market for the next-bar fill timing)."""
        source = "begin if not HasPosition then BuyAtMarket; end"
        config = RuntimeConfig(default_quantity=Decimal("10"))
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10, idx=0), _make_candle(20, 21, 19, 20, idx=1)], config)
        assert rt._position_size == Decimal("10")


# ---------------------------------------------------------------------------
# Realistic strategy tests
# ---------------------------------------------------------------------------

class TestRealisticStrategies:
    """Tests for realistic NTSL strategies."""

    def test_rsi_crossover_strategy(self) -> None:
        """RSI crossover: buy when RSI < 30, sell when RSI > 70."""
        source = """
        input Periodo(14);
        var rsiVal : Float;
        begin
        rsiVal := 50;
        if (rsiVal < 30) then
        BuyAtMarket;
        if (rsiVal > 70) then
        SellAtMarket;
        end
        """
        candles = _price_bars([10, 20, 30, 40, 50])
        rt = _run_bars(source, candles)
        # rsiVal is hardcoded to 50, so neither condition triggers
        assert rt._position_side is None

    def test_moving_average_strategy(self) -> None:
        """Moving average crossover strategy."""
        source = """
        var fastMA : Float;
        var slowMA : Float;
        begin
        fastMA := Media(3, Close);
        slowMA := Media(5, Close);
        if (fastMA > slowMA) then
        BuyAtMarket;
        if (fastMA < slowMA) then
        SellAtMarket;
        end
        """
        candles = _price_bars([10, 20, 30, 40, 50, 60])
        rt = _run_bars(source, candles)
        assert rt.bar_count == 6

    def test_trailing_stop(self) -> None:
        """Trailing stop strategy."""
        source = """
        var stopPrice : Float;
        begin
        stopPrice := Lowest(Low, 3);
        if (Close < stopPrice) then
        ClosePosition;
        end
        """
        candles = _price_bars([10, 20, 30, 25, 15])
        rt = _run_bars(source, candles)
        assert rt.bar_count == 5


# ---------------------------------------------------------------------------
# Same-bar bracket order (stop + target) ordering (Rodada 29)
# ---------------------------------------------------------------------------

class TestSameBarBracketOrders:
    """A manual SellShortStop+SellShortLimit bracket (the pattern used
    by tests/equivalence/cases/10_stop_take_profit) must fill AT MOST
    ONCE per bar. Before this fix, _process_pending_orders() iterated
    every resting order independently with no guard between them - if a
    single bar's High/Low range touched BOTH the stop and the target,
    both filled: the first closed the long, and the second (now acting
    on a flat position) opened a phantom short. See runtime.py's
    _process_pending_orders docstring."""

    BRACKET_SOURCE = """
    var
        entrada : Float;
        protegido, feito : Boolean;
    begin
        if not feito then begin
            if not HasPosition then begin
                if not protegido then
                    BuyAtMarket(1)
                else begin
                    CancelPendingOrders;
                    feito := True;
                end;
            end
            else if not protegido then begin
                entrada := BuyPrice;
                SellShortStop(entrada - 150, entrada - 150, 1);
                SellShortLimit(entrada + 300, 1);
                protegido := True;
            end;
        end;
    end.
    """

    def test_bar_touching_both_stop_and_target_fills_only_once(self) -> None:
        candles = [
            # Bar 0: flat -> BuyAtMarket(1) queued.
            _make_candle(o=100000, h=100050, l=99950, c=100020, idx=0),
            # Bar 1: the queued market order fills at this bar's Open
            # (100000) BEFORE the script body runs, so HasPosition is
            # already true when the body executes - submits the
            # SellShortStop(99850)/SellShortLimit(100300) bracket.
            _make_candle(o=100000, h=100050, l=99950, c=100020, idx=1),
            # Bar 2: range touches BOTH the stop (low 99800 <= 99850)
            # AND the target (high 100350 >= 100300) - the scenario
            # that used to double-fill.
            _make_candle(o=100000, h=100350, l=99800, c=100000, idx=2),
            # Bar 3: flat, nothing should happen (no stray fill from a
            # phantom short, no re-trigger of the deferred sibling
            # order - CancelPendingOrders on bar 2 already cleared it).
            _make_candle(o=100000, h=100050, l=99950, c=100020, idx=3),
        ]
        rt = _run_bars(self.BRACKET_SOURCE, candles)

        pos = rt._get_position()
        assert pos.is_flat, f"Posicao deveria estar flat, mas ficou {pos.side} x{pos.quantity}"
        assert pos.quantity == Decimal("0")
        # Exactly two fills: the entry (bar 1) and the stop exit (bar 2)
        # - never a third fill from the target order also firing.
        assert pos.realized_pnl == Decimal("-150"), (
            "PnL deve refletir SOMENTE a saida pelo stop (99850 - 100000 = -150), "
            "nao uma combinacao com um fill fantasma do alvo."
        )
        # The target order must have been left pending after bar 2 (not
        # silently fired) and then cleared by CancelPendingOrders on
        # that same bar's script body - never carried forward.
        assert rt._pending_orders == []


# ---------------------------------------------------------------------------
# Horarios de Operacao: execution/suspension windows (Rodada 31)
# ---------------------------------------------------------------------------

def _candle_at(hh: int, mm: int, o=100000, h=100050, l=99950, c=100020) -> Candle:
    """Candle at an explicit HH:MM on 2026-01-01 - unlike _make_candle
    (which spaces bars from midnight), these tests care about the
    actual clock time relative to a configured window."""
    from datetime import datetime
    return Candle(
        symbol="TEST", timeframe=CandleTimeframe.M5,
        timestamp=datetime(2026, 1, 1, hh, mm),
        open=Decimal(str(o)), high=Decimal(str(h)),
        low=Decimal(str(l)), close=Decimal(str(c)),
        volume=Decimal("100"), trades=10,
    )


class TestOperatingHoursWindows:
    """RuntimeConfig.execution_window_*/suspension_window_* - mirrors
    Profit Pro's "Horarios de Operacao" panel (manual NTSL (Nelogica)
    10.5): Intervalo de Execucao (only send orders inside [start, end])
    and Intervalo de Suspensao (never send orders inside [start, end]),
    each independently optional and each with its own "Zerar Posicao"
    flatten flag."""

    BUY_ONCE_SOURCE = """
    begin
        if not HasPosition then
            BuyAtMarket(1);
    end.
    """

    def test_order_rejected_before_execution_window_start(self) -> None:
        config = RuntimeConfig(execution_window_start=900, execution_window_end=1700)
        rt = _run_bars(self.BUY_ONCE_SOURCE, [_candle_at(8, 30)], config)
        assert rt._get_position().is_flat
        assert rt._pending_orders == [], "Ordem rejeitada nao deve nem chegar a fila local."

    def test_order_rejected_after_execution_window_end(self) -> None:
        config = RuntimeConfig(execution_window_start=900, execution_window_end=1700)
        rt = _run_bars(self.BUY_ONCE_SOURCE, [_candle_at(17, 30)], config)
        assert rt._get_position().is_flat

    def test_order_allowed_within_execution_window(self) -> None:
        config = RuntimeConfig(execution_window_start=900, execution_window_end=1700)
        candles = [_candle_at(10, 0), _candle_at(10, 5)]
        rt = _run_bars(self.BUY_ONCE_SOURCE, candles, config)
        pos = rt._get_position()
        assert pos.is_long
        assert pos.quantity == Decimal("1")

    def test_order_rejected_inside_suspension_window(self) -> None:
        config = RuntimeConfig(suspension_window_start=1200, suspension_window_end=1300)
        rt = _run_bars(self.BUY_ONCE_SOURCE, [_candle_at(12, 30)], config)
        assert rt._get_position().is_flat

    def test_order_allowed_outside_suspension_window(self) -> None:
        config = RuntimeConfig(suspension_window_start=1200, suspension_window_end=1300)
        candles = [_candle_at(10, 0), _candle_at(10, 5)]
        rt = _run_bars(self.BUY_ONCE_SOURCE, candles, config)
        assert rt._get_position().is_long

    def test_execution_window_flatten_closes_position_at_end(self) -> None:
        config = RuntimeConfig(
            execution_window_start=900, execution_window_end=1700,
            execution_window_flatten=True,
        )
        candles = [
            _candle_at(10, 0),   # queues BuyAtMarket
            _candle_at(10, 5),   # fills long
            _candle_at(17, 0),   # still <= end, no flatten yet
            _candle_at(17, 5),   # past end -> flatten
        ]
        rt = _run_bars(self.BUY_ONCE_SOURCE, candles, config)
        assert rt._get_position().is_flat

    def test_suspension_window_flatten_closes_position_at_start(self) -> None:
        config = RuntimeConfig(
            suspension_window_start=1200, suspension_window_end=1300,
            suspension_window_flatten=True,
        )
        candles = [
            _candle_at(10, 0),
            _candle_at(10, 5),
            _candle_at(11, 55),
            _candle_at(12, 0),  # enters suspension -> flatten
        ]
        rt = _run_bars(self.BUY_ONCE_SOURCE, candles, config)
        assert rt._get_position().is_flat

    def test_close_position_rejected_inside_suspension_window(self) -> None:
        """A script-initiated ClosePosition is gated the same as a new
        entry - a strategy that wants positions force-closed during
        suspension regardless should use suspension_window_flatten
        instead."""
        source = """
        var opened : Boolean;
        begin
            if not opened then begin
                BuyAtMarket(1);
                opened := True;
            end
            else
                ClosePosition;
        end.
        """
        config = RuntimeConfig(suspension_window_start=1000, suspension_window_end=1100)
        candles = [
            _candle_at(9, 55),  # queues BuyAtMarket (outside suspension)
            _candle_at(10, 0),  # fills long, THEN same-bar ClosePosition attempted at 10:00 - inside suspension, rejected
        ]
        rt = _run_bars(source, candles, config)
        assert rt._get_position().is_long, "Close deveria ter sido rejeitado dentro da janela de suspensao"

    def test_default_no_windows_configured_is_unaffected(self) -> None:
        """Both windows unconfigured (the default) - identical to
        behavior before this feature existed."""
        config = RuntimeConfig()
        candles = [_candle_at(3, 0), _candle_at(3, 5)]
        rt = _run_bars(self.BUY_ONCE_SOURCE, candles, config)
        assert rt._get_position().is_long


# ---------------------------------------------------------------------------
# Series-taking builtins (MediaExp/Media/Highest/Lowest) over a
# user-declared Var, not just the 5 built-in OHLCV series (Rodada 34)
# ---------------------------------------------------------------------------

class TestSeriesArgOverCustomVar:
    """Highest/Lowest/Media/MediaExp/etc. take a "price Serie" argument
    - previously only Open/High/Low/Close/Volume were recognized as a
    series reference; passing a user-declared Var instead silently
    evaluated it to today's scalar value, which _get_price_series then
    couldn't map back to any series at all and fell back to Close
    unconditionally - MediaExp(14, vTrueRange) silently computed
    MediaExp of CLOSE, not of vTrueRange, with no error. Found while
    debugging a user's real ATR calculation (True Range smoothed via
    MediaExp) coming out at the underlying price's own magnitude
    instead of a small range."""

    def test_mediaexp_over_custom_var_tracks_that_var_not_close(self) -> None:
        """vDouble := Close * 2 - MediaExp(N, vDouble) must track
        vDouble's own history (~double the EMA of Close), not silently
        fall back to MediaExp(N, Close) itself."""
        source = """
        Var vDouble, vEmaOfDouble, vEmaOfClose : Float;
        Begin
            vDouble := Close * 2;
            vEmaOfDouble := MediaExp(5, vDouble);
            vEmaOfClose := MediaExp(5, Close);
        End.
        """
        candles = _price_bars([100, 102, 101, 105, 108, 110, 107, 112, 115, 111])
        rt = _run_bars(source, candles)
        scope = rt.env.scopes[0]
        ema_double = scope.get("vemaofdouble")
        ema_close = scope.get("vemaofclose")
        assert ema_double is not None and ema_close is not None
        # Must track vDouble (~2x EMA of Close), not collapse onto the
        # EMA of Close itself (the pre-fix bug's exact failure mode).
        assert ema_double != ema_close
        ratio = ema_double / ema_close
        assert Decimal("1.9") < ratio < Decimal("2.1"), (
            f"MediaExp(5, vDouble) deveria ser ~2x MediaExp(5, Close), "
            f"mas a razao foi {ratio} - sinal de que caiu de volta no Close"
        )

    def test_media_over_custom_var_tracks_that_var_not_close(self) -> None:
        """Same fallback risk, simple moving average (Media) instead of
        exponential (MediaExp).

        The average INCLUDES the value assigned to the Var on this very
        bar - Media(3, vDouble) at the last bar averages that bar's own
        220 together with the two before it, exactly as
        Media(3, Close) would.

        This assertion was previously inverted: it expected the average
        of the PRIOR 3 bars, on the reasoning that custom Vars are only
        pushed into _series at the END of on_bar() and that the
        resulting one-bar lag was consistent with Variavel[1]. That
        rationale was internal-consistency reasoning and is now
        disproven by a real Profit Pro run: on a live WINV26 daily
        chart,

            vX := Close;
            Plot(Media(3, vX) - Media(3, Close));

        plots a flat 0,00 on every bar. Profit Pro includes the current
        bar, so the lag was a silent wrong answer. NTSLRuntime.
        _var_backed_series() now serves these Serie references from a
        shadow buffer that carries this bar's value; Variavel[N]
        indexing keeps its own end-of-bar storage and is unaffected.
        """
        source = """
        Var vDouble, vSmaOfDouble : Float;
        Begin
            vDouble := Close * 2;
            vSmaOfDouble := Media(3, vDouble);
        End.
        """
        candles = _price_bars([100, 102, 101, 105, 108, 110])
        rt = _run_bars(source, candles)
        scope = rt.env.scopes[0]
        # Closes 105,108,110 -> vDouble 210,216,220, including this bar.
        assert scope.get("vsmaofdouble") == (
            Decimal("210") + Decimal("216") + Decimal("220")
        ) / 3

    def test_media_over_custom_var_matches_same_media_over_close(self) -> None:
        """The parity the real Profit Pro chart showed: with vX := Close,
        Media(N, vX) and Media(N, Close) must be identical every bar.
        This is the direct regression guard for the shadow-buffer fix in
        NTSLRuntime._var_backed_series()."""
        source = """
        Var vX, vMediaVar, vMediaClose, vEmaVar, vEmaClose : Float;
        Begin
            vX := Close;
            vMediaVar := Media(3, vX);
            vMediaClose := Media(3, Close);
            vEmaVar := MediaExp(4, vX);
            vEmaClose := MediaExp(4, Close);
        End.
        """
        candles = _price_bars([100, 102, 101, 105, 108, 110, 107, 112])
        rt = _run_bars(source, candles)
        scope = rt.env.scopes[0]
        assert scope.get("vmediavar") == scope.get("vmediaclose")
        assert scope.get("vemavar") == scope.get("vemaclose")

    def test_highest_over_custom_var_tracks_that_var_not_close(self) -> None:
        source = """
        Var vDouble, vHighestDouble : Float;
        Begin
            vDouble := Close * 2;
            vHighestDouble := Highest(vDouble, 3);
        End.
        """
        candles = _price_bars([100, 102, 101, 105, 108, 103])
        rt = _run_bars(source, candles)
        scope = rt.env.scopes[0]
        # Highest of the last 3 closes (101,105,108)*2 -> 216
        assert scope.get("vhighestdouble") == Decimal("216")

    def test_series_arg_still_resolves_bare_close_directly(self) -> None:
        """Regression guard: the fix must not disturb the original,
        already-correct behavior for the 5 built-in series names
        themselves."""
        source = """
        Var vEma : Float;
        Begin
            vEma := MediaExp(3, Close);
        End.
        """
        candles = _price_bars([100, 102, 101, 105, 108])
        rt = _run_bars(source, candles)
        assert rt.env.scopes[0].get("vema") is not None
        assert rt.env.scopes[0].get("vema") != Decimal("0")


class TestSeriesArgOverBuiltinTrueRange:
    """Rodada 63: the Rodada 34 fix above covers a user-declared Var
    passed as a series argument, but TrueRange is a zero-arg BUILT-IN
    (called bare, without parens, per NTSL convention) - it was in
    neither _KNOWN_SERIES_NAMES nor the global scope, so
    Media(N, TrueRange)/MediaExp(N, TrueRange) fell into the same
    Rodada-34 trap for a different reason: the bare identifier got
    evaluated to today's scalar True Range value, _get_price_series
    couldn't map that number back to any series, and silently used
    Close instead - Media(N, TrueRange) came out identical to
    Media(N, Close).

    Reproduced for real (estrategia_F.ntsl, WIN): its Keltner
    channel is Media(Close) +/- Media(TrueRange); with the fallback,
    Media(TrueRange) collapsed onto Media(Close), so the lower band
    (Media(Close) - Media(TrueRange)) came out to exactly 0 - and the
    very next BuyLimit(0) crashed with "Limit price must be positive"."""

    def test_media_over_truerange_tracks_a_small_range_not_the_price_level(self) -> None:
        """Media(N, TrueRange) must stay near the bars' own H-L range
        (tiny here), never collapse onto Media(N, Close) (the price
        level, ~100+) - the pre-fix bug's exact failure mode."""
        source = """
        Var vMediaTR, vMediaClose : Float;
        Begin
            vMediaTR := Media(3, TrueRange);
            vMediaClose := Media(3, Close);
        End.
        """
        candles = _price_bars([100, 102, 101, 105, 108, 103])
        rt = _run_bars(source, candles)
        scope = rt.env.scopes[0]
        media_tr = scope.get("vmediatr")
        media_close = scope.get("vmediaclose")
        assert media_tr is not None and media_close is not None
        assert media_tr != media_close, (
            "Media(N, TrueRange) collapsed onto Media(N, Close) - the "
            "exact Rodada 63 regression"
        )
        assert media_tr < Decimal("10"), (
            f"Media(N, TrueRange) should stay near the bars' own tiny "
            f"H-L range, got {media_tr} (price-level magnitude suggests "
            f"it fell back to Close)"
        )

    def test_mediaexp_over_truerange_also_tracks_the_range(self) -> None:
        """Same fallback risk via the exponential-average path."""
        source = """
        Var vEmaTR : Float;
        Begin
            vEmaTR := MediaExp(3, TrueRange);
        End.
        """
        candles = _price_bars([100, 102, 101, 105, 108, 103])
        rt = _run_bars(source, candles)
        ema_tr = rt.env.scopes[0].get("vematr")
        assert ema_tr is not None
        assert ema_tr < Decimal("10"), (
            f"MediaExp(N, TrueRange) should stay near the bars' own tiny "
            f"H-L range, got {ema_tr}"
        )


class TestAdxExplicitZeroMedia:
    """Rodada 64: ADX(Periodo, Media) hit a defensive
    "period<=0 or media<=0: return 0" guard for an explicit Media=0 -
    the SAME treatment as a genuinely invalid Periodo, even though the
    call dispatcher (_build_call_args/_eval_function_call) already
    treats an OMITTED Media argument as "same as Periodo". A real ADX
    is essentially never exactly 0 over live market data, so the flat-0
    result silently defeated any "ADX < limite" entry filter (0
    satisfies any positive upper bound) instead of genuinely computing.

    Reproduced for real (estrategia_C.ntsl, WIN 15min,
    2026-05-15): the script calls ADX(14, 0) and gates every entry on
    "ADX < 20" - with the bug every gate passed trivially and the day
    traded 7 times; computed properly (Media defaulting to the
    14-bar Periodo, matching the omitted-argument convention) the real
    ADX climbs into the 20s-50s for most of the day and the filter
    correctly blocks every entry, for a real 0 trades that day -
    matching BOTH a real Profit Pro replay and its own backtest engine
    for the exact same script/day/data, neither of which traded
    either."""

    @staticmethod
    def _trending_candles(n: int = 40) -> List[Candle]:
        """Clean uptrend - higher highs, higher lows every bar - so a
        correctly-computed ADX(14, 14) is a real, well-above-zero
        number, not just "not exactly 0 by luck"."""
        result = []
        for i in range(n):
            base = 100 + i * 3
            result.append(_make_candle(o=base, h=base + 2, l=base - 2, c=base, idx=i))
        return result

    def test_explicit_media_zero_is_not_a_flat_zero_on_trending_data(self) -> None:
        source = """
        Var vADXZero : Float;
        Begin
            vADXZero := ADX(14, 0);
        End.
        """
        candles = self._trending_candles()
        rt = _run_bars(source, candles)
        adx_zero = rt.env.scopes[0].get("vadxzero")
        assert adx_zero is not None
        assert adx_zero > Decimal("5"), (
            f"ADX(14, 0) on a clean uptrend must be a real, well-above-zero "
            f"reading, got {adx_zero} - looks like the media<=0 guard fired "
            f"and returned a flat 0"
        )

    def test_explicit_media_zero_matches_media_equal_to_period(self) -> None:
        """The dispatcher already treats an OMITTED Media as "same as
        Periodo" - an explicit 0 must get the identical result, not a
        different (flat-0) code path."""
        source = """
        Var vADXZero, vADXFull : Float;
        Begin
            vADXZero := ADX(14, 0);
            vADXFull := ADX(14, 14);
        End.
        """
        candles = self._trending_candles()
        rt = _run_bars(source, candles)
        adx_zero = rt.env.scopes[0].get("vadxzero")
        adx_full = rt.env.scopes[0].get("vadxfull")
        assert adx_zero is not None and adx_full is not None
        assert adx_zero == adx_full, (
            f"ADX(14, 0) should equal ADX(14, 14) (explicit Media=0 "
            f"defaults to Periodo, same as an omitted Media argument) - "
            f"got {adx_zero} vs {adx_full}"
        )


class TestAdxHasNoReseedDriftBetweenBars:
    """Rodada 67: DI+/DI- (and ADX, which smooths DI+/DI- again) used to
    be recomputed from a FRESH, window-sliced copy of the raw
    +DM/-DM/TR history on every call - correct in isolation, but
    _wilder_ma's O(1)/bar incremental cache lives on the SeriesBuffer
    OBJECT itself, so a fresh object every call always missed it and
    fell back to a full recompute that RESEEDS from whatever happened
    to be the oldest element of THAT bar's own sliding window - a
    reseed point that drifts forward by one bar every single call. That
    is not a true Wilder average: a real one can move by at most
    100/Periodo per bar (DX is bounded to [0,100], and the Wilder step
    is alpha*(dx_new-old) with alpha=1/Periodo), but the reseed-drift
    version could swing far more.

    Reproduced for real (estrategia_B.ntsl, WIN 15min,
    2026-04-17): ADX(14,0) jumped from 34.9 to 21.1 in ONE bar (13.8
    points, nearly double the ~7.1-point theoretical ceiling for
    Periodo=14) - impossible for a genuine Wilder recursion. Fixed by
    reading the SAME persistent __dm_plus__/__dm_minus__/__true_range__
    buffers on_bar() pushes once per bar directly into _wilder_ma, so
    its cache engages and DI+/DI-/ADX become true, continuously-carried
    averages with no reseed drift - and, incidentally, O(1)/bar instead
    of O(window)/bar."""

    @staticmethod
    def _volatile_candles(n: int = 60) -> List[Candle]:
        """Choppy, alternating-direction bars - the kind of data where a
        reseed-drift bug shows up as an outsized single-bar ADX swing;
        a genuine Wilder average stays within its per-bar ceiling
        regardless."""
        import random
        rng = random.Random(42)
        result = []
        price = 100.0
        for i in range(n):
            price += rng.uniform(-3, 3)
            h = price + abs(rng.uniform(0, 2))
            l = price - abs(rng.uniform(0, 2))
            result.append(_make_candle(o=price, h=h, l=l, c=price, idx=i))
        return result

    def test_adx_never_exceeds_its_theoretical_per_bar_ceiling(self) -> None:
        period = 14
        candles = self._volatile_candles()
        ast = _compile("""
        Var vADX : Float;
        Begin
            vADX := ADX(14, 0);
        End.
        """)
        rt = NTSLRuntime(ast, RuntimeConfig())
        values = []
        for c in candles:
            rt.on_bar(c)
            values.append(rt.env.scopes[0].get("vadx"))

        ceiling = Decimal(100) / Decimal(period)
        violations = [
            (i, values[i - 1], values[i])
            for i in range(1, len(values))
            if values[i - 1] is not None and values[i] is not None
            and abs(values[i] - values[i - 1]) > ceiling + Decimal("0.01")
        ]
        assert not violations, (
            f"ADX moved more than its theoretical per-bar ceiling "
            f"({ceiling:.2f}) at least once - a genuine Wilder average "
            f"cannot do that (DX is bounded to [0,100]): {violations[:3]}"
        )


class TestSlowStochasticIsNotSlowK:
    """Rodada 66: SlowStochastic(Periodo, PeriodoMedia, TipoMedia) -
    manual NTSL (Nelogica) 19.118, a DIFFERENT, 3-parameter function from SlowK
    (21.37's single-Periodo, fixed-3-bar-simple-average calculation, a
    separate manual chapter) - "PeriodoMedia e TipoMedia sao opcionais,
    caso nao sejam determinados, serao utilizados os valores 14 e 1
    respectivamente" (14-bar EXPONENTIAL smoothing of raw %K by
    default). This used to alias straight to SlowK's own 3-bar simple
    average - a much more reactive/twitchy signal that crosses extreme
    thresholds (e.g. an entry gate's "< 30" / "> 70") far more often
    than the documented 14-bar EMA smoothing does.

    Reproduced for real (estrategia_B.ntsl, WIN 15min, the
    same 4-month period the user ran through Profit Pro's own automated
    backtest): the script gates every entry on SlowStochastic(14)
    crossing 30/70 - with the SlowK substitution South Krenak traded 129
    times; fixed, 101 times. Real Profit Pro traded zero times over the
    same period, so this fix narrows but does not fully close that gap -
    flagged honestly as a real, partial improvement, not a complete
    explanation."""

    @staticmethod
    def _spiky_candles(n: int = 30) -> List[Candle]:
        """Base price with a brief, sharp spike up around bar 15 then
        back down - raw %K swings hard on the spike bars. A twitchy
        3-bar average (SlowK) and a slow 14-bar EMA (SlowStochastic's
        default) must diverge noticeably here."""
        result = []
        for i in range(n):
            base = 100.0
            if 14 <= i <= 16:
                base = 120.0
            result.append(_make_candle(o=base, h=base + 1, l=base - 1, c=base, idx=i))
        return result

    def test_slowstochastic_default_media_differs_from_slowk(self) -> None:
        source = """
        Var vSlowStoch, vSlowK : Float;
        Begin
            vSlowStoch := SlowStochastic(5);
            vSlowK := SlowK(5);
        End.
        """
        candles = self._spiky_candles()
        rt = _run_bars(source, candles)
        slow_stoch = rt.env.scopes[0].get("vslowstoch")
        slow_k = rt.env.scopes[0].get("vslowk")
        assert slow_stoch is not None and slow_k is not None
        assert slow_stoch != slow_k, (
            "SlowStochastic(5) (14-bar EMA default smoothing) must not "
            f"collapse onto SlowK(5)'s fixed 3-bar average - both came "
            f"out {slow_stoch}"
        )

    def test_slowstochastic_explicit_defaults_match_omitted(self) -> None:
        """The manual documents PeriodoMedia=14, TipoMedia=1 as the
        defaults when omitted - an explicit (14, 1) must give the
        identical result."""
        source = """
        Var vOmitted, vExplicit : Float;
        Begin
            vOmitted := SlowStochastic(5);
            vExplicit := SlowStochastic(5, 14, 1);
        End.
        """
        candles = self._spiky_candles()
        rt = _run_bars(source, candles)
        omitted = rt.env.scopes[0].get("vomitted")
        explicit = rt.env.scopes[0].get("vexplicit")
        assert omitted is not None and explicit is not None
        assert omitted == explicit, (
            f"SlowStochastic(5) should equal SlowStochastic(5, 14, 1) - "
            f"got {omitted} vs {explicit}"
        )


# ---------------------------------------------------------------------------
# Time() format (Rodada 68)
# ---------------------------------------------------------------------------

class TestTimeIsHHMMNotHHMMSS:
    """Time() (manual NTSL (Nelogica) 15.45) was previously implemented
    as HHMMSS, the only NTSL time function with a seconds component -
    every other one that documents a format (CurrentTime 15.13,
    LastCalcTime 15.27) is HHMM, and TimeToMinutes's own XTime->minutes
    conversion (15.47) assumes HHMM too. Under HHMMSS, ``Time() < 1700``
    (the standard "horario de encerramento" idiom used throughout
    ) is structurally always false during real trading
    hours (Time() >= 90000 > any 4-digit constant) - confirmed wrong by a
    real Profit Pro automated backtest of estrategia_A.ntsl
    showing 543 real trades on the exact same unmodified Time()-gated
    code, which HHMMSS makes impossible."""

    def test_time_matches_current_time_format_at_same_instant(self) -> None:
        source = """
        Var vTime, vCurrentTime : Integer;
        Begin
            vTime := Time;
            vCurrentTime := CurrentTime;
        End.
        """
        rt = _run_bars(source, [_candle_at(10, 30)])
        assert rt.env.scopes[0].get("vtime") == Decimal("1030")
        assert rt.env.scopes[0].get("vtime") == rt.env.scopes[0].get("vcurrenttime")

    def test_time_gate_against_4digit_hhmm_constant_can_be_true(self) -> None:
        """The exact idiom every strategy in testar/ uses to gate entries."""
        source = """
        Input
          Horario_Encerramento(1700);
        Var vGateOpen, vGateClosed : Boolean;
        Begin
            if Time < Horario_Encerramento then vGateOpen := True;
        End.
        """
        rt = _run_bars(source, [_candle_at(10, 30)])
        assert rt.env.scopes[0].get("vgateopen") is True

        rt2 = _run_bars(source, [_candle_at(17, 30)])
        assert rt2.env.scopes[0].get("vgateopen") is not True


# ---------------------------------------------------------------------------
# Boolean Var[N] history indexing
# ---------------------------------------------------------------------------

class TestBooleanVarHistory:
    """on_bar()'s end-of-bar history push (right after _exec_block, see
    "Record this bar's value of every global variable") only forwarded
    values that were already ``Decimal`` to _push_series - a Boolean
    var's runtime value is Python ``bool``, not ``Decimal``, so it was
    silently skipped every single bar and its _series buffer stayed
    permanently empty. BoolVar[0] (today, read straight from env, no
    _series involved) worked fine, but BoolVar[N] for any N>=1 always
    read back the buffer's empty-series fallback (0/false) regardless
    of what the var actually held N bars ago - found while building a
    user's NTSL strategy that needed 'has this Boolean condition held
    for N consecutive bars', a for-loop over BoolVar[i] that silently
    always evaluated to "condition failed" as soon as N>=2."""

    def test_bool_var_one_bar_back_reflects_actual_history_not_zero(self) -> None:
        # Reads sempreTrue[1] inside a comparison (not a direct
        # Bool-to-Bool assignment) - the same shape the type checker
        # already accepts elsewhere (e.g. `if x[i] = false then ...`),
        # keeping this test isolated to the runtime storage bug rather
        # than any separate static-typing question about what type
        # BoolVar[N] statically infers as in an assignment context.
        source = """
        Var sempreTrue : Boolean;
        Var v1 : Integer;
        Begin
            sempreTrue := Close > 0;
            if sempreTrue[1] = true then v1 := 1 else v1 := 0;
        End.
        """
        candles = _price_bars([100, 102, 101])
        rt = _run_bars(source, candles)
        # Every bar's Close > 0, so sempreTrue was True last bar too -
        # the pre-fix bug returned Decimal("0") (falsy) here regardless.
        assert rt.env.scopes[0].get("v1") == Decimal("1")

    def test_bool_var_history_tracks_a_value_that_actually_changes(self) -> None:
        """Not just "not stuck at the empty-series default" - must track
        the var's real bar-to-bar history, alternating true bars for a
        false bar 1 step back."""
        source = """
        Var subiu : Boolean;
        Var subiuUmaAtras : Integer;
        Begin
            subiu := Close > Close[1];
            if subiu[1] = true then subiuUmaAtras := 1 else subiuUmaAtras := 0;
        End.
        """
        # Closes: 100 -> 105 (up) -> 103 (down) -> 110 (up)
        candles = _price_bars([100, 105, 103, 110])
        rt = _run_bars(source, candles)
        # Last bar (110): subiu=True (110>103). One bar back (103<105
        # so subiu was False that bar) -> subiuUmaAtras must read 0.
        assert rt.env.scopes[0].get("subiuumaatras") == Decimal("0")

    def test_sustained_true_streak_via_loop_over_bool_history(self) -> None:
        """The exact real-world pattern this bug broke: a for-loop
        checking BoolVar[i] held True for several consecutive bars."""
        source = """
        Var i : Integer;
        Var sempreTrue, sustentado : Boolean;
        Begin
            sempreTrue := Close > 0;
            sustentado := true;
            for i := 0 to 2 do
            begin
                if sempreTrue[i] = false then sustentado := false;
            end;
        End.
        """
        candles = _price_bars([100, 102, 101, 105, 108])
        rt = _run_bars(source, candles)
        # sempreTrue holds every bar, so by the time 3 bars of history
        # exist, the streak must read as sustained - pre-fix this was
        # unconditionally False forever (bars 1/2 always misread as 0).
        assert bool(rt.env.scopes[0].get("sustentado")) is True


class TestAccentedBuiltinName:
    """Rodada 52: a user's live strategy called ``Média(...)`` (with
    the Portuguese accent) and confirmed it compiles and runs
    unmodified in real Profit Pro. The manual's own function name is
    unaccented (manual NTSL (Nelogica) 16191), but the real compiler
    tolerates the accented spelling as a synonym. South Krenak previously
    rejected it at compile time with "Undefined function: 'Média'"
    (S013)."""

    def test_media_com_acento_compiles(self) -> None:
        source = """
        Var mean : Float;
        Begin
            mean := Média(3, Close);
        End.
        """
        candles = _price_bars([100, 102, 101, 105, 108, 110])
        rt = _run_bars(source, candles)
        assert rt.env.scopes[0].get("mean") is not None

    def test_media_com_acento_matches_media_sem_acento(self) -> None:
        """Not just "doesn't error" - must compute the identical
        result, proving the fix also reaches _build_call_args' series-
        argument detection (Media's price-Serie arg), not just the
        dispatcher's function-name matching."""
        candles = _price_bars([100, 102, 101, 105, 108, 110, 107])
        rt_acento = _run_bars(
            "Var mean : Float; Begin mean := Média(3, Close); End.",
            candles,
        )
        rt_sem = _run_bars(
            "Var mean : Float; Begin mean := Media(3, Close); End.",
            candles,
        )
        assert rt_acento.env.scopes[0].get("mean") == rt_sem.env.scopes[0].get("mean")

    def test_media_com_acento_over_custom_var_tracks_that_var(self) -> None:
        """The trickiest part of the fix: the accented spelling must
        still be recognized as one of the functions that takes a price
        Serie argument (see TestSeriesArgOverCustomVar above), or a
        custom Var argument would silently fall back to Close."""
        source = """
        Var vDouble, vSmaOfDouble : Float;
        Begin
            vDouble := Close * 2;
            vSmaOfDouble := Média(3, vDouble);
        End.
        """
        candles = _price_bars([100, 102, 101, 105, 108, 110])
        rt = _run_bars(source, candles)
        # Includes this bar's own vDouble (220) - see
        # TestSeriesArgOverCustomVar::
        # test_media_over_custom_var_tracks_that_var_not_close for the
        # real Profit Pro evidence behind this expectation.
        assert rt.env.scopes[0].get("vsmaofdouble") == (
            Decimal("210") + Decimal("216") + Decimal("220")
        ) / 3

    def test_unrelated_typo_still_rejected(self) -> None:
        """Regression guard: the fix must not make the compiler
        tolerant of genuinely undefined function names."""
        source = """
        Var mean : Float;
        Begin
            mean := NaoExiste(3, Close);
        End.
        """
        lexer = Lexer(source)
        tokens = lexer.tokenize()
        parser = Parser(tokens, lexer.diagnostics)
        ast = parser.parse_program()
        SemanticAnalyzer(lexer.diagnostics).analyze(ast)
        assert lexer.diagnostics.has_errors()


class TestIndexingArbitraryExpressions:
    """Rodada 42: real NTSL scripts commonly index a direct indicator
    call without an intermediate Var (e.g. RSI(14)[1],
    TopBottomDetector(3)[2]) - a genuine, idiomatic pattern (see a real
    user script, "SANTO", the development history). Before
    this fix, SeriesAccessExpression only handled a plain identifier
    (Var or built-in series) as its indexed base; anything else (a
    FunctionCallExpression) fell through to `series_name=str(expr)` -
    stringifying the AST node itself into a garbage lookup key, always
    failing semantic analysis with "Undefined series or variable:
    'FunctionCallExpression(...)'"."""

    def test_indexing_a_direct_indicator_call_compiles_and_runs(self) -> None:
        """The exact failure mode: indexing a builtin call with no Var
        in between used to be a compile-time error."""
        source = """
        Var v : Float;
        Begin
            v := Highest(Close, 3)[1];
        End.
        """
        candles = _price_bars([10, 20, 30, 40, 50])
        rt = _run_bars(source, candles)
        # Must not be the fallback zero (the historical read genuinely
        # resolved to something).
        assert rt.env.scopes[0].get("v") != Decimal("0")

    def test_indexed_call_returns_the_PRIOR_bar_value_not_the_current_one(self) -> None:
        """Proves this is a real per-bar history, not just "doesn't
        crash": with strictly increasing closes, Highest(Close, 3) on
        any given bar equals that bar's own Close (nothing beats a
        fresh high). So [1] on the LAST bar must equal the SECOND-TO-
        LAST bar's Close (40), not the last bar's own Close (50) and
        not 0."""
        source = """
        Var v : Float;
        Begin
            v := Highest(Close, 3)[1];
        End.
        """
        candles = _price_bars([10, 20, 30, 40, 50])
        rt = _run_bars(source, candles)
        assert rt.env.scopes[0].get("v") == Decimal("40")

    def test_offset_zero_on_indexed_call_is_the_current_bar(self) -> None:
        source = """
        Var v : Float;
        Begin
            v := Highest(Close, 3)[0];
        End.
        """
        candles = _price_bars([10, 20, 30, 40, 50])
        rt = _run_bars(source, candles)
        assert rt.env.scopes[0].get("v") == Decimal("50")

    def test_repeated_reference_same_bar_does_not_double_advance_history(self) -> None:
        """Referencing the SAME call-site's [N] more than once in one
        bar (e.g. `X > X[1]` appearing twice, or via And-chained
        conditions) must not push two history entries for one bar -
        that would silently shift every offset by however many times
        it's referenced that bar."""
        source = """
        Var v1, v2 : Float;
        Begin
            v1 := Highest(Close, 3)[1];
            v2 := Highest(Close, 3)[1];
        End.
        """
        candles = _price_bars([10, 20, 30, 40, 50])
        rt = _run_bars(source, candles)
        scope = rt.env.scopes[0]
        assert scope.get("v1") == Decimal("40")
        assert scope.get("v2") == Decimal("40")


class TestTopBottomDetector:
    """Rodada 42: TopBottomDetector (manual NTSL (Nelogica) 19.135)
    was registered for type-checking with a 0-argument signature even
    though the manual documents `TopBottomDetector(Periodo: Integer):
    Float` and had NO runtime dispatch case at all - any script calling
    it with the documented period argument failed to compile
    ("expects 0-0 arguments, got 1"). This is a best-effort
    reconstruction (the manual describes the function's purpose in
    prose, not its formula) - these tests cover the implemented
    contract, not bit-exact fidelity to real Profit Pro output."""

    def test_compiles_and_runs_with_a_period_argument(self) -> None:
        source = """
        Var v : Float;
        Begin
            v := TopBottomDetector(3);
        End.
        """
        candles = _price_bars([10, 20, 30, 40, 50, 40, 30])
        rt = _run_bars(source, candles)
        assert rt.env.scopes[0].get("v") is not None

    def test_new_period_high_becomes_the_tracked_value(self) -> None:
        """A strictly rising Close means every bar's High is a fresh
        period-high, so the tracked value should be the latest bar's
        own High."""
        source = """
        Var v : Float;
        Begin
            v := TopBottomDetector(3);
        End.
        """
        candles = _price_bars([10, 20, 30, 40, 50])
        rt = _run_bars(source, candles)
        # _price_bars sets High = Close + 1
        assert rt.env.scopes[0].get("v") == Decimal("51")

    def test_different_periods_track_independently(self) -> None:
        """A script calling TopBottomDetector(2) and TopBottomDetector(3)
        needs two independent trackers, not one shared value."""
        source = """
        Var v2, v3 : Float;
        Begin
            v2 := TopBottomDetector(2);
            v3 := TopBottomDetector(3);
        End.
        """
        candles = _price_bars([10, 20, 30, 40, 50])
        rt = _run_bars(source, candles)
        scope = rt.env.scopes[0]
        assert scope.get("v2") is not None
        assert scope.get("v3") is not None


class TestSqrtNegative:
    """Sqrt de valor negativo devolve 0 em vez de estourar.

    Regressao de um caso real: estrategia_H.ntsl calcula o desvio-padrao
    como Sqrt(E[X*X] - E[X]*E[X]). Com WIN a ~140.000 os dois termos
    ficam na casa de 2e10 e a diferenca sai levemente negativa por
    cancelamento catastrofico, mesmo com a variancia real positiva.
    Decimal.sqrt() levantava InvalidOperation e abortava o backtest
    inteiro nas duas timeframes; o Profit Pro real nao mata a estrategia
    por causa disso.
    """

    def test_sqrt_negativo_devolve_zero(self) -> None:
        """Sqrt(-4) devolve 0 sem levantar InvalidOperation."""
        source = "var x : Float; begin x := Sqrt(0 - 4); end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == Decimal("0")

    def test_sqrt_positivo_inalterado(self) -> None:
        """O caminho normal segue exato."""
        source = "var x : Float; begin x := Sqrt(9); end"
        rt = _run_bars(source, [_make_candle(10, 11, 9, 10)])
        assert rt.env.lookup("x") == Decimal("3")

    def test_variancia_degenerada_nao_aborta(self) -> None:
        """A forma E[X*X] - E[X]*E[X] com precos grandes nao derruba a run."""
        source = (
            "var media, mediaq, dp : Float; begin "
            "media := Media(5, Close); "
            "mediaq := media * media; "
            "dp := Sqrt(mediaq - media * media); "
            "end"
        )
        rt = _run_bars(source, _price_bars([140000 + i for i in range(10)]))
        assert rt.env.lookup("dp") == Decimal("0")


class TestHiloActivatorIncremental:
    """HiloActivator carregado barra a barra em vez de recalculado inteiro.

    Regressao de um caso real: estrategia_K.ntsl (Aproximacao do HiLo, do
    volume 5 do Manual de Setups) chama HiloActivator uma vez por barra.
    _hilo_activator_lines refazia a caminhada da serie inteira - e
    reconstruia duas medias moveis completas - a cada chamada, o que
    deixa um backtest O(barras^2): as outras 14 estrategias do mesmo lote
    rodaram em 5-10s cada nas 2.282 barras do WINV26 15min e essa nao
    terminou em 10 minutos. O mesmo defeito ja tinha sido corrigido para
    o MACD (ver _macd_lines).

    O que estes testes fixam: os numeros nao podem mudar. O caminho
    incremental tem que devolver exatamente o que o recomputo integral
    devolvia - conferido tambem fora do teste unitario, chamada a chamada
    sobre 400 barras reais de WINV26 (375 chamadas, 0 diferencas, ~20x
    mais rapido; a razao cresce com o numero de barras).
    """

    @staticmethod
    def _sem_cache(rt, periodo: int):
        """Forca o ramo do recomputo integral - o comportamento antigo."""
        disp = rt._builtins if hasattr(rt, "_builtins") else None
        return disp

    def test_valor_bate_com_recomputo_integral(self) -> None:
        """Com cache e sem cache dao o mesmo valor em toda barra."""
        from engine.ntsl.runtime import BuiltinDispatcher

        source = (
            "var h : Float; begin h := HiloActivator(5); end"
        )
        precos = [100 + (i % 7) * 3 - (i % 5) * 2 for i in range(60)]
        candles = _price_bars(precos)

        original = BuiltinDispatcher._hilo_activator_lines
        com, sem = [], []

        def grava_com(self, periodo):
            v = original(self, periodo)
            com.append((str(v[0]), str(v[1])))
            return v

        def grava_sem(self, periodo):
            close = self.runtime._get_series("close")
            close.recursive_ma_cache.pop(("hilo", periodo), None)
            v = original(self, periodo)
            close.recursive_ma_cache.pop(("hilo", periodo), None)
            sem.append((str(v[0]), str(v[1])))
            return v

        try:
            BuiltinDispatcher._hilo_activator_lines = grava_com
            _run_bars(source, candles)
            BuiltinDispatcher._hilo_activator_lines = grava_sem
            _run_bars(source, candles)
        finally:
            BuiltinDispatcher._hilo_activator_lines = original

        assert len(com) == len(sem)
        assert com  # o script chamou mesmo
        assert com == sem

    def test_duas_chamadas_na_mesma_barra_concordam(self) -> None:
        """|0| e |1| na mesma barra leem o mesmo estado cacheado."""
        source = (
            "var a, b, t : Float; begin "
            "a := HiloActivator(5); "
            "b := HiloActivator(5); "
            "t := HiloActivator(5)|1|; "
            "end"
        )
        precos = [100 + (i % 9) * 2 for i in range(40)]
        rt = _run_bars(source, _price_bars(precos))
        assert rt.env.lookup("a") == rt.env.lookup("b")
        assert rt.env.lookup("t") in (Decimal("0"), Decimal("1"))

    def test_historico_curto_nao_usa_cache(self) -> None:
        """Antes de periodo+1 barras devolve o fechamento, como antes."""
        source = "var h : Float; begin h := HiloActivator(20); end"
        rt = _run_bars(source, _price_bars([100, 101, 102]))
        assert rt.env.lookup("h") == Decimal("102")

    def test_nao_reconstroi_a_serie_a_cada_barra(self) -> None:
        """O teste que falha contra a versao antiga.

        _ma_series_by_type e o que custa: ele monta a media movel da
        serie INTEIRA. Na versao antiga era chamado duas vezes por barra
        (High e Low), o que da o O(barras^2). Com o estado carregado
        adiante ele so roda no primeiro calculo; depois disso cada barra
        e um passo O(1) que usa _ma_by_type, escalar.
        """
        from engine.ntsl.runtime import BuiltinDispatcher

        source = "var h : Float; begin h := HiloActivator(5); end"
        candles = _price_bars([100 + (i % 7) * 3 for i in range(60)])

        original = BuiltinDispatcher._ma_series_by_type
        chamadas = []

        def conta(self, *a, **k):
            chamadas.append(1)
            return original(self, *a, **k)

        try:
            BuiltinDispatcher._ma_series_by_type = conta
            _run_bars(source, candles)
        finally:
            BuiltinDispatcher._ma_series_by_type = original

        # 2 chamadas (High e Low) na primeira barra util, e nenhuma depois.
        # Na versao antiga seriam 2 por barra elegivel, mais de 100 no total.
        assert len(chamadas) <= 4, (
            "a serie esta sendo reconstruida a cada barra: %d chamadas"
            % len(chamadas))


class TestTriAverageJanelaLimitada:
    """TriAverage calculado na janela que precisa, nao no historico todo.

    Regressao de um caso real: estrategia_G.ntsl chama TriAverage
    tres vezes por barra. _tri_average montava a serie de medias inteira
    a cada chamada via _ma_series_by_type, que por si so ja e O(bars^2)
    (para cada offset materializa uma sub-serie de todas as barras
    restantes). Uma vez por barra isso da O(bars^3): a estrategia ficou
    mais de DUAS HORAS numa unica run de 22.025 barras do WINFUT sem
    terminar, enquanto as 35 anteriores do mesmo lote levaram 101s em
    media. Mesma classe de bug ja corrigida em _macd_lines, _trix
    (via _get_persistent_ma_level) e _hilo_activator_lines.

    A media triangular e SEM ESTADO - media de media sobre janela fixa -
    entao, ao contrario da cadeia do TRIX, nao precisa de buffer
    persistente nem de cache: basta ler as n1+n2-1 barras mais recentes.
    Os numeros tem que continuar identicos, o que foi conferido fora do
    teste unitario contra a implementacao antiga em 7 periodos e ~2.000
    comparacoes, com 0 diferencas e 754x de ganho ja em 300 barras.
    """

    @staticmethod
    def _antigo(disp, series, period):
        """A implementacao anterior, para comparacao direta."""
        if period <= 0 or series.bar_count < period:
            return Decimal("0")
        n1 = period // 2 + 1
        n2 = (period // 2 + 1) if period % 2 == 0 else (period + 1) // 2
        sma_series = disp._ma_series_by_type(series, n1, 0, series.bar_count)
        return disp._ma_by_type(sma_series, n2, 0)

    def test_bate_com_a_implementacao_anterior(self) -> None:
        """Periodos par e impar, em varios tamanhos de historico."""
        from engine.ntsl.runtime import BuiltinDispatcher, SeriesBuffer

        disp = BuiltinDispatcher.__new__(BuiltinDispatcher)
        precos = [Decimal(str(130000 + i * 7 + (i % 13) * 40 - (i % 7) * 55))
                  for i in range(120)]

        comparados = 0
        for periodo in (3, 4, 5, 8, 9, 12, 21):
            n1 = periodo // 2 + 1
            n2 = (periodo // 2 + 1) if periodo % 2 == 0 else (periodo + 1) // 2
            for fim in range(n1 + n2, len(precos)):
                buf = SeriesBuffer(name="close", values=list(precos[:fim + 1]))
                esperado = self._antigo(disp, buf, periodo)
                obtido = disp._tri_average(buf, periodo)
                assert obtido == esperado, (
                    "periodo %d, %d barras: %s != %s"
                    % (periodo, fim + 1, obtido, esperado))
                comparados += 1
        assert comparados > 500

    def test_nao_materializa_a_serie_inteira(self) -> None:
        """O teste que falha contra a versao antiga.

        _ma_series_by_type e o que custa. Depois da correcao o
        TriAverage nao o chama nenhuma vez.
        """
        from engine.ntsl.runtime import BuiltinDispatcher

        source = "var t : Float; begin t := TriAverage(Close, 9); end"
        candles = _price_bars([100 + (i % 11) * 4 for i in range(60)])

        original = BuiltinDispatcher._ma_series_by_type
        chamadas = []

        def conta(self, *a, **k):
            chamadas.append(1)
            return original(self, *a, **k)

        try:
            BuiltinDispatcher._ma_series_by_type = conta
            _run_bars(source, candles)
        finally:
            BuiltinDispatcher._ma_series_by_type = original

        assert not chamadas, (
            "TriAverage voltou a reconstruir a serie: %d chamadas"
            % len(chamadas))

    def test_historico_curto_devolve_zero(self) -> None:
        """Antes de n1+n2-1 barras nao ha janela suficiente."""
        source = "var t : Float; begin t := TriAverage(Close, 9); end"
        rt = _run_bars(source, _price_bars([100, 101, 102]))
        assert rt.env.lookup("t") == Decimal("0")
