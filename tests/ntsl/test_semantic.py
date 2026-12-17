"""Tests for the NTSL semantic analyzer (Sprint 11.4).

Covers type system, symbol tables, scope resolution, type checking,
function resolution, undefined symbols, unused variables, shadowing,
implicit casts, and compiler diagnostics (errors, warnings, hints).
"""
from __future__ import annotations

import pytest

from engine.ntsl import (
    DiagnosticCollector,
    Lexer,
    NTSLType,
    Parser,
    Scope,
    ScopeKind,
    SemanticAnalyzer,
    SymbolEntry,
    SymbolKind,
    SymbolTable,
    TypeCheckResult,
    TypeKind,
    type_from_name,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _analyze(source: str) -> tuple[DiagnosticCollector, SemanticAnalyzer]:
    """Analyze source and return (diagnostics, analyzer)."""
    lexer = Lexer(source)
    tokens = lexer.tokenize()
    parser = Parser(tokens, lexer.diagnostics)
    ast = parser.parse_program()
    analyzer = SemanticAnalyzer(lexer.diagnostics)
    analyzer.analyze(ast)
    return analyzer.diagnostics, analyzer


def _has_errors(diagnostics: DiagnosticCollector) -> bool:
    """Check if diagnostics has errors."""
    return diagnostics.has_errors()


def _error_codes(diagnostics: DiagnosticCollector) -> list[str]:
    """Extract error codes from diagnostics."""
    return [
        d.code for d in diagnostics.diagnostics
        if d.severity.name == "ERROR" and d.code
    ]


def _warning_codes(diagnostics: DiagnosticCollector) -> list[str]:
    """Extract warning codes from diagnostics."""
    return [
        d.code for d in diagnostics.diagnostics
        if d.severity.name == "WARNING" and d.code
    ]


def _hint_codes(diagnostics: DiagnosticCollector) -> list[str]:
    """Extract hint codes from diagnostics."""
    return [
        d.code for d in diagnostics.diagnostics
        if d.severity.name == "HINT" and d.code
    ]


# ---------------------------------------------------------------------------
# Type system tests
# ---------------------------------------------------------------------------

class TestTypeSystem:
    """Tests for the NTSL type system."""

    def test_float_type(self) -> None:
        """Float type is created correctly."""
        t = NTSLType.float_type()
        assert t.kind == TypeKind.FLOAT
        assert t.is_numeric
        assert not t.is_array
        assert not t.is_series

    def test_integer_type(self) -> None:
        """Integer type is created correctly."""
        t = NTSLType.integer_type()
        assert t.kind == TypeKind.INTEGER
        assert t.is_numeric

    def test_boolean_type(self) -> None:
        """Boolean type is created correctly."""
        t = NTSLType.boolean_type()
        assert t.kind == TypeKind.BOOLEAN
        assert not t.is_numeric

    def test_serie_type(self) -> None:
        """Serie type is created with Float element."""
        t = NTSLType.serie_type()
        assert t.kind == TypeKind.SERIE
        assert t.is_series
        assert t.element_type is not None
        assert t.element_type.kind == TypeKind.FLOAT

    def test_array_type(self) -> None:
        """Array type is created with element type."""
        elem = NTSLType.integer_type()
        t = NTSLType.array_type(elem, size=10)
        assert t.kind == TypeKind.ARRAY
        assert t.is_array
        assert t.element_type == elem
        assert t.array_size == 10

    def test_void_type(self) -> None:
        """Void type is created correctly."""
        t = NTSLType.void_type()
        assert t.kind == TypeKind.VOID
        assert t.is_void

    def test_error_type(self) -> None:
        """Error type sentinel is created correctly."""
        t = NTSLType.error_type()
        assert t.kind == TypeKind.ERROR
        assert t.is_error

    def test_unknown_type(self) -> None:
        """Unknown type is created correctly."""
        t = NTSLType.unknown_type()
        assert t.kind == TypeKind.UNKNOWN
        assert t.is_unknown

    def test_type_from_name_float(self) -> None:
        """type_from_name converts 'Float' to Float type."""
        t = type_from_name("Float")
        assert t.kind == TypeKind.FLOAT

    def test_type_from_name_integer(self) -> None:
        """type_from_name converts 'Integer' to Integer type."""
        t = type_from_name("Integer")
        assert t.kind == TypeKind.INTEGER

    def test_type_from_name_real(self) -> None:
        """type_from_name accepts 'Real' as alias for Float."""
        t = type_from_name("Real")
        assert t.kind == TypeKind.FLOAT

    def test_type_from_name_inteiro(self) -> None:
        """type_from_name accepts 'Inteiro' as alias for Integer."""
        t = type_from_name("Inteiro")
        assert t.kind == TypeKind.INTEGER

    def test_type_from_name_boolean(self) -> None:
        """type_from_name converts 'Boolean' to Boolean type."""
        t = type_from_name("Boolean")
        assert t.kind == TypeKind.BOOLEAN

    def test_type_from_name_booleano(self) -> None:
        """type_from_name accepts 'Booleano' as alias for Boolean."""
        t = type_from_name("Booleano")
        assert t.kind == TypeKind.BOOLEAN

    def test_type_from_name_serie(self) -> None:
        """type_from_name converts 'Serie' to Serie type."""
        t = type_from_name("Serie")
        assert t.kind == TypeKind.SERIE

    def test_type_from_name_string(self) -> None:
        """type_from_name converts 'String' to String type."""
        t = type_from_name("String")
        assert t.kind == TypeKind.STRING

    def test_type_from_name_unknown(self) -> None:
        """type_from_name returns Unknown for unrecognized names."""
        t = type_from_name("UnknownType")
        assert t.kind == TypeKind.UNKNOWN

    def test_type_from_name_case_insensitive(self) -> None:
        """type_from_name is case-insensitive."""
        assert type_from_name("FLOAT").kind == TypeKind.FLOAT
        assert type_from_name("float").kind == TypeKind.FLOAT

    def test_can_assign_same_type(self) -> None:
        """Same type assignment is allowed."""
        f = NTSLType.float_type()
        assert f.can_assign_from(NTSLType.float_type())

    def test_can_assign_int_to_float(self) -> None:
        """Integer to Float assignment is allowed (implicit cast)."""
        f = NTSLType.float_type()
        i = NTSLType.integer_type()
        assert f.can_assign_from(i)

    def test_can_assign_float_to_int(self) -> None:
        """Float to Integer assignment is allowed (truncation)."""
        i = NTSLType.integer_type()
        f = NTSLType.float_type()
        assert i.can_assign_from(f)

    def test_cannot_assign_bool_to_float(self) -> None:
        """Boolean to Float assignment is not allowed."""
        f = NTSLType.float_type()
        b = NTSLType.boolean_type()
        assert not f.can_assign_from(b)

    def test_error_type_can_assign_anything(self) -> None:
        """Error type allows any assignment (error recovery)."""
        err = NTSLType.error_type()
        assert err.can_assign_from(NTSLType.float_type())
        assert err.can_assign_from(NTSLType.boolean_type())

    def test_type_str_representation(self) -> None:
        """Type has a readable string representation."""
        assert str(NTSLType.float_type()) == "Float"
        assert str(NTSLType.integer_type()) == "Integer"
        assert str(NTSLType.boolean_type()) == "Boolean"
        assert str(NTSLType.void_type()) == "Void"


# ---------------------------------------------------------------------------
# Symbol table tests
# ---------------------------------------------------------------------------

class TestSymbolTable:
    """Tests for the symbol table and scope management."""

    def test_declare_and_lookup(self) -> None:
        """Declare a symbol and look it up."""
        table = SymbolTable()
        table.enter_scope(ScopeKind.GLOBAL, "global")
        entry = SymbolEntry(
            name="x",
            kind=SymbolKind.VARIABLE,
            ntsl_type=NTSLType.float_type(),
        )
        assert table.declare(entry) is True
        found = table.lookup("x")
        assert found is not None
        assert found.name == "x"

    def test_lookup_case_insensitive(self) -> None:
        """Symbol lookup is case-insensitive."""
        table = SymbolTable()
        table.enter_scope(ScopeKind.GLOBAL, "global")
        table.declare(SymbolEntry(
            name="MyVar",
            kind=SymbolKind.VARIABLE,
            ntsl_type=NTSLType.float_type(),
        ))
        assert table.lookup("myvar") is not None
        assert table.lookup("MYVAR") is not None

    def test_duplicate_declaration_fails(self) -> None:
        """Declaring same symbol twice in same scope fails."""
        table = SymbolTable()
        table.enter_scope(ScopeKind.GLOBAL, "global")
        entry = SymbolEntry(
            name="x",
            kind=SymbolKind.VARIABLE,
            ntsl_type=NTSLType.float_type(),
        )
        assert table.declare(entry) is True
        assert table.declare(entry) is False

    def test_nested_scope_lookup(self) -> None:
        """Nested scope can look up parent symbols."""
        table = SymbolTable()
        table.enter_scope(ScopeKind.GLOBAL, "global")
        table.declare(SymbolEntry(
            name="x",
            kind=SymbolKind.VARIABLE,
            ntsl_type=NTSLType.float_type(),
        ))
        table.enter_scope(ScopeKind.BLOCK, "if")
        found = table.lookup("x")
        assert found is not None
        assert found.name == "x"

    def test_nested_scope_shadowing(self) -> None:
        """Inner scope can shadow outer scope symbol."""
        table = SymbolTable()
        table.enter_scope(ScopeKind.GLOBAL, "global")
        table.declare(SymbolEntry(
            name="x",
            kind=SymbolKind.VARIABLE,
            ntsl_type=NTSLType.float_type(),
        ))
        table.enter_scope(ScopeKind.BLOCK, "if")
        # Declare a new "x" in the inner scope
        table.declare(SymbolEntry(
            name="x",
            kind=SymbolKind.VARIABLE,
            ntsl_type=NTSLType.integer_type(),
        ))
        found = table.lookup("x")
        assert found is not None
        assert found.ntsl_type.kind == TypeKind.INTEGER

    def test_scope_exit(self) -> None:
        """After exiting a scope, its symbols are not visible."""
        table = SymbolTable()
        table.enter_scope(ScopeKind.GLOBAL, "global")
        table.enter_scope(ScopeKind.BLOCK, "block")
        table.declare(SymbolEntry(
            name="temp",
            kind=SymbolKind.VARIABLE,
            ntsl_type=NTSLType.float_type(),
        ))
        table.exit_scope()
        assert table.lookup("temp") is None

    def test_lookup_marks_used(self) -> None:
        """lookup() marks the symbol as used."""
        table = SymbolTable()
        table.enter_scope(ScopeKind.GLOBAL, "global")
        entry = SymbolEntry(
            name="x",
            kind=SymbolKind.VARIABLE,
            ntsl_type=NTSLType.float_type(),
        )
        table.declare(entry)
        assert not entry.is_used
        table.lookup("x")
        assert entry.is_used

    def test_peek_does_not_mark_used(self) -> None:
        """peek() does not mark the symbol as used."""
        table = SymbolTable()
        table.enter_scope(ScopeKind.GLOBAL, "global")
        entry = SymbolEntry(
            name="x",
            kind=SymbolKind.VARIABLE,
            ntsl_type=NTSLType.float_type(),
        )
        table.declare(entry)
        table.peek("x")
        assert not entry.is_used

    def test_unused_symbols(self) -> None:
        """unused_symbols() returns declared but not used symbols."""
        scope = Scope(kind=ScopeKind.GLOBAL, name="global")
        used = SymbolEntry(
            name="a", kind=SymbolKind.VARIABLE,
            ntsl_type=NTSLType.float_type(), is_used=True,
        )
        unused = SymbolEntry(
            name="b", kind=SymbolKind.VARIABLE,
            ntsl_type=NTSLType.float_type(), is_used=False,
        )
        scope.declare(used)
        scope.declare(unused)
        result = scope.unused_symbols()
        assert len(result) == 1
        assert result[0].name == "b"

    def test_depth(self) -> None:
        """Scope depth increases and decreases properly."""
        table = SymbolTable()
        assert table.depth() == 0
        table.enter_scope(ScopeKind.GLOBAL, "global")
        assert table.depth() == 1
        table.enter_scope(ScopeKind.BLOCK, "block")
        assert table.depth() == 2
        table.exit_scope()
        assert table.depth() == 1


# ---------------------------------------------------------------------------
# Function signature tests
# ---------------------------------------------------------------------------

class TestFunctionSignature:
    """Tests for function signatures and argument matching."""

    def test_match_correct_args(self) -> None:
        """Signature matches correct argument types."""
        from engine.ntsl import FunctionSignature
        sig = FunctionSignature(
            name="Media",
            parameters=[NTSLType.integer_type(), NTSLType.float_type()],
            return_type=NTSLType.float_type(),
        )
        assert sig.match_arguments([
            NTSLType.integer_type(),
            NTSLType.float_type(),
        ])

    def test_match_implicit_cast(self) -> None:
        """Signature matches with implicit Integer->Float cast."""
        from engine.ntsl import FunctionSignature
        sig = FunctionSignature(
            name="Media",
            parameters=[NTSLType.float_type()],
            return_type=NTSLType.float_type(),
        )
        assert sig.match_arguments([NTSLType.integer_type()])

    def test_no_match_wrong_count(self) -> None:
        """Signature does not match wrong argument count."""
        from engine.ntsl import FunctionSignature
        sig = FunctionSignature(
            name="f",
            parameters=[NTSLType.float_type()],
            return_type=NTSLType.float_type(),
        )
        assert not sig.match_arguments([])

    def test_no_match_wrong_type(self) -> None:
        """Signature does not match wrong argument type."""
        from engine.ntsl import FunctionSignature
        sig = FunctionSignature(
            name="f",
            parameters=[NTSLType.float_type()],
            return_type=NTSLType.float_type(),
        )
        assert not sig.match_arguments([NTSLType.boolean_type()])

    def test_signature_str(self) -> None:
        """Function signature has readable string representation."""
        from engine.ntsl import FunctionSignature
        sig = FunctionSignature(
            name="Media",
            parameters=[NTSLType.integer_type(), NTSLType.float_type()],
            return_type=NTSLType.float_type(),
        )
        s = str(sig)
        assert "Media" in s
        assert "Float" in s


# ---------------------------------------------------------------------------
# TypeCheckResult tests
# ---------------------------------------------------------------------------

class TestTypeCheckResult:
    """Tests for TypeCheckResult."""

    def test_ok_result(self) -> None:
        """TypeCheckResult.ok creates valid result."""
        r = TypeCheckResult.ok(NTSLType.float_type())
        assert r.is_valid
        assert r.result_type.kind == TypeKind.FLOAT

    def test_error_result(self) -> None:
        """TypeCheckResult.error creates invalid result."""
        r = TypeCheckResult.error("type error")
        assert not r.is_valid
        assert r.result_type.is_error
        assert r.error_message == "type error"

    def test_str_ok(self) -> None:
        """OK result has readable string."""
        r = TypeCheckResult.ok(NTSLType.float_type())
        assert "OK" in str(r)

    def test_str_error(self) -> None:
        """Error result has readable string."""
        r = TypeCheckResult.error("msg")
        assert "ERROR" in str(r)


# ---------------------------------------------------------------------------
# Semantic analysis: basic programs
# ---------------------------------------------------------------------------

class TestSemanticBasic:
    """Basic semantic analysis tests."""

    def test_empty_program_no_errors(self) -> None:
        """Empty program has no semantic errors."""
        diags, _ = _analyze("begin end")
        assert not _has_errors(diags)

    def test_var_declaration(self) -> None:
        """Variable declaration is valid."""
        diags, _ = _analyze("var x : Float; begin end")
        assert not _has_errors(diags)

    def test_var_assignment(self) -> None:
        """Variable assignment with matching type is valid."""
        diags, _ = _analyze("var x : Float; begin x := 1.5; end")
        assert not _has_errors(diags)

    def test_var_int_assignment_to_float(self) -> None:
        """Integer literal to Float variable is valid (implicit cast)."""
        diags, _ = _analyze("var x : Float; begin x := 10; end")
        assert not _has_errors(diags)

    def test_input_declaration(self) -> None:
        """Input parameter declaration is valid."""
        diags, _ = _analyze("input Periodo(9); begin end")
        assert not _has_errors(diags)

    def test_multiple_vars(self) -> None:
        """Multiple variable declarations are valid."""
        source = "var a : Float; b : Integer; c : Boolean; begin end"
        diags, _ = _analyze(source)
        assert not _has_errors(diags)


# ---------------------------------------------------------------------------
# Semantic analysis: undefined symbols
# ---------------------------------------------------------------------------

class TestUndefinedSymbols:
    """Tests for undefined symbol detection."""

    def test_undefined_variable(self) -> None:
        """Using an undefined variable produces an error."""
        diags, _ = _analyze("begin x := 1; end")
        assert _has_errors(diags)
        assert "S011" in _error_codes(diags)

    def test_undefined_function(self) -> None:
        """Calling an undefined function produces an error."""
        diags, _ = _analyze("begin y := FooBar(1); end")
        assert _has_errors(diags)

    def test_defined_variable_no_error(self) -> None:
        """Using a defined variable does not produce an error."""
        diags, _ = _analyze("var x : Float; begin x := 1; end")
        assert not _has_errors(diags)

    def test_undefined_in_condition(self) -> None:
        """Undefined variable in if condition is detected."""
        source = "begin if (undefinedVar > 0) then x := 1; end"
        diags, _ = _analyze(source)
        assert _has_errors(diags)


# ---------------------------------------------------------------------------
# Semantic analysis: type checking
# ---------------------------------------------------------------------------

class TestTypeChecking:
    """Tests for type checking."""

    def test_if_condition_boolean(self) -> None:
        """Boolean if condition is valid."""
        source = "var x : Boolean; begin if (x) then x := true; end"
        diags, _ = _analyze(source)
        assert not _has_errors(diags)

    def test_if_condition_comparison(self) -> None:
        """Comparison if condition is valid (returns Boolean)."""
        source = "var x : Float; begin if (x > 0) then x := 1; end"
        diags, _ = _analyze(source)
        assert not _has_errors(diags)

    def test_while_condition_boolean(self) -> None:
        """Boolean while condition is valid."""
        source = "var x : Boolean; begin while (x) do x := false; end"
        diags, _ = _analyze(source)
        assert not _has_errors(diags)

    def test_for_loop_variable_exists(self) -> None:
        """For loop variable must be declared."""
        source = "var i : Integer; begin for i := 1 to 10 do i := i; end"
        diags, _ = _analyze(source)
        assert not _has_errors(diags)


# ---------------------------------------------------------------------------
# Semantic analysis: function resolution
# ---------------------------------------------------------------------------

class TestFunctionResolution:
    """Tests for function resolution."""

    def test_builtin_function_call(self) -> None:
        """Built-in function call is resolved."""
        diags, _ = _analyze("var x : Float; begin x := Abs(-1.5); end")
        assert not _has_errors(diags)

    def test_builtin_media_call(self) -> None:
        """Built-in Media function is resolved."""
        diags, _ = _analyze("var x : Float; begin x := Media(20, Close); end")
        assert not _has_errors(diags)

    def test_builtin_rsi_call(self) -> None:
        """Built-in RSI function is resolved."""
        source = "var x : Float; begin x := RSI(9, 0); end"
        diags, _ = _analyze(source)
        assert not _has_errors(diags)


# ---------------------------------------------------------------------------
# Semantic analysis: user-defined functions
# ---------------------------------------------------------------------------

class TestUserFunctions:
    """Tests for user-defined function and procedure declarations."""

    def test_function_declaration(self) -> None:
        """User function declaration is valid."""
        source = """
        function MyFunc(a : Float) : Float;
        begin
        end;
        begin
        end
        """
        diags, _ = _analyze(source)
        assert not _has_errors(diags)

    def test_procedure_declaration(self) -> None:
        """User procedure declaration is valid."""
        source = """
        procedure MyProc(a : Float);
        begin
        end;
        begin
        end
        """
        diags, _ = _analyze(source)
        assert not _has_errors(diags)

    def test_duplicate_function_error(self) -> None:
        """Duplicate function declarations produce an error."""
        source = """
        function f(a : Float) : Float;
        begin
        end;
        function f(a : Float) : Float;
        begin
        end;
        begin
        end
        """
        diags, _ = _analyze(source)
        assert _has_errors(diags)


# ---------------------------------------------------------------------------
# Semantic analysis: unused variables
# ---------------------------------------------------------------------------

class TestUnusedVariables:
    """Tests for unused variable detection."""

    def test_unused_var_hint(self) -> None:
        """Unused variable produces a hint."""
        source = "var unused : Float; begin end"
        diags, _ = _analyze(source)
        assert "S201" in _hint_codes(diags)

    def test_used_var_no_hint(self) -> None:
        """Used variable does not produce a hint."""
        source = "var x : Float; begin x := 1; end"
        diags, _ = _analyze(source)
        assert "S201" not in _hint_codes(diags)


# ---------------------------------------------------------------------------
# Semantic analysis: shadowing
# ---------------------------------------------------------------------------

class TestShadowing:
    """Tests for shadowing detection."""

    def test_shadow_builtin_warning(self) -> None:
        """Variable shadowing a built-in function produces a warning."""
        source = "var abs : Float; begin abs := 1; end"
        diags, _ = _analyze(source)
        assert "S101" in _warning_codes(diags)

    def test_no_shadow_const(self) -> None:
        """Constants shadowing built-ins."""
        source = "var media : Float; begin media := 1; end"
        diags, _ = _analyze(source)
        assert "S101" in _warning_codes(diags)


# ---------------------------------------------------------------------------
# Semantic analysis: realistic strategies
# ---------------------------------------------------------------------------

class TestRealisticStrategies:
    """Tests with realistic NTSL strategies."""

    def test_moving_average(self) -> None:
        """Moving average strategy passes semantic analysis."""
        source = """
        input
        Preco(close);
        Periodo(9);
        var
        sResult : Float;
        nIndex : Integer;
        begin
        sResult := 0;
        for nIndex := 0 to Periodo - 1 do
        begin
        sResult := sResult + Preco[nIndex];
        end;
        Plot(sResult / Periodo);
        end;
        """
        diags, _ = _analyze(source)
        assert not _has_errors(diags)

    def test_rsi_strategy(self) -> None:
        """RSI strategy passes semantic analysis."""
        source = """
        begin
        if (IsBought) then
        begin
        if (RSI(9, 0) > 70) then
        SellToCoverAtMarket;
        end;
        end;
        """
        diags, _ = _analyze(source)
        assert not _has_errors(diags)

    def test_user_function_with_return(self) -> None:
        """User function with parameters and body."""
        source = """
        function CalcMedia(a : Float; b : Integer) : Float;
        var
        result : Float;
        begin
        result := a + b;
        end;
        var
        x : Float;
        begin
        x := CalcMedia(1.5, 10);
        end;
        """
        diags, _ = _analyze(source)
        assert not _has_errors(diags)


class TestSeriesArgumentPosition:
    """S014: Serie and Periodo arguments swapped at a built-in call.

    Regression cover for a real catalog bug. NTSL types both slots as
    numeric, so a swap is not a type error, and at runtime it is silently
    wrong rather than loud: the period Input handed to the Serie slot
    resolves as a "series" of its own constant value. Highest(Periodo,
    High[1]) with Periodo(40) therefore evaluates to 40, and the
    Close > 40 breakout test it feeds fires on every bar of a WIN chart
    (measured: 118 trades / -R$2,352 versus 54 trades / +R$1,632 for the
    same strategy written correctly).
    """

    def test_highest_swapped_is_error(self) -> None:
        """Highest(Periodo, High[1]) - Serie belongs in argument 1."""
        source = """
        input
        Periodo(20);
        var
        vX : Float;
        begin
        vX := Highest(Periodo, High[1]);
        if vX > 0 then Plot(vX);
        end;
        """
        diags, _ = _analyze(source)
        assert "S014" in _error_codes(diags)

    def test_highest_correct_is_clean(self) -> None:
        """Highest(High, Periodo)[1] - the documented form."""
        source = """
        input
        Periodo(20);
        var
        vX : Float;
        begin
        vX := Highest(High, Periodo)[1];
        if vX > 0 then Plot(vX);
        end;
        """
        diags, _ = _analyze(source)
        assert "S014" not in _error_codes(diags)

    def test_numeric_literal_in_series_slot_is_error(self) -> None:
        """Highest(20, High) - a number can never name a series."""
        source = """
        var
        vX : Float;
        begin
        vX := Highest(20, High);
        if vX > 0 then Plot(vX);
        end;
        """
        diags, _ = _analyze(source)
        assert "S014" in _error_codes(diags)

    def test_media_takes_periodo_first(self) -> None:
        """Media is the documented exception: Media(Periodo, Serie)."""
        source = """
        input
        Periodo(20);
        var
        vX : Float;
        begin
        vX := Media(Periodo, Close);
        if vX > 0 then Plot(vX);
        end;
        """
        diags, _ = _analyze(source)
        assert "S014" not in _error_codes(diags)

    def test_media_swapped_is_error(self) -> None:
        """Media(Close, Periodo) has the exception's own order backwards."""
        source = """
        input
        Periodo(20);
        var
        vX : Float;
        begin
        vX := Media(Close, Periodo);
        if vX > 0 then Plot(vX);
        end;
        """
        diags, _ = _analyze(source)
        assert "S014" in _error_codes(diags)

    def test_user_var_series_is_clean(self) -> None:
        """A user Var in the Serie slot is legitimate, not a swap."""
        source = """
        var
        vX, vMom : Float;
        begin
        vMom := Close - Close[10];
        vX := Highest(vMom, 5)[1];
        if vX > 0 then Plot(vX);
        end;
        """
        diags, _ = _analyze(source)
        assert "S014" not in _error_codes(diags)

    def test_indexed_series_arg_stays_a_runtime_warning(self) -> None:
        """Highest(High[1], N) must NOT become a hard error.

        Wrong for the same underlying reason, but a real user automation
        (estrategia_C.ntsl) ships this form -
        the runtime already warns about it, and promoting it to an error
        here would stop that script from loading at all.
        """
        source = """
        input
        Periodo(20);
        var
        vX : Float;
        begin
        vX := Highest(High[1], Periodo);
        if vX > 0 then Plot(vX);
        end;
        """
        diags, _ = _analyze(source)
        assert "S014" not in _error_codes(diags)
