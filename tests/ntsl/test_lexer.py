"""Production-grade tests for the NTSL lexer (Sprint 11.1).

Covers every token type, position tracking, comments, strings,
numbers, identifiers, keywords, constants, error recovery,
diagnostics, incremental lexing, and token cache.
"""
from __future__ import annotations

from decimal import Decimal
from typing import List

import pytest

from engine.ntsl import (
    Diagnostic,
    DiagnosticCollector,
    DiagnosticSeverity,
    Lexer,
    SourcePosition,
    Token,
    TokenType,
    classify_identifier,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _types(tokens: List[Token]) -> List[TokenType]:
    """Extract token types, filtering NEWLINE and EOF tokens."""
    return [
        t.type for t in tokens
        if t.type not in (TokenType.NEWLINE, TokenType.EOF)
    ]


def _lex(source: str) -> tuple[list[Token], DiagnosticCollector]:
    """Lex source and return (tokens, diagnostics)."""
    lexer = Lexer(source)
    tokens = lexer.tokenize()
    return tokens, lexer.diagnostics


# ---------------------------------------------------------------------------
# Token classification tests
# ---------------------------------------------------------------------------

class TestClassifyIdentifier:
    """Tests for classify_identifier()."""

    @pytest.mark.parametrize("name,ttype", [
        ("input", TokenType.INPUT),
        ("INPUT", TokenType.INPUT),
        ("Input", TokenType.INPUT),
        ("var", TokenType.VAR),
        ("begin", TokenType.BEGIN),
        ("end", TokenType.END),
        ("if", TokenType.IF),
        ("then", TokenType.THEN),
        ("else", TokenType.ELSE),
        ("for", TokenType.FOR),
        ("to", TokenType.TO),
        ("downto", TokenType.DOWNTO),
        ("do", TokenType.DO),
        ("while", TokenType.WHILE),
        ("repeat", TokenType.REPEAT),
        ("until", TokenType.UNTIL),
        ("function", TokenType.FUNCTION),
        ("procedure", TokenType.PROCEDURE),
        ("and", TokenType.AND),
        ("or", TokenType.OR),
        ("not", TokenType.NOT),
        ("array", TokenType.ARRAY),
        ("of", TokenType.OF),
        ("asset", TokenType.ASSET),
        ("const", TokenType.CONST),
    ])
    def test_keywords(self, name: str, ttype: TokenType) -> None:
        """Keywords are classified case-insensitively."""
        assert classify_identifier(name) == ttype

    @pytest.mark.parametrize("name,ttype", [
        ("Float", TokenType.FLOAT_TYPE),
        ("float", TokenType.FLOAT_TYPE),
        ("Real", TokenType.REAL_TYPE),
        ("Integer", TokenType.INTEGER_TYPE),
        ("Inteiro", TokenType.INTEIRO_TYPE),
        ("Boolean", TokenType.BOOLEAN_TYPE),
        ("Booleano", TokenType.BOOLEANO_TYPE),
        ("Serie", TokenType.SERIE_TYPE),
        ("String", TokenType.STRING_TYPE),
    ])
    def test_types(self, name: str, ttype: TokenType) -> None:
        """Type keywords are classified correctly."""
        assert classify_identifier(name) == ttype

    @pytest.mark.parametrize("name,ttype", [
        ("true", TokenType.TRUE),
        ("false", TokenType.FALSE),
        ("True", TokenType.TRUE),
        ("verdadeiro", TokenType.VERDADEIRO),
        ("falso", TokenType.FALSO),
    ])
    def test_boolean_literals(self, name: str, ttype: TokenType) -> None:
        """Boolean literals are classified correctly."""
        assert classify_identifier(name) == ttype

    @pytest.mark.parametrize("name,ttype", [
        ("Close", TokenType.SERIES_REF),
        ("close", TokenType.SERIES_REF),
        ("Open", TokenType.SERIES_REF),
        ("High", TokenType.SERIES_REF),
        ("Low", TokenType.SERIES_REF),
        ("Volume", TokenType.SERIES_REF),
        ("Quantity", TokenType.SERIES_REF),
        ("Abertura", TokenType.SERIES_REF),
        ("Fechamento", TokenType.SERIES_REF),
        ("Minima", TokenType.SERIES_REF),
        ("Maxima", TokenType.SERIES_REF),
    ])
    def test_series_refs(self, name: str, ttype: TokenType) -> None:
        """Built-in series references are classified correctly."""
        assert classify_identifier(name) == ttype

    @pytest.mark.parametrize("name,ttype", [
        ("clRed", TokenType.COLOR_CONST),
        ("clRed".lower(), TokenType.COLOR_CONST),
        ("clAqua", TokenType.COLOR_CONST),
        ("clBlack", TokenType.COLOR_CONST),
        ("clWhite", TokenType.COLOR_CONST),
        ("clYellow", TokenType.COLOR_CONST),
        ("clGreen", TokenType.COLOR_CONST),
        ("clBlue", TokenType.COLOR_CONST),
    ])
    def test_color_constants(self, name: str, ttype: TokenType) -> None:
        """Color constants are classified correctly."""
        assert classify_identifier(name) == ttype

    @pytest.mark.parametrize("name,ttype", [
        ("feedBMF", TokenType.FEED_CONST),
        ("feedBovespa", TokenType.FEED_CONST),
        ("feedCME", TokenType.FEED_CONST),
        ("feedDowJones", TokenType.FEED_CONST),
    ])
    def test_feed_constants(self, name: str, ttype: TokenType) -> None:
        """Feed constants are classified correctly."""
        assert classify_identifier(name) == ttype

    @pytest.mark.parametrize("name,ttype", [
        ("osCompra", TokenType.ORDER_SIDE_CONST),
        ("osVenda", TokenType.ORDER_SIDE_CONST),
    ])
    def test_order_side_constants(self, name: str, ttype: TokenType) -> None:
        """Order side constants are classified correctly."""
        assert classify_identifier(name) == ttype

    @pytest.mark.parametrize("name,ttype", [
        ("optCall", TokenType.OPTION_TYPE_CONST),
        ("optPut", TokenType.OPTION_TYPE_CONST),
    ])
    def test_option_type_constants(self, name: str, ttype: TokenType) -> None:
        """Option type constants are classified correctly."""
        assert classify_identifier(name) == ttype

    @pytest.mark.parametrize("name,ttype", [
        ("otLimit", TokenType.ORDER_TYPE_CONST),
        ("otMarket", TokenType.ORDER_TYPE_CONST),
        ("otStopLimit", TokenType.ORDER_TYPE_CONST),
    ])
    def test_order_type_constants(self, name: str, ttype: TokenType) -> None:
        """Order type constants are classified correctly."""
        assert classify_identifier(name) == ttype

    @pytest.mark.parametrize("name,ttype", [
        ("Math_PI", TokenType.MATH_CONST),
        ("Math_Euler", TokenType.MATH_CONST),
        ("Math_Sqrt2", TokenType.MATH_CONST),
        ("Math_MaxInt", TokenType.MATH_CONST),
    ])
    def test_math_constants(self, name: str, ttype: TokenType) -> None:
        """Math constants are classified correctly."""
        assert classify_identifier(name) == ttype

    def test_user_identifier(self) -> None:
        """Unknown identifiers return IDENTIFIER."""
        assert classify_identifier("myVar") == TokenType.IDENTIFIER
        assert classify_identifier("sResult") == TokenType.IDENTIFIER
        assert classify_identifier("nIndex") == TokenType.IDENTIFIER


# ---------------------------------------------------------------------------
# Basic token tests
# ---------------------------------------------------------------------------

class TestBasicTokens:
    """Tests for basic token types."""

    def test_empty_source(self) -> None:
        """Empty source produces just EOF."""
        tokens, diags = _lex("")
        assert len(tokens) == 1
        assert tokens[0].type == TokenType.EOF

    def test_whitespace_only(self) -> None:
        """Whitespace-only source produces just EOF."""
        tokens, diags = _lex("   \t  \r  ")
        assert len(tokens) == 1
        assert tokens[0].type == TokenType.EOF

    def test_newline_token(self) -> None:
        """Newlines produce NEWLINE tokens."""
        tokens, _ = _lex("\n")
        assert any(t.type == TokenType.NEWLINE for t in tokens)

    def test_eof_position(self) -> None:
        """EOF token has the correct position at end of source."""
        tokens, _ = _lex("abc")
        eof = tokens[-1]
        assert eof.type == TokenType.EOF
        assert eof.position.column == 4
        assert eof.position.line == 1

    def test_semicolons(self) -> None:
        """Semicolons are tokenized."""
        tokens, _ = _lex(";;")
        assert _types(tokens) == [TokenType.SEMICOLON, TokenType.SEMICOLON]


# ---------------------------------------------------------------------------
# Operator tests
# ---------------------------------------------------------------------------

class TestOperators:
    """Tests for operator tokenization."""

    @pytest.mark.parametrize("src,ttype", [
        ("+", TokenType.PLUS),
        ("-", TokenType.MINUS),
        ("*", TokenType.STAR),
        ("/", TokenType.SLASH),
        ("=", TokenType.EQUAL),
        (":=", TokenType.ASSIGN),
        ("<>", TokenType.NOT_EQUAL),
        ("<=", TokenType.LESS_EQUAL),
        (">=", TokenType.GREATER_EQUAL),
        ("<", TokenType.LESS),
        (">", TokenType.GREATER),
    ])
    def test_operators(self, src: str, ttype: TokenType) -> None:
        """Each operator is tokenized correctly."""
        tokens, _ = _lex(src)
        assert ttype in _types(tokens)

    def test_assign_operator(self) -> None:
        """:= is a single ASSIGN token, not COLON + EQUAL."""
        tokens, _ = _lex("x := 10")
        types = _types(tokens)
        assert TokenType.ASSIGN in types
        assert TokenType.COLON not in types
        assert TokenType.EQUAL not in types

    def test_not_equal_vs_less_greater(self) -> None:
        """<> is NOT_EQUAL, not LESS + GREATER."""
        tokens, _ = _lex("a <> b")
        assert TokenType.NOT_EQUAL in _types(tokens)
        assert TokenType.LESS not in _types(tokens)
        assert TokenType.GREATER not in _types(tokens)

    def test_less_equal(self) -> None:
        """<= is LESS_EQUAL, not LESS + EQUAL."""
        tokens, _ = _lex("a <= b")
        assert TokenType.LESS_EQUAL in _types(tokens)
        assert TokenType.LESS not in _types(tokens)

    def test_greater_equal(self) -> None:
        """>= is GREATER_EQUAL, not GREATER + EQUAL."""
        tokens, _ = _lex("a >= b")
        assert TokenType.GREATER_EQUAL in _types(tokens)
        assert TokenType.GREATER not in _types(tokens)

    def test_dot_dot(self) -> None:
        """.. is DOT_DOT (array range), not DOT + DOT."""
        tokens, _ = _lex("1..10")
        assert TokenType.DOT_DOT in _types(tokens)
        assert TokenType.DOT not in _types(tokens)


# ---------------------------------------------------------------------------
# Delimiter tests
# ---------------------------------------------------------------------------

class TestDelimiters:
    """Tests for delimiter tokenization."""

    @pytest.mark.parametrize("src,ttype", [
        ("(", TokenType.LPAREN),
        (")", TokenType.RPAREN),
        ("[", TokenType.LBRACKET),
        ("]", TokenType.RBRACKET),
        (";", TokenType.SEMICOLON),
        (",", TokenType.COMMA),
        (":", TokenType.COLON),
        (".", TokenType.DOT),
    ])
    def test_delimiters(self, src: str, ttype: TokenType) -> None:
        """Each delimiter is tokenized correctly."""
        tokens, _ = _lex(src)
        assert ttype in _types(tokens)

    def test_colon_alone(self) -> None:
        """Colon alone (not :=) is COLON."""
        tokens, _ = _lex("x : Integer")
        assert TokenType.COLON in _types(tokens)


# ---------------------------------------------------------------------------
# Literal tests
# ---------------------------------------------------------------------------

class TestLiterals:
    """Tests for literal tokenization."""

    def test_integer(self) -> None:
        """Integer literals are tokenized."""
        tokens, _ = _lex("42")
        assert tokens[0].type == TokenType.INTEGER_LITERAL
        assert tokens[0].value == "42"

    def test_float_dot(self) -> None:
        """Float with dot separator is tokenized."""
        tokens, _ = _lex("3.14")
        assert tokens[0].type == TokenType.FLOAT_LITERAL
        assert tokens[0].value == "3.14"

    def test_comma_is_not_a_decimal_separator(self) -> None:
        """Comma is the call-argument separator, never a decimal point.

        Rodada 38: a real script's ``RGB(153,0,202)`` - three plain
        integer arguments - used to silently mis-lex as FLOAT_LITERAL
        "153.0" + INTEGER_LITERAL "202" because the lexer treated any
        comma followed by a digit as a decimal separator, indistinguishable
        from an argument list. "3,14" must therefore tokenize as two
        separate integers joined by a COMMA, not one float.
        """
        tokens, _ = _lex("3,14")
        assert tokens[0].type == TokenType.INTEGER_LITERAL
        assert tokens[0].value == "3"
        assert tokens[1].type == TokenType.COMMA
        assert tokens[2].type == TokenType.INTEGER_LITERAL
        assert tokens[2].value == "14"

    def test_float_scientific(self) -> None:
        """Scientific notation is tokenized as float."""
        tokens, _ = _lex("1.5e10")
        assert tokens[0].type == TokenType.FLOAT_LITERAL
        assert "e" in tokens[0].value.lower()

    def test_zero(self) -> None:
        """Zero is an integer literal."""
        tokens, _ = _lex("0")
        assert tokens[0].type == TokenType.INTEGER_LITERAL
        assert tokens[0].value == "0"

    def test_large_integer(self) -> None:
        """Large integers are tokenized."""
        tokens, _ = _lex("123456789")
        assert tokens[0].type == TokenType.INTEGER_LITERAL
        assert tokens[0].value == "123456789"

    def test_string_literal(self) -> None:
        """String literals are tokenized."""
        tokens, _ = _lex('"hello"')
        assert tokens[0].type == TokenType.STRING_LITERAL
        assert tokens[0].value == "hello"

    def test_single_quote_string(self) -> None:
        """Single-quoted strings are tokenized."""
        tokens, _ = _lex("'world'")
        assert tokens[0].type == TokenType.STRING_LITERAL
        assert tokens[0].value == "world"

    def test_empty_string(self) -> None:
        """Empty strings are tokenized."""
        tokens, _ = _lex('""')
        assert tokens[0].type == TokenType.STRING_LITERAL
        assert tokens[0].value == ""

    def test_string_with_escape(self) -> None:
        """Escaped characters in strings are handled."""
        tokens, _ = _lex('"a\\nb"')
        assert tokens[0].type == TokenType.STRING_LITERAL
        assert "\n" in tokens[0].value

    def test_string_with_quotes_escape(self) -> None:
        """Doubled delimiters are treated as literal quotes."""
        tokens, _ = _lex("'it''s'")
        assert tokens[0].type == TokenType.STRING_LITERAL
        assert tokens[0].value == "it's"

    def test_true_keyword(self) -> None:
        """true is a boolean literal keyword."""
        tokens, _ = _lex("true")
        assert tokens[0].type == TokenType.TRUE

    def test_false_keyword(self) -> None:
        """false is a boolean literal keyword."""
        tokens, _ = _lex("false")
        assert tokens[0].type == TokenType.FALSE

    def test_verdadeiro(self) -> None:
        """verdadeiro is a boolean literal keyword."""
        tokens, _ = _lex("verdadeiro")
        assert tokens[0].type == TokenType.VERDADEIRO

    def test_falso(self) -> None:
        """falso is a boolean literal keyword."""
        tokens, _ = _lex("falso")
        assert tokens[0].type == TokenType.FALSO


# ---------------------------------------------------------------------------
# Comment tests
# ---------------------------------------------------------------------------

class TestComments:
    """Tests for comment handling."""

    def test_line_comment(self) -> None:
        """Line comments (//) are skipped."""
        tokens, _ = _lex("// this is a comment\nx")
        types = _types(tokens)
        assert TokenType.IDENTIFIER in types
        assert TokenType.LINE_COMMENT not in types

    def test_line_comment_eof(self) -> None:
        """Line comment at EOF is handled."""
        tokens, _ = _lex("// comment at end")
        assert tokens[-1].type == TokenType.EOF

    def test_block_comment_brace(self) -> None:
        """Block comments with {} are skipped."""
        tokens, _ = _lex("{ block comment }\nx")
        types = _types(tokens)
        assert TokenType.IDENTIFIER in types
        assert TokenType.BLOCK_COMMENT not in types

    def test_block_comment_paren(self) -> None:
        """Block comments with (* *) are skipped."""
        tokens, _ = _lex("(* block comment *)\nx")
        types = _types(tokens)
        assert TokenType.IDENTIFIER in types

    def test_nested_block_comment(self) -> None:
        """Nested {} block comments are supported."""
        tokens, _ = _lex("{ outer { inner } }\nx")
        types = _types(tokens)
        assert TokenType.IDENTIFIER in types

    def test_unterminated_block_comment(self) -> None:
        """Unterminated block comment produces error."""
        tokens, diags = _lex("{ no closing")
        assert diags.has_errors()

    def test_unterminated_paren_comment(self) -> None:
        """Unterminated (* comment produces error."""
        tokens, diags = _lex("(* no closing")
        assert diags.has_errors()

    def test_comment_between_tokens(self) -> None:
        """Comments between tokens are skipped."""
        tokens, _ = _lex("a { comment } b")
        types = _types(tokens)
        assert types == [TokenType.IDENTIFIER, TokenType.IDENTIFIER]


# ---------------------------------------------------------------------------
# Position tracking tests
# ---------------------------------------------------------------------------

class TestPositionTracking:
    """Tests for source position tracking."""

    def test_single_token_position(self) -> None:
        """Token has correct line and column."""
        tokens, _ = _lex("x")
        assert tokens[0].position.line == 1
        assert tokens[0].position.column == 1
        assert tokens[0].position.offset == 0

    def test_second_token_position(self) -> None:
        """Second token has incremented column."""
        tokens, _ = _lex("x y")
        assert tokens[1].position.line == 1
        assert tokens[1].position.column == 3
        assert tokens[1].position.offset == 2

    def test_newline_position(self) -> None:
        """Line counter increments on newline."""
        tokens, _ = _lex("x\ny")
        # Find the y identifier
        for t in tokens:
            if t.type == TokenType.IDENTIFIER and t.value == "y":
                assert t.position.line == 2
                assert t.position.column == 1
                break
        else:
            assert False, "y identifier not found"

    def test_multi_line_position(self) -> None:
        """Positions track across multiple lines."""
        source = "a\nb\nc"
        tokens, _ = _lex(source)
        for t in tokens:
            if t.type == TokenType.IDENTIFIER or t.value == "a":
                pass  # check specific tokens
        # Token on line 3
        c_tokens = [t for t in tokens if t.value == "c"]
        assert c_tokens[0].position.line == 3

    def test_end_position(self) -> None:
        """End position is computed."""
        token, _ = _lex("hello")
        tokens = token
        t = tokens[0]
        assert t.end_position is not None
        assert t.end_position.column == 6  # after "hello"

    def test_position_after_comment(self) -> None:
        """Position after a comment is correct."""
        tokens, _ = _lex("// comment\nx")
        for t in tokens:
            if t.value == "x":
                assert t.position.line == 2
                assert t.position.column == 1
                break


# ---------------------------------------------------------------------------
# Identifier tests
# ---------------------------------------------------------------------------

class TestIdentifiers:
    """Tests for identifier tokenization."""

    def test_simple_identifier(self) -> None:
        """Simple identifiers are tokenized."""
        tokens, _ = _lex("myVar")
        assert tokens[0].type == TokenType.IDENTIFIER
        assert tokens[0].value == "myVar"

    def test_identifier_with_underscore(self) -> None:
        """Identifiers with underscores are tokenized."""
        tokens, _ = _lex("my_variable")
        assert tokens[0].type == TokenType.IDENTIFIER

    def test_identifier_with_digits(self) -> None:
        """Identifiers with digits (not at start) are tokenized."""
        tokens, _ = _lex("var123")
        assert tokens[0].type == TokenType.IDENTIFIER

    def test_underscore_start(self) -> None:
        """Identifiers starting with underscore are valid."""
        tokens, _ = _lex("_private")
        assert tokens[0].type == TokenType.IDENTIFIER

    def test_case_preserved(self) -> None:
        """Identifier case is preserved in value."""
        tokens, _ = _lex("MyVar")
        assert tokens[0].value == "MyVar"

    def test_keyword_case_insensitive(self) -> None:
        """Keywords match case-insensitively."""
        tokens, _ = _lex("IF")
        assert tokens[0].type == TokenType.IF

    def test_praco_identifier(self) -> None:
        """Portuguese-named identifiers work."""
        tokens, _ = _lex("Preço")
        assert tokens[0].type == TokenType.IDENTIFIER


# ---------------------------------------------------------------------------
# Error recovery tests
# ---------------------------------------------------------------------------

class TestErrorRecovery:
    """Tests for lexer error recovery."""

    def test_unexpected_character(self) -> None:
        """Unexpected character produces error diagnostic."""
        tokens, diags = _lex("@#$")
        assert diags.has_errors()
        assert len(diags.errors()) == 3

    def test_error_recovery_continues(self) -> None:
        """Lexer recovers and continues after unexpected character."""
        tokens, diags = _lex("@x")
        # Should still find the identifier x
        assert any(
            t.type == TokenType.IDENTIFIER and t.value == "x"
            for t in tokens
        )

    def test_unterminated_string(self) -> None:
        """Unterminated string produces error."""
        tokens, diags = _lex('"unterminated')
        assert diags.has_errors()

    def test_unterminated_string_newline(self) -> None:
        """String with newline produces error."""
        tokens, diags = _lex('"line\n"')
        assert diags.has_errors()


# ---------------------------------------------------------------------------
# Complex source tests
# ---------------------------------------------------------------------------

class TestComplexSources:
    """Tests with realistic NTSL source snippets."""

    def test_full_strategy(self) -> None:
        """A full simple strategy is tokenized without errors."""
        source = """
        input
        Periodo(9);
        var
        sResult : Float;
        nIndex : Integer;
        begin
        sResult := 0;
        for nIndex := 0 to Periodo - 1 do
        begin
        sResult := sResult + Close[nIndex];
        end;
        Plot(sResult / Periodo);
        end;
        """
        tokens, diags = _lex(source)
        assert not diags.has_errors()
        types = _types(tokens)
        assert TokenType.INPUT in types
        assert TokenType.VAR in types
        assert TokenType.BEGIN in types
        assert TokenType.END in types
        assert TokenType.FOR in types
        assert TokenType.TO in types
        assert TokenType.DO in types
        assert TokenType.ASSIGN in types
        assert TokenType.LBRACKET in types
        assert TokenType.RBRACKET in types
        assert TokenType.SERIES_REF in types  # Close

    def test_if_then_else(self) -> None:
        """If-then-else structure is tokenized."""
        source = "if (Close > Close[1]) then PaintBar(clGreen) else PaintBar(clRed)"
        tokens, _ = _lex(source)
        types = _types(tokens)
        assert TokenType.IF in types
        assert TokenType.THEN in types
        assert TokenType.ELSE in types
        assert TokenType.COLOR_CONST in types

    def test_function_declaration(self) -> None:
        """Function declaration syntax is tokenized."""
        source = "function MyFunc(a : Float; b : Integer) : Float; begin end;"
        tokens, _ = _lex(source)
        types = _types(tokens)
        assert TokenType.FUNCTION in types
        assert TokenType.FLOAT_TYPE in types
        assert TokenType.INTEGER_TYPE in types

    def test_procedure_declaration(self) -> None:
        """Procedure declaration syntax is tokenized."""
        source = "procedure MyProc(a : Float); begin end;"
        tokens, _ = _lex(source)
        assert TokenType.PROCEDURE in _types(tokens)

    def test_array_declaration(self) -> None:
        """Array declaration syntax is tokenized."""
        source = "lista : array[1..10] of Integer;"
        tokens, _ = _lex(source)
        types = _types(tokens)
        assert TokenType.ARRAY in types
        assert TokenType.DOT_DOT in types
        assert TokenType.OF in types

    def test_asset_declaration(self) -> None:
        """Asset declaration with feed constant is tokenized."""
        source = 'WDOFUT = Asset("WDOFUT", feedBMF);'
        tokens, _ = _lex(source)
        types = _types(tokens)
        assert TokenType.ASSET in types
        assert TokenType.FEED_CONST in types
        assert TokenType.STRING_LITERAL in types

    def test_console_log(self) -> None:
        """ConsoleLog with string concatenation is tokenized."""
        source = 'ConsoleLog("Value: " + Close);'
        tokens, _ = _lex(source)
        assert not _lex(source)[1].has_errors()

    def test_while_loop(self) -> None:
        """While loop is tokenized."""
        source = "while (nIndex < 10) do begin nIndex := nIndex + 1; end;"
        tokens, _ = _lex(source)
        types = _types(tokens)
        assert TokenType.WHILE in types
        assert TokenType.DO in types

    def test_repeat_until(self) -> None:
        """Repeat-until is tokenized."""
        source = "repeat begin x := x + 1; end until (x > 10);"
        tokens, _ = _lex(source)
        types = _types(tokens)
        assert TokenType.REPEAT in types
        assert TokenType.UNTIL in types

    def test_for_downto(self) -> None:
        """For-downto is tokenized."""
        source = "for i := n downto 1 do x := x * i;"
        tokens, _ = _lex(source)
        types = _types(tokens)
        assert TokenType.FOR in types
        assert TokenType.DOWNTO in types

    def test_logical_operators(self) -> None:
        """Logical AND/OR/NOT are tokenized."""
        source = "if (a > b) and not (c < d) or (e = f) then"
        tokens, _ = _lex(source)
        types = _types(tokens)
        assert TokenType.AND in types
        assert TokenType.OR in types
        assert TokenType.NOT in types


# ---------------------------------------------------------------------------
# Token cache tests
# ---------------------------------------------------------------------------

class TestTokenCache:
    """Tests for the token cache."""

    def test_cache_returns_same_result(self) -> None:
        """Calling tokenize() twice returns the same tokens."""
        lexer = Lexer("x := 1")
        first = lexer.tokenize()
        second = lexer.tokenize()
        assert len(first) == len(second)
        for a, b in zip(first, second):
            assert a.type == b.type
            assert a.value == b.value

    def test_reset_clears_cache(self) -> None:
        """reset() clears the token cache."""
        lexer = Lexer("x := 1")
        lexer.tokenize()
        lexer.reset("y := 2")
        tokens = lexer.tokenize()
        assert tokens[0].value == "y"


# ---------------------------------------------------------------------------
# Diagnostic tests
# ---------------------------------------------------------------------------

class TestDiagnostics:
    """Tests for diagnostic collection."""

    def test_clean_source_no_diagnostics(self) -> None:
        """Clean source produces no diagnostics."""
        _, diags = _lex("x := 1 + 2;")
        assert not diags.has_errors()
        assert not diags.has_warnings()

    def test_warning_for_long_token(self) -> None:
        """Very long identifier produces a warning."""
        long_name = "a" * 5000
        _, diags = _lex(long_name)
        assert diags.has_warnings()

    def test_error_code(self) -> None:
        """Error diagnostics have codes."""
        _, diags = _lex("@")
        errors = diags.errors()
        assert len(errors) == 1
        assert errors[0].code == "L001"

    def test_diagnostic_position(self) -> None:
        """Error diagnostic has correct position."""
        source = "x := 1\n@"
        _, diags = _lex(source)
        errors = diags.errors()
        assert len(errors) >= 1
        assert errors[0].position.line == 2


# ---------------------------------------------------------------------------
# Token properties tests
# ---------------------------------------------------------------------------

class TestTokenProperties:
    """Tests for Token helper properties."""

    def test_is_keyword(self) -> None:
        """is_keyword returns True for keyword tokens."""
        tokens, _ = _lex("if x then")
        keyword = [t for t in tokens if t.type == TokenType.IF][0]
        assert keyword.is_keyword

    def test_is_operator(self) -> None:
        """is_operator returns True for operator tokens."""
        tokens, _ = _lex("a + b")
        op = [t for t in tokens if t.type == TokenType.PLUS][0]
        assert op.is_operator

    def test_is_literal(self) -> None:
        """is_literal returns True for literal tokens."""
        tokens, _ = _lex("42")
        lit = tokens[0]
        assert lit.is_literal

    def test_is_constant(self) -> None:
        """is_constant returns True for constant tokens."""
        tokens, _ = _lex("clRed")
        const = tokens[0]
        assert const.is_constant


# ---------------------------------------------------------------------------
# Lexer edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Tests for lexer edge cases."""

    def test_max_source_size(self) -> None:
        """Source exceeding MAX_SOURCE_SIZE raises ValueError."""
        import pytest as _pt
        with _pt.raises(ValueError, match="maximum size"):
            Lexer("x" * (Lexer.MAX_SOURCE_SIZE + 1))

    def test_reset_keeps_source(self) -> None:
        """reset(source=None) keeps the original source."""
        lexer = Lexer("x := 1")
        lexer.tokenize()
        lexer.reset()
        tokens = lexer.tokenize()
        assert tokens[0].value == "x"

    def test_re_lex_after_reset(self) -> None:
        """Re-lexing after reset produces fresh tokens."""
        lexer = Lexer("a")
        first = lexer.tokenize()
        lexer.reset("b")
        second = lexer.tokenize()
        assert first[0].value == "a"
        assert second[0].value == "b"

    def test_decimal_only(self) -> None:
        """A lone decimal point is DOT, not part of a number."""
        tokens, _ = _lex("a.b")
        types = _types(tokens)
        assert TokenType.DOT in types

    def test_number_then_dot(self) -> None:
        """Number followed by dot (member access) is handled."""
        tokens, _ = _lex("WDO.close")
        types = _types(tokens)
        assert TokenType.DOT in types

    def test_unicode_identifier(self) -> None:
        """Unicode characters in identifiers are handled."""
        tokens, _ = _lex("Preço")
        assert tokens[0].type == TokenType.IDENTIFIER
