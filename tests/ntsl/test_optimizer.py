"""Tests for the NTSL Compiler Optimizations (Sprint 11.9)."""
from __future__ import annotations

import pytest

from engine.ntsl.optimizer import (
    ASTReusePool,
    BenchmarkSuite,
    ConstantFolder,
    DeadCodeEliminator,
    IncrementalCompiler,
    LexerCache,
    ParserCache,
    ProfileReport,
)
from engine.ntsl.ast_nodes import (
    BinaryExpression,
    BlockStatement,
    IfStatement,
    LiteralExpression,
)
from engine.ntsl.lexer import Lexer
from engine.ntsl.parser import Parser
from engine.ntsl.tokens import SourcePosition, Token, TokenType

_P = SourcePosition()


def _lit_int(v):
    return LiteralExpression(position=_P, value=str(v), literal_type=TokenType.INTEGER_LITERAL)

def _lit_float(v):
    return LiteralExpression(position=_P, value=str(v), literal_type=TokenType.FLOAT_LITERAL)

def _lit_bool(v):
    return LiteralExpression(position=_P, value=str(v), literal_type=TokenType.TRUE if v else TokenType.FALSE)

def _atrib(nome):
    # Ramo nao vazio: um bloco vazio seria removido pela regra de bloco vazio
    # e o teste do if constante mediria duas regras de uma vez.
    from engine.ntsl.ast_nodes import AssignmentStatement, IdentifierExpression
    return AssignmentStatement(
        position=_P, target=IdentifierExpression(position=_P, name=nome), value=_lit_int(1),
    )


# ---------------------------------------------------------------------------
# LexerCache
# ---------------------------------------------------------------------------

class TestLexerCache:
    def test_tokenize_returns_tokens(self) -> None:
        cache = LexerCache()
        tokens = cache.tokenize("begin end")
        assert len(tokens) >= 3

    def test_cache_hit(self) -> None:
        cache = LexerCache()
        cache.tokenize("var x : Float;")
        cache.tokenize("var x : Float;")
        assert cache.hits == 1
        assert cache.misses == 1
        assert cache.hit_rate == 0.5

    def test_different_sources_miss(self) -> None:
        cache = LexerCache()
        cache.tokenize("begin end")
        cache.tokenize("var x : Float;")
        assert cache.misses == 2
        assert cache.hits == 0

    def test_invalidate(self) -> None:
        cache = LexerCache()
        cache.tokenize("begin end")
        cache.invalidate("begin end")
        cache.tokenize("begin end")
        assert cache.misses == 2

    def test_clear(self) -> None:
        cache = LexerCache()
        cache.tokenize("begin end")
        cache.clear()
        assert cache.size == 0

    def test_eviction(self) -> None:
        cache = LexerCache(max_entries=2)
        cache.tokenize("a")
        cache.tokenize("b")
        cache.tokenize("c")
        assert cache.size <= 2


# ---------------------------------------------------------------------------
# ParserCache
# ---------------------------------------------------------------------------

class TestParserCache:
    def test_parse_returns_program(self) -> None:
        cache = ParserCache()
        tokens = Lexer("begin end").tokenize()
        prog = cache.parse(tokens)
        assert prog is not None

    def test_cache_hit(self) -> None:
        cache = ParserCache()
        tokens = Lexer("begin end").tokenize()
        cache.parse(tokens)
        cache.parse(tokens)
        assert cache.hits == 1
        assert cache.misses == 1

    def test_clear(self) -> None:
        cache = ParserCache()
        tokens = Lexer("begin end").tokenize()
        cache.parse(tokens)
        cache.clear()
        assert cache.hit_rate == 0.0


# ---------------------------------------------------------------------------
# ASTReusePool
# ---------------------------------------------------------------------------

class TestASTReusePool:
    def test_intern_literal(self) -> None:
        pool = ASTReusePool()
        lit1 = _lit_int(42)
        lit2 = _lit_int(42)
        r1 = pool.intern(lit1)
        r2 = pool.intern(lit2)
        assert r1 is r2

    def test_different_values_not_deduped(self) -> None:
        pool = ASTReusePool()
        lit1 = pool.intern(_lit_int(1))
        lit2 = pool.intern(_lit_int(2))
        assert lit1 is not lit2

    def test_non_poolable_returned(self) -> None:
        pool = ASTReusePool()
        node = BinaryExpression(
            position=_P,
            left=_lit_int(1),
            operator=Token(TokenType.PLUS, "+", _P),
            right=_lit_int(2),
        )
        result = pool.intern(node)
        assert result is node

    def test_dedup_rate(self) -> None:
        pool = ASTReusePool()
        pool.intern(_lit_int(1))
        pool.intern(_lit_int(1))
        assert pool.dedup_rate == 0.5


# ---------------------------------------------------------------------------
# IncrementalCompiler
# ---------------------------------------------------------------------------

class TestIncrementalCompiler:
    def test_compile_returns_program(self) -> None:
        compiler = IncrementalCompiler()
        result = compiler.compile("begin end")
        assert result.program is not None
        assert not result.from_cache

    def test_cache_hit_on_same_source(self) -> None:
        compiler = IncrementalCompiler()
        r1 = compiler.compile("begin end")
        r2 = compiler.compile("begin end")
        assert not r1.from_cache
        assert r2.from_cache

    def test_cache_miss_on_different_source(self) -> None:
        compiler = IncrementalCompiler()
        compiler.compile("begin end")
        r2 = compiler.compile("var x : Float; begin x := 1; end")
        assert not r2.from_cache

    def test_invalidate(self) -> None:
        compiler = IncrementalCompiler()
        compiler.compile("begin end")
        compiler.invalidate()
        r2 = compiler.compile("begin end")
        assert not r2.from_cache


# ---------------------------------------------------------------------------
# ConstantFolder
# ---------------------------------------------------------------------------

class TestConstantFolder:
    def test_fold_integer_addition(self) -> None:
        folder = ConstantFolder()
        expr = BinaryExpression(
            position=_P,
            left=_lit_int(2),
            operator=Token(TokenType.PLUS, "+", _P),
            right=_lit_int(3),
        )
        result = folder.fold(expr)
        assert isinstance(result, LiteralExpression)
        assert int(result.value) == 5
        assert folder.folded_count == 1

    def test_fold_float_addition(self) -> None:
        folder = ConstantFolder()
        expr = BinaryExpression(
            position=_P,
            left=_lit_float("2.5"),
            operator=Token(TokenType.PLUS, "+", _P),
            right=_lit_float("3.5"),
        )
        result = folder.fold(expr)
        assert isinstance(result, LiteralExpression)
        assert float(result.value) == 6.0

    def test_fold_multiplication(self) -> None:
        folder = ConstantFolder()
        expr = BinaryExpression(
            position=_P,
            left=_lit_int(4),
            operator=Token(TokenType.STAR, "*", _P),
            right=_lit_int(5),
        )
        result = folder.fold(expr)
        assert isinstance(result, LiteralExpression)
        assert int(result.value) == 20

    def test_fold_division_int_exact(self) -> None:
        folder = ConstantFolder()
        expr = BinaryExpression(
            position=_P,
            left=_lit_int(10),
            operator=Token(TokenType.SLASH, "/", _P),
            right=_lit_int(2),
        )
        result = folder.fold(expr)
        assert isinstance(result, LiteralExpression)
        assert int(result.value) == 5

    def test_fold_division_int_inexact(self) -> None:
        folder = ConstantFolder()
        expr = BinaryExpression(
            position=_P,
            left=_lit_int(7),
            operator=Token(TokenType.SLASH, "/", _P),
            right=_lit_int(2),
        )
        result = folder.fold(expr)
        assert isinstance(result, LiteralExpression)
        assert float(result.value) == 3.5

    def test_fold_division_by_zero(self) -> None:
        folder = ConstantFolder()
        expr = BinaryExpression(
            position=_P,
            left=_lit_int(1),
            operator=Token(TokenType.SLASH, "/", _P),
            right=_lit_int(0),
        )
        result = folder.fold(expr)
        assert result is expr
        assert folder.folded_count == 0

    def test_fold_nested(self) -> None:
        folder = ConstantFolder()
        inner = BinaryExpression(
            position=_P,
            left=_lit_int(3),
            operator=Token(TokenType.STAR, "*", _P),
            right=_lit_int(4),
        )
        outer = BinaryExpression(
            position=_P,
            left=inner,
            operator=Token(TokenType.PLUS, "+", _P),
            right=_lit_int(2),
        )
        result = folder.fold(outer)
        assert isinstance(result, LiteralExpression)
        assert int(result.value) == 14
        assert folder.folded_count == 2

    def test_fold_unary_minus(self) -> None:
        from engine.ntsl.ast_nodes import UnaryExpression
        folder = ConstantFolder()
        expr = UnaryExpression(
            position=_P,
            operator=Token(TokenType.MINUS, "-", _P),
            operand=_lit_int(5),
        )
        result = folder.fold(expr)
        assert isinstance(result, LiteralExpression)
        assert int(result.value) == -5

    def test_no_fold_non_literal(self) -> None:
        from engine.ntsl.ast_nodes import IdentifierExpression
        folder = ConstantFolder()
        id_expr = IdentifierExpression(position=_P, name="x")
        result = folder.fold(id_expr)
        assert result is id_expr
        assert folder.folded_count == 0


# ---------------------------------------------------------------------------
# DeadCodeEliminator
# ---------------------------------------------------------------------------

class TestDeadCodeEliminator:
    def test_eliminate_if_true(self) -> None:
        dce = DeadCodeEliminator()
        node = IfStatement(
            position=_P,
            condition=_lit_bool(True),
            then_branch=_atrib("a"),
            else_branch=_atrib("b"),
        )
        result = dce.eliminate(node)
        assert result is node.then_branch
        assert dce.removed_count == 1

    def test_eliminate_if_false(self) -> None:
        dce = DeadCodeEliminator()
        node = IfStatement(
            position=_P,
            condition=_lit_bool(False),
            then_branch=_atrib("a"),
            else_branch=_atrib("b"),
        )
        result = dce.eliminate(node)
        assert result is node.else_branch
        assert dce.removed_count == 1

    def test_no_eliminate_if_non_literal_cond(self) -> None:
        from engine.ntsl.ast_nodes import IdentifierExpression
        dce = DeadCodeEliminator()
        then_b = BlockStatement(position=_P, statements=[])
        else_b = BlockStatement(position=_P, statements=[])
        node = IfStatement(
            position=_P,
            condition=IdentifierExpression(position=_P, name="x"),
            then_branch=then_b,
            else_branch=else_b,
        )
        result = dce.eliminate(node)
        assert isinstance(result, IfStatement)

    def test_eliminate_empty_block(self) -> None:
        dce = DeadCodeEliminator()
        block = BlockStatement(position=_P, statements=[])
        result = dce.eliminate(block)
        assert result is None

    def test_no_eliminate_assignment(self) -> None:
        from engine.ntsl.ast_nodes import AssignmentStatement, IdentifierExpression
        dce = DeadCodeEliminator()
        node = AssignmentStatement(
            position=_P,
            target=IdentifierExpression(position=_P, name="x"),
            value=_lit_int(1),
        )
        result = dce.eliminate(node)
        assert result is node


# ---------------------------------------------------------------------------
# BenchmarkSuite
# ---------------------------------------------------------------------------

class TestBenchmarkSuite:
    def test_add_defaults(self) -> None:
        suite = BenchmarkSuite()
        suite.add_defaults()
        results = suite.run(iterations=5)
        assert len(results) > 0
        assert all(r.iterations == 5 for r in results)

    def test_add_custom(self) -> None:
        suite = BenchmarkSuite()
        suite.add("custom", "begin end")
        results = suite.run(iterations=3)
        assert len(results) == 1
        assert results[0].name == "custom"

    def test_format_results(self) -> None:
        suite = BenchmarkSuite()
        suite.add("test", "begin end")
        results = suite.run(iterations=3)
        formatted = BenchmarkSuite.format_results(results)
        assert "Benchmark" in formatted
        assert "test" in formatted

    def test_benchmark_times_positive(self) -> None:
        suite = BenchmarkSuite()
        suite.add("t", "begin end")
        results = suite.run(iterations=10)
        assert all(r.mean_time > 0 for r in results)
        assert all(r.min_time <= r.max_time for r in results)


# ---------------------------------------------------------------------------
# ProfileReport
# ---------------------------------------------------------------------------

class TestProfileReport:
    def test_profile_returns_result(self) -> None:
        report = ProfileReport()
        result = report.profile("begin end")
        assert result.total_time > 0
        assert len(result.stages) >= 2
        assert result.source_lines >= 1

    def test_profile_format(self) -> None:
        report = ProfileReport()
        result = report.profile("begin end")
        formatted = result.format()
        assert "Profile" in formatted
        assert "lex" in formatted
        assert "parse" in formatted

    def test_profile_complex_source(self) -> None:
        report = ProfileReport()
        result = report.profile(BenchmarkSuite.SAMPLE_MEDIUM)
        assert result.source_chars > 100
        assert result.total_time > 0
