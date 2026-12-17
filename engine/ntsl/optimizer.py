"""NTSL Compiler Optimizations (Sprint 11.9).

Provides performance optimizations that do not change public APIs:
    - :class:`LexerCache` -- memoizes tokenization by source hash.
    - :class:`ParserCache` -- memoizes parsing by token-stream hash.
    - :class:`ASTReusePool` -- deduplicates identical literal AST nodes.
    - :class:`IncrementalCompiler` -- re-compiles only changed source.
    - :class:`ConstantFolder` -- folds constant expressions at compile time.
    - :class:`DeadCodeEliminator` -- removes unreachable code (safe only).
    - :class:`BenchmarkSuite` -- measures compiler stage performance.
    - :class:`ProfileReport` -- per-stage profiling with timings.
"""
from __future__ import annotations

import hashlib
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .ast_nodes import (
    AssignmentStatement,
    BinaryExpression,
    BlockStatement,
    ExpressionNode,
    IfStatement,
    LiteralExpression,
    ProgramNode,
    StatementNode,
)
from .lexer import Lexer
from .parser import Parser
from .tokens import Token, TokenType


# ---------------------------------------------------------------------------
# Lexer cache
# ---------------------------------------------------------------------------

class LexerCache:
    """Memoizes tokenization results by source-content hash."""

    def __init__(self, max_entries: int = 256) -> None:
        self._cache: Dict[str, Tuple[float, List[Token]]] = {}
        self._max_entries: int = max_entries
        self._hits: int = 0
        self._misses: int = 0

    @staticmethod
    def _hash_source(source: str) -> str:
        return hashlib.blake2b(source.encode("utf-8"), digest_size=16).hexdigest()

    def tokenize(self, source: str, lexer: Optional[Lexer] = None) -> List[Token]:
        key = self._hash_source(source)
        if key in self._cache:
            self._hits += 1
            _, tokens = self._cache[key]
            return list(tokens)
        self._misses += 1
        if lexer is None:
            lexer = Lexer(source)
        tokens = lexer.tokenize()
        if len(self._cache) >= self._max_entries:
            self._evict_oldest()
        self._cache[key] = (time.monotonic(), tokens)
        return list(tokens)

    def _evict_oldest(self) -> None:
        oldest_key = min(self._cache, key=lambda k: self._cache[k][0])
        del self._cache[oldest_key]

    def invalidate(self, source: str) -> None:
        self._cache.pop(self._hash_source(source), None)

    def clear(self) -> None:
        self._cache.clear()
        self._hits = 0
        self._misses = 0

    @property
    def hits(self) -> int:
        return self._hits

    @property
    def misses(self) -> int:
        return self._misses

    @property
    def hit_rate(self) -> float:
        total = self._hits + self._misses
        return self._hits / total if total > 0 else 0.0

    @property
    def size(self) -> int:
        return len(self._cache)


# ---------------------------------------------------------------------------
# Parser cache
# ---------------------------------------------------------------------------

class ParserCache:
    """Memoizes parsing results by token-stream content hash."""

    def __init__(self, max_entries: int = 128) -> None:
        self._cache: Dict[str, Tuple[float, ProgramNode]] = {}
        self._max_entries: int = max_entries
        self._hits: int = 0
        self._misses: int = 0

    @property
    def hits(self) -> int:
        return self._hits

    @property
    def misses(self) -> int:
        return self._misses

    @staticmethod
    def _hash_tokens(tokens: List[Token]) -> str:
        parts = [f"{t.type.value}:{t.value}" for t in tokens]
        return hashlib.blake2b("|".join(parts).encode("utf-8"), digest_size=16).hexdigest()

    def parse(self, tokens: List[Token], parser: Optional[Parser] = None) -> ProgramNode:
        key = self._hash_tokens(tokens)
        if key in self._cache:
            self._hits += 1
            _, ast = self._cache[key]
            return ast
        self._misses += 1
        if parser is None:
            parser = Parser(tokens)
        ast = parser.parse_program()
        if len(self._cache) >= self._max_entries:
            self._evict_oldest()
        self._cache[key] = (time.monotonic(), ast)
        return ast

    def _evict_oldest(self) -> None:
        oldest_key = min(self._cache, key=lambda k: self._cache[k][0])
        del self._cache[oldest_key]

    def clear(self) -> None:
        self._cache.clear()
        self._hits = 0
        self._misses = 0

    @property
    def hit_rate(self) -> float:
        total = self._hits + self._misses
        return self._hits / total if total > 0 else 0.0


# ---------------------------------------------------------------------------
# AST reuse pool
# ---------------------------------------------------------------------------

class ASTReusePool:
    """Deduplicates identical literal AST nodes.

    Only :class:`LiteralExpression` nodes are pooled since they are
    immutable (value + literal_type).
    """

    def __init__(self) -> None:
        self._pool: Dict[Tuple[str, str], LiteralExpression] = {}
        self._requests: int = 0
        self._deduped: int = 0

    def intern(self, node: ExpressionNode) -> ExpressionNode:
        self._requests += 1
        if not isinstance(node, LiteralExpression):
            return node
        key = (node.value, str(node.literal_type))
        if key in self._pool:
            self._deduped += 1
            return self._pool[key]
        self._pool[key] = node
        return node

    @property
    def dedup_rate(self) -> float:
        return self._deduped / self._requests if self._requests > 0 else 0.0

    @property
    def pool_size(self) -> int:
        return len(self._pool)


# ---------------------------------------------------------------------------
# Incremental compiler
# ---------------------------------------------------------------------------

@dataclass
class IncrementalResult:
    """Result of an incremental compilation."""
    program: ProgramNode
    from_cache: bool = False
    lex_time: float = 0.0
    parse_time: float = 0.0
    total_time: float = 0.0


class IncrementalCompiler:
    """Re-compiles only changed source."""

    def __init__(self) -> None:
        self._lexer_cache: LexerCache = LexerCache()
        self._parser_cache: ParserCache = ParserCache()
        self._last_source_hash: Optional[str] = None
        self._last_ast: Optional[ProgramNode] = None

    def compile(self, source: str) -> IncrementalResult:
        t0 = time.perf_counter()
        source_hash = LexerCache._hash_source(source)
        if source_hash == self._last_source_hash and self._last_ast is not None:
            return IncrementalResult(
                program=self._last_ast, from_cache=True,
                total_time=time.perf_counter() - t0,
            )
        t_lex = time.perf_counter()
        tokens = self._lexer_cache.tokenize(source)
        lex_time = time.perf_counter() - t_lex
        t_parse = time.perf_counter()
        program = self._parser_cache.parse(tokens)
        parse_time = time.perf_counter() - t_parse
        self._last_source_hash = source_hash
        self._last_ast = program
        return IncrementalResult(
            program=program, from_cache=False,
            lex_time=lex_time, parse_time=parse_time,
            total_time=time.perf_counter() - t0,
        )

    def invalidate(self) -> None:
        self._lexer_cache.clear()
        self._parser_cache.clear()
        self._last_source_hash = None
        self._last_ast = None

    @property
    def lexer_cache(self) -> LexerCache:
        return self._lexer_cache

    @property
    def parser_cache(self) -> ParserCache:
        return self._parser_cache


# ---------------------------------------------------------------------------
# Constant folder
# ---------------------------------------------------------------------------

def _is_int_literal(node: ExpressionNode) -> bool:
    """Check if a node is an integer literal."""
    return (isinstance(node, LiteralExpression)
            and node.literal_type == TokenType.INTEGER_LITERAL)


def _is_float_literal(node: ExpressionNode) -> bool:
    """Check if a node is a float literal."""
    return (isinstance(node, LiteralExpression)
            and node.literal_type == TokenType.FLOAT_LITERAL)


def _is_bool_literal(node: ExpressionNode) -> bool:
    """Check if a node is a boolean literal."""
    return (isinstance(node, LiteralExpression)
            and node.literal_type in (TokenType.TRUE, TokenType.FALSE))


class ConstantFolder:
    """Folds constant expressions at compile time.

    Replaces constant arithmetic with literal results.
    Only folds when both operands are literals and the operator
    is arithmetic (+, -, *, /).
    """

    _FOLDABLE_OPS = {
        TokenType.PLUS, TokenType.MINUS,
        TokenType.STAR, TokenType.SLASH,
    }

    def __init__(self) -> None:
        self._folded: int = 0
        self._visited: int = 0

    def fold(self, node: ExpressionNode) -> ExpressionNode:
        self._visited += 1
        if isinstance(node, BinaryExpression):
            return self._fold_binary(node)
        if isinstance(node, UnaryExpression):
            return self._fold_unary(node)
        return node

    def _fold_binary(self, node: BinaryExpression) -> ExpressionNode:
        left = self.fold(node.left)
        right = self.fold(node.right)

        # Only fold when both are numeric or both are string (for concat)
        if not isinstance(left, LiteralExpression) or not isinstance(right, LiteralExpression):
            if left is node.left and right is node.right:
                return node
            return BinaryExpression(
                left=left, operator=node.operator,
                right=right, position=node.position,
            )

        if node.operator.type not in self._FOLDABLE_OPS:
            return node

        result = self._compute(left, node.operator.type, right, node)
        if result is not None:
            self._folded += 1
            return result
        return node

    def _fold_unary(self, node: UnaryExpression) -> ExpressionNode:
        operand = self.fold(node.operand)
        if not isinstance(operand, LiteralExpression):
            if operand is node.operand:
                return node
            return UnaryExpression(
                operator=node.operator, operand=operand,
                position=node.position,
            )
        if node.operator.type == TokenType.MINUS:
            if _is_int_literal(operand):
                self._folded += 1
                return LiteralExpression(
                    value=str(-int(operand.value)),
                    literal_type=TokenType.INTEGER_LITERAL,
                    position=node.position,
                )
            if _is_float_literal(operand):
                self._folded += 1
                return LiteralExpression(
                    value=str(-float(operand.value)),
                    literal_type=TokenType.FLOAT_LITERAL,
                    position=node.position,
                )
        if node.operator.type == TokenType.NOT:
            if _is_bool_literal(operand):
                self._folded += 1
                new_val = operand.literal_type == TokenType.FALSE
                return LiteralExpression(
                    value=str(new_val),
                    literal_type=TokenType.TRUE if new_val else TokenType.FALSE,
                    position=node.position,
                )
        return node

    @staticmethod
    def _compute(
        left: LiteralExpression,
        op: TokenType,
        right: LiteralExpression,
        node: BinaryExpression,
    ) -> Optional[LiteralExpression]:
        """Compute a constant binary operation."""
        # Determine numeric types
        left_is_int = _is_int_literal(left)
        left_is_float = _is_float_literal(left)
        right_is_int = _is_int_literal(right)
        right_is_float = _is_float_literal(right)

        if not (left_is_int or left_is_float) or not (right_is_int or right_is_float):
            return None

        lv = float(left.value) if left_is_float else int(left.value)
        rv = float(right.value) if right_is_float else int(right.value)

        try:
            if op == TokenType.PLUS:
                result = lv + rv
            elif op == TokenType.MINUS:
                result = lv - rv
            elif op == TokenType.STAR:
                result = lv * rv
            elif op == TokenType.SLASH:
                if rv == 0:
                    return None
                if left_is_int and right_is_int and int(lv) % int(rv) == 0:
                    result = int(lv) // int(rv)
                else:
                    result = lv / rv
            else:
                return None
        except (TypeError, ValueError, OverflowError, ZeroDivisionError):
            return None

        pos = node.position
        if isinstance(result, int):
            return LiteralExpression(
                value=str(result),
                literal_type=TokenType.INTEGER_LITERAL,
                position=pos,
            )
        return LiteralExpression(
            value=str(result),
            literal_type=TokenType.FLOAT_LITERAL,
            position=pos,
        )

    @property
    def folded_count(self) -> int:
        return self._folded

    @property
    def visited_count(self) -> int:
        return self._visited


# ---------------------------------------------------------------------------
# Dead code elimination
# ---------------------------------------------------------------------------

from .ast_nodes import UnaryExpression


class DeadCodeEliminator:
    """Eliminates unreachable code from the AST.

    Removes code that can never execute:
        - Statements after ``if False`` (takes else branch).
        - Statements after ``if True`` (takes then branch).
        - Empty blocks.

    Conservative: only removes code that is provably unreachable.
    """

    def __init__(self) -> None:
        self._removed: int = 0

    def eliminate(self, node: StatementNode) -> Optional[StatementNode]:
        if isinstance(node, IfStatement):
            return self._eliminate_if(node)
        if isinstance(node, BlockStatement):
            return self._eliminate_block(node)
        return node

    def _eliminate_if(self, node: IfStatement) -> Optional[StatementNode]:
        then_branch = self.eliminate(node.then_branch) if node.then_branch else None
        else_branch = self.eliminate(node.else_branch) if node.else_branch else None

        cond = node.condition
        if isinstance(cond, LiteralExpression):
            if cond.literal_type == TokenType.TRUE:
                self._removed += 1
                return then_branch
            if cond.literal_type == TokenType.FALSE:
                self._removed += 1
                return else_branch

        if then_branch is node.then_branch and else_branch is node.else_branch:
            return node
        return IfStatement(
            condition=node.condition,
            then_branch=then_branch,
            else_branch=else_branch,
            position=node.position,
        )

    def _eliminate_block(self, node: BlockStatement) -> Optional[StatementNode]:
        new_statements: List[StatementNode] = []
        for stmt in node.statements:
            optimized = self.eliminate(stmt)
            if optimized is not None:
                new_statements.append(optimized)
            else:
                self._removed += 1
        if not new_statements:
            self._removed += 1
            return None
        if len(new_statements) == 1 and isinstance(new_statements[0], BlockStatement):
            return new_statements[0]
        return BlockStatement(statements=new_statements, position=node.position)

    @property
    def removed_count(self) -> int:
        return self._removed


# ---------------------------------------------------------------------------
# Benchmark suite
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkResult:
    """Result of a single benchmark."""
    name: str
    iterations: int
    total_time: float
    mean_time: float
    median_time: float
    min_time: float
    max_time: float
    stdev_time: float

    def format(self) -> str:
        return (
            f"  {self.name:40s} "
            f"n={self.iterations:4d}  "
            f"mean={self.mean_time * 1e6:8.1f}us  "
            f"med={self.median_time * 1e6:8.1f}us  "
            f"min={self.min_time * 1e6:8.1f}us  "
            f"max={self.max_time * 1e6:8.1f}us"
        )


class BenchmarkSuite:
    """Benchmark suite for measuring compiler stage performance."""

    SAMPLE_SIMPLE = (
        "input Periodo(20);"
        "var media : Float;"
        "begin"
        "  media := Media(Periodo, Close);"
        "  if Close > media then BuyAtMarket;"
        "end"
    )
    SAMPLE_MEDIUM = (
        "input Periodo(14);"
        "input StopLoss(100);"
        "var rsi : Float;"
        "var atr : Float;"
        "var stopPrice : Float;"
        "begin"
        "  rsi := RSI(Periodo, Close);"
        "  atr := ATR(14, High, Low, Close);"
        "  if CrossOver(Close, Media(Periodo, Close)) and rsi < 70 then begin"
        "    BuyAtMarket;"
        "    stopPrice := Close - atr * 2;"
        "  end;"
        "  if IsBought and Close < stopPrice then"
        "    ClosePosition;"
        "end"
    )
    SAMPLE_COMPLEX = (
        "input FastLen(12);"
        "input SlowLen(26);"
        "input SignalLen(9);"
        "var macd : Float;"
        "var signal : Float;"
        "var histogram : Float;"
        "var trend : Integer;"
        "var bars : Integer;"
        "begin"
        "  bars := 0;"
        "  for trend := 1 to 10 do begin"
        "    macd := MACD(FastLen, SlowLen, SignalLen, Close);"
        "    signal := MediaExp(SignalLen, macd);"
        "    histogram := macd - signal;"
        "    if histogram > 0 and trend > 5 then"
        "      bars := bars + 1;"
        "  end;"
        "  if bars > 3 then BuyAtMarket;"
        "end"
    )

    def __init__(self) -> None:
        self._benchmarks: Dict[str, str] = {}

    def add(self, name: str, source: str) -> None:
        self._benchmarks[name] = source

    def add_defaults(self) -> None:
        self.add("lex_simple", self.SAMPLE_SIMPLE)
        self.add("lex_medium", self.SAMPLE_MEDIUM)
        self.add("lex_complex", self.SAMPLE_COMPLEX)
        self.add("parse_simple", self.SAMPLE_SIMPLE)
        self.add("parse_medium", self.SAMPLE_MEDIUM)
        self.add("parse_complex", self.SAMPLE_COMPLEX)
        self.add("compile_simple", self.SAMPLE_SIMPLE)
        self.add("compile_medium", self.SAMPLE_MEDIUM)
        self.add("compile_complex", self.SAMPLE_COMPLEX)
        self.add("cached_compile", self.SAMPLE_SIMPLE)

    def run(self, iterations: int = 100) -> List[BenchmarkResult]:
        results: List[BenchmarkResult] = []
        inc_compiler = IncrementalCompiler()

        for name, source in sorted(self._benchmarks.items()):
            times: List[float] = []
            for _ in range(iterations):
                if name.startswith("lex_"):
                    t0 = time.perf_counter()
                    Lexer(source).tokenize()
                    times.append(time.perf_counter() - t0)
                elif name.startswith("parse_"):
                    tokens = Lexer(source).tokenize()
                    t0 = time.perf_counter()
                    Parser(tokens).parse_program()
                    times.append(time.perf_counter() - t0)
                elif name.startswith("cached_"):
                    t0 = time.perf_counter()
                    inc_compiler.compile(source)
                    times.append(time.perf_counter() - t0)
                else:
                    # "compile_*" e nomes livres (add("meu_teste", ...)) medem lex + parse.
                    t0 = time.perf_counter()
                    Parser(Lexer(source).tokenize()).parse_program()
                    times.append(time.perf_counter() - t0)

            results.append(BenchmarkResult(
                name=name, iterations=iterations,
                total_time=sum(times),
                mean_time=statistics.mean(times),
                median_time=statistics.median(times),
                min_time=min(times), max_time=max(times),
                stdev_time=statistics.stdev(times) if len(times) > 1 else 0.0,
            ))
        return results

    @staticmethod
    def format_results(results: List[BenchmarkResult]) -> str:
        lines = ["", "=" * 80, "NTSL Compiler Benchmark Suite", "=" * 80, ""]
        for r in results:
            lines.append(r.format())
        lines.extend(["", "=" * 80])
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Profile report
# ---------------------------------------------------------------------------

@dataclass
class StageProfile:
    stage: str
    duration: float
    detail: str = ""


class ProfileReport:
    """Per-stage compiler profiling."""

    @dataclass
    class ProfileResult:
        stages: List[StageProfile] = field(default_factory=list)
        total_time: float = 0.0
        source_lines: int = 0
        source_chars: int = 0

        def format(self) -> str:
            lines = ["", "=" * 60, "NTSL Compiler Profile Report", "=" * 60,
                     f"Source: {self.source_lines} lines, {self.source_chars} chars",
                     f"Total: {self.total_time * 1e3:.2f} ms", "",
                     "Per-stage breakdown:"]
            for s in self.stages:
                pct = (s.duration / self.total_time * 100) if self.total_time > 0 else 0
                lines.append(f"  {s.stage:20s} {s.duration * 1e6:10.1f} us  ({pct:5.1f}%)")
            lines.extend(["", "=" * 60])
            return "\n".join(lines)

    def profile(self, source: str) -> "ProfileReport.ProfileResult":
        t_total = time.perf_counter()
        stages: List[StageProfile] = []

        t0 = time.perf_counter()
        tokens = Lexer(source).tokenize()
        stages.append(StageProfile("lex", time.perf_counter() - t0, f"{len(tokens)} tokens"))

        t0 = time.perf_counter()
        ast = Parser(tokens).parse_program()
        stages.append(StageProfile("parse", time.perf_counter() - t0, "AST built"))

        # As instrucoes ficam no bloco principal (begin...end), nao no ProgramNode.
        statements = ast.body.statements if ast.body is not None else []

        t0 = time.perf_counter()
        folder = ConstantFolder()
        for stmt in statements:
            if hasattr(stmt, "condition") and isinstance(stmt, IfStatement):
                if stmt.condition is not None:
                    stmt.condition = folder.fold(stmt.condition)
        stages.append(StageProfile("fold", time.perf_counter() - t0, f"{folder.folded_count} folded"))

        t0 = time.perf_counter()
        dce = DeadCodeEliminator()
        for i, stmt in enumerate(statements):
            result = dce.eliminate(stmt)
            if result is not None:
                statements[i] = result
        stages.append(StageProfile("dce", time.perf_counter() - t0, f"{dce.removed_count} removed"))

        total = time.perf_counter() - t_total
        return self.ProfileResult(
            stages=stages, total_time=total,
            source_lines=source.count("\n") + 1,
            source_chars=len(source),
        )
