"""NTSL Runtime engine (Sprint 11.6).

Executes NTSL strategies bar-by-bar, integrating with the South Krenak
Quant Lab BacktestEngine, Portfolio, and execution layer.

Responsibilities:
    - Execute AST nodes bar-by-bar
    - Manage series with historical indexing
    - Resolve variables, inputs, and constants
    - Evaluate expressions (arithmetic, logical, relational)
    - Dispatch built-in function calls (indicators, trading, plotting)
    - Track orders via the execution context
    - Maintain bar state (current bar, bar count, etc.)
    - Support execution tracing and debugger hooks

The runtime is designed to be embedded in a :class:`BacktestEngine`
run loop.  Each bar, the engine calls :meth:`NTSLRuntime.on_bar`,
which evaluates the strategy's main body against the current candle.

Example::

    from engine.ntsl import Lexer, Parser, SemanticAnalyzer
    from engine.ntsl.runtime import NTSLRuntime, RuntimeConfig

    # Compile
    lexer = Lexer(source)
    tokens = lexer.tokenize()
    parser = Parser(tokens, lexer.diagnostics)
    ast = parser.parse_program()
    SemanticAnalyzer(lexer.diagnostics).analyze(ast)

    # Execute
    config = RuntimeConfig(initial_capital=Decimal("100000"))
    runtime = NTSLRuntime(ast, config)
    for candle in candles:
        runtime.on_bar(candle)

Architectural principle: all internal Runtime APIs work in points.
Orders, fills, positions, OpenResult()/DailyResult() and every other
NTSL-visible builtin, equity tracking used for internal logic - all of
it is points, unconditionally, regardless of whether a RuntimeConfig
carries an instrument_spec. Currency conversion belongs exclusively to
the presentation/reporting layer (engine/instruments/PnLCalculator,
exposed as NTSLRuntime.pnl_calculator), applied only when a caller
outside the runtime explicitly asks for a monetary figure on
already-computed points data - never inside execution/signal logic.
This is a permanent design boundary, not a migration-in-progress
placeholder: it keeps execution behavior fully independent of
instrument metadata, which is what makes the runtime's behavior
reproducible regardless of which (or whether an) InstrumentSpec is
configured.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Callable, Dict, Iterator, List, Optional, Union
import logging
import sys

from engine.instruments import InstrumentSpec, PnLCalculator

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

# Configure module loggers.
#
# Rodada 41: this used to hardcode DEBUG unconditionally on every
# import, regardless of any app-level logging config or environment -
# and _eval_binary() (below) logs one DEBUG line per binary operation,
# the single most-called expression evaluator in the whole runtime.
# For a backtest with real multi-week warmup (tens of thousands of
# bars, needed for indicators like EMA21/MACD(26) to actually converge
# before comparing against a live-platform trade log - see
# the development history), this made a run that should take
# well under a minute take 30+ minutes, entirely on logging overhead
# with zero debugging value in a normal run. INFO matches the sibling
# "south_krenak.ntsl" logger's existing default; DEBUG remains available by
# raising these loggers' level at runtime for an actual debugging
# session.
logging.getLogger("south_krenak.ntsl.runtime").setLevel(logging.INFO)
logging.getLogger("south_krenak.ntsl").setLevel(logging.INFO)
logging.getLogger("south_krenak.ntsl.execution").setLevel(logging.INFO)
logging.getLogger("south_krenak.ntsl.position").setLevel(logging.INFO)

# Create console handler with custom formatter for NTSL runtime
ntsl_handler = logging.StreamHandler(sys.stdout)
ntsl_handler.setLevel(logging.DEBUG)
ntsl_formatter = logging.Formatter(
    '%(asctime)s | %(name)-25s | %(levelname)-8s | %(message)s',
    datefmt='%H:%M:%S'
)
ntsl_handler.setFormatter(ntsl_formatter)

# Add handler to ntsl loggers (if not already added)
for logger_name in ["south_krenak.ntsl.runtime", "south_krenak.ntsl", "south_krenak.ntsl.execution", "south_krenak.ntsl.position"]:
    lg = logging.getLogger(logger_name)
    if not lg.handlers:
        lg.addHandler(ntsl_handler)
        lg.propagate = False

# Module loggers
logger = logging.getLogger("south_krenak.ntsl.runtime")
ntsl_logger = logging.getLogger("south_krenak.ntsl")
execution_logger = logging.getLogger("south_krenak.ntsl.execution")
position_logger = logging.getLogger("south_krenak.ntsl.position")

from .ast_nodes import (
    ArrayAccessExpression,
    AssignmentStatement,
    BinaryExpression,
    BlockStatement,
    ConstDeclaration,
    ExpressionNode,
    ExpressionStatement,
    ForStatement,
    FunctionCallExpression,
    FunctionDeclaration,
    IdentifierExpression,
    IfStatement,
    InputDeclaration,
    LineIndexExpression,
    LiteralExpression,
    MemberAccessExpression,
    Node,
    ProcedureDeclaration,
    ProgramNode,
    RepeatStatement,
    SeriesAccessExpression,
    StatementNode,
    TradingStatement,
    UnaryExpression,
    VariableDeclaration,
    WhileStatement,
)
from .stdlib import KNOWN_SERIES_NAMES, SERIES_ARG_INDEX, fold_builtin_name
from .tokens import SourcePosition, TokenType
from .types import NTSLType, TypeKind


# ---------------------------------------------------------------------------
# Runtime configuration
# ---------------------------------------------------------------------------

@dataclass
class RuntimeConfig:
    """Configuration for the NTSL runtime.

    Attributes:
        initial_capital: Starting capital for the strategy.
        default_quantity: Default order quantity when not specified.
        max_bars_back: Maximum number of bars to keep in series history.
        enable_tracing: Whether to record execution trace.
        enable_debugger: Whether to invoke debugger hooks.
    """

    initial_capital: Decimal = field(default_factory=lambda: Decimal("100000"))
    default_quantity: Decimal = field(default_factory=lambda: Decimal("1"))
    max_bars_back: int = 1000
    enable_tracing: bool = False
    enable_debugger: bool = False
    # Total bar count of the dataset, known upfront in a backtest (unlike a
    # live feed) - lets LastBarOnChart() (manual NTSL (Nelogica) 18.11)
    # answer correctly instead of the tautology that results from comparing
    # bar_index against bar_count while still inside on_bar() for that same
    # bar (bar_count has already been incremented by then, so the two are
    # ALWAYS equal). None when the caller doesn't know/pass it - see
    # BuiltinDispatcher.call()'s "lastbaronchart" branch for the fallback.
    total_bars: Optional[int] = None
    # Mirrors Profit Pro's "Zerar Posicao" execution-panel option
    # (manual NTSL (Nelogica) ~line 1446: "e possivel marcar a opcao
    # Zerar Posicao para que, ao final do intervalo, todas as posicoes
    # abertas" sejam fechadas) - a per-strategy PLATFORM setting, not
    # default script behavior, so this defaults to False (unchanged
    # behavior unless a caller explicitly opts in). When True, any open
    # position is force-flattened once a bar's clock time reaches
    # session_end_time - see NTSLRuntime._process_session_end_flatten().
    flatten_at_session_end: bool = False
    session_end_time: int = 1758  # HHMM - just before B3's typical WIN/WDO regular-session close
    # Mirrors Profit Pro's "Horarios de Operacao" execution-panel
    # option (manual NTSL (Nelogica) 10.5) - two INDEPENDENT,
    # optional order-submission gates (both can be set at once; a
    # suspension window can sit inside a wider execution window, e.g.
    # to skip a lunchtime volatility spike). Neither affects order
    # FILLING - only whether _place_order() accepts a NEW order this
    # bar; resting/pending orders placed earlier keep being checked
    # against the market normally either way, matching the manual's own
    # "a estrategia nao sera pausada, mas deixara de enviar novas
    # ordens" wording. All None/False by default - unchanged behavior
    # unless a caller explicitly opts in.
    #
    # Intervalo de Execucao: orders only accepted with
    # execution_window_start <= bar HHMM <= execution_window_end. None
    # for either bound = that side is unbounded (matches "no start
    # configured" / "no end configured" in the real panel).
    execution_window_start: Optional[int] = None  # HHMM
    execution_window_end: Optional[int] = None  # HHMM
    # Zerar Posicao at the END of the execution window (manual: "e
    # possivel marcar a opcao Zerar Posicao para que, ao final do
    # intervalo, todas as posicoes abertas sejam encerradas").
    execution_window_flatten: bool = False
    #
    # Intervalo de Suspensao: orders REJECTED while
    # suspension_window_start <= bar HHMM <= suspension_window_end.
    suspension_window_start: Optional[int] = None  # HHMM
    suspension_window_end: Optional[int] = None  # HHMM
    # Zerar Posicao at the START of the suspension window (manual: "e
    # possivel habilitar a opcao Zerar Posicao para forcar o
    # encerramento de posicoes abertas no INICIO do intervalo de
    # suspensao" - deliberately the opposite boundary from
    # execution_window_flatten above).
    suspension_window_flatten: bool = False
    # Optional per-asset financial metadata (engine/instruments/spec.py).
    # Purely additive: when None (every caller today - the whole
    # equivalence suite, every existing test), nothing about execution
    # or reporting changes even slightly. When provided, NTSLRuntime
    # exposes a PnLCalculator (see NTSLRuntime.pnl_calculator) for
    # EXTERNAL callers (the API/report layer) to convert already-
    # computed points-based figures (fills, equity curves) into
    # currency - never used internally by order/fill/position logic or
    # by any NTSL-visible builtin (OpenResult, DailyResult, etc.),
    # which continue reading/writing points unconditionally regardless
    # of whether this is set. See NTSLRuntime.__init__ and the
    # "openresult"/"dailyresult" dispatcher branches for the exact
    # boundary of what this does and does not touch.
    instrument_spec: Optional[InstrumentSpec] = None


# ---------------------------------------------------------------------------
# Runtime value type
# ---------------------------------------------------------------------------

class AssetRef:
    """A declared multi-asset reference (manual NTSL (Nelogica) 4.4's
    "Correlacao de multiplos ativos" resource, e.g. ``const WDO =
    Asset("WDOFUT", feedBMF);``). Carries only the ticker/feed it was
    constructed with - South Krenak loads a single symbol's OHLCV per
    backtest, so there is no real market data available for any OTHER
    asset than the one the runtime is currently processing. Member
    access (``WDO.close``) and GetAsset/GetFeed honor this: they answer
    correctly (ticker/feed echoed back, or the real series) when the
    AssetRef's ticker matches the currently-loaded symbol, and return a
    documented "no data" default otherwise - never fabricated values."""

    __slots__ = ("ticker", "feed")

    def __init__(self, ticker: str, feed: str) -> None:
        self.ticker = ticker
        self.feed = feed

    def __repr__(self) -> str:
        return f"AssetRef({self.ticker!r}, {self.feed!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, AssetRef) and self.ticker == other.ticker and self.feed == other.feed

    def __hash__(self) -> int:
        return hash((self.ticker, self.feed))


RuntimeValue = Union[Decimal, int, float, bool, str, AssetRef, None]


class _VarRef:
    """Marker wrapping the name of an Integer[var] output argument
    (candlestick pattern detectors, e.g. C_Doji-style "out oHammer"
    parameters). Never reaches user code - the dispatcher unwraps it and
    writes the result back via RuntimeEnvironment.assign(), the same
    write path an ordinary ":=" statement already uses."""

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name


class VetorNTSL(list):
    """Valor de uma variavel ``Array[ini..fim] of Tipo``.

    Lista indexada pelo proprio indice do NTSL (posicoes abaixo de ``ini``
    existem mas ficam fora da faixa valida). ``nome[i]`` le o elemento i -
    nunca o historico da variavel - e ``nome[i] := x`` grava nele. Como e
    lista, o fim de barra nao a empurra para o historico (so Decimal/bool).
    """

    def __init__(self, nome: str, ini: int, fim: int, padrao: RuntimeValue) -> None:
        super().__init__([padrao] * (fim + 1))
        self.nome = nome
        self.ini = ini
        self.fim = fim


# ---------------------------------------------------------------------------
# Series buffer
# ---------------------------------------------------------------------------

@dataclass
class SeriesBuffer:
    """Historical series buffer for a data stream (Open, Close, etc.).

    Stores values indexed by bar offset.  Index 0 is the current bar,
    index 1 is the previous bar, etc.

    Attributes:
        name: Series name (e.g., "Close", "Open").
        values: List of values (newest at end, oldest at start).
        max_size: Maximum number of bars to retain.
        total_pushed: Bars ever pushed onto this series, uncapped -
            unlike bar_count (== len(values)), this keeps counting past
            max_size once eviction starts, which is exactly the signal
            a recursive-MA cache needs to tell "exactly one bar has
            elapsed since I last computed" from "the buffer just doesn't
            grow anymore because it's full" (see recursive_ma_cache).
        recursive_ma_cache: Incremental state for _ema/_wilder_ma - see
            NTSLRuntime._recursive_ma() for why this lives here (keyed
            per-series so two different series sharing a period, e.g.
            MediaExp(9, Close) and MediaExp(9, vTR), never collide) and
            RuntimeConfig.max_bars_back's docstring / this dataclass's
            total_pushed for why bar_count alone can't drive it.
    """

    name: str
    values: List[Decimal] = field(default_factory=list)
    max_size: int = 1000
    total_pushed: int = 0
    recursive_ma_cache: Dict[tuple, tuple] = field(default_factory=dict)

    def push(self, value: Decimal) -> None:
        """Push a new value onto the series.

        Args:
            value: The value for the current bar.
        """
        self.values.append(value)
        self.total_pushed += 1
        if len(self.values) > self.max_size:
            self.values.pop(0)

    def get(self, offset: int) -> Decimal:
        """Get the value at a given bar offset.

        Offset 0 is the current (most recent) bar, offset 1 is the
        previous bar, etc.

        Args:
            offset: Bar offset (0 = current).

        Returns:
            The value at that offset, or Decimal("0") if out of range.
        """
        if offset < 0 or offset >= len(self.values):
            return Decimal("0")
        return self.values[-(offset + 1)]

    @property
    def current(self) -> Decimal:
        """The current bar value."""
        return self.get(0)

    @property
    def bar_count(self) -> int:
        """Number of bars stored."""
        return len(self.values)


# ---------------------------------------------------------------------------
# Execution trace
# ---------------------------------------------------------------------------

@dataclass
class TraceEntry:
    """A single execution trace entry.

    Attributes:
        bar_index: The bar number being executed.
        node_type: Type name of the AST node being visited.
        details: Optional human-readable description.
    """

    bar_index: int
    node_type: str
    details: str = ""


# ---------------------------------------------------------------------------
# Fill events
# ---------------------------------------------------------------------------

@dataclass
class FillEvent:
    """A single order fill on the LOCAL (context-less) position path -
    the payload passed to callbacks registered via
    NTSLRuntime.register_fill_callback(). Only fires when there is no
    real execution_engine/context wired up (see _place_order): with a
    real broker, fills are that broker's responsibility to report, not
    this runtime's.

    _on_fill_callbacks existed since an early round ("Execution hooks
    (compat with Strategy interface)") but nothing ever invoked them -
    dead infrastructure. Wired up so external tooling (e.g. the
    equivalence test harness in tests/equivalence/) can build a real
    trade log without reaching into internal state.
    """

    bar_index: int
    timestamp: Any
    side: str  # "buy" or "sell"
    quantity: Decimal
    price: Decimal
    realized_pnl: Decimal


# ---------------------------------------------------------------------------
# Pending (resting) orders - local execution path
# ---------------------------------------------------------------------------

@dataclass
class PendingOrder:
    """A resting Limit/Stop/Market order on the LOCAL (context-less)
    execution path.

    BUG FOUND while building the equivalence test suite, against real
    Profit Pro trade exports: _place_order's local-fallback branch used
    to fill EVERY order type immediately, within the SAME bar the script
    decided to trade, at that bar's own Close:

    - Limit/Stop: filled at whatever price was requested, regardless of
      whether the market ever actually traded there (e.g.
      BuyLimit(100000, 1) while the market traded 193900-194100 filled
      instantly at 100000).
    - Market: filled one bar too early - a look-ahead bug. The manual is
      explicit that this can't happen ("so sabemos que um candle foi
      finalizado quando o proximo iniciar" - manual NTSL (Nelogica)
      ~line 1368): a signal computed from bar N's close can only result
      in an order reaching the market starting from bar N+1, not bar N
      itself. Confirmed against a real Profit Pro trade log: 22 of 24
      matched entries filled ~60-62s (one M1 bar) later than South Krenak did,
      at prices consistent with bar N+1's Open.

    Both are fixed by queuing every order type here instead of filling
    on the spot - see NTSLRuntime._process_pending_orders(), which runs
    at the START of every bar, before that bar's script body executes:
    Limit/Stop orders fill only if this bar's High/Low actually reaches
    their price; Market orders fill unconditionally, at this bar's Open
    (the first available price after the order became known)."""

    side: str  # "buy" or "sell"
    quantity: Decimal
    order_type: str  # "limit", "stop", or "market"
    limit_price: Optional[Decimal]
    stop_price: Optional[Decimal]


# ---------------------------------------------------------------------------
# Debugger hooks
# ---------------------------------------------------------------------------

@dataclass
class DebuggerHooks:
    """Optional hooks for debugging NTSL execution.

    Attributes:
        on_bar_start: Called before each bar's body executes.
        on_bar_end: Called after each bar's body executes.
        on_statement: Called before each statement executes.
        on_function_call: Called before each function call.
        on_order: Called when a trading order is placed.
    """

    on_bar_start: Optional[Callable[[int], None]] = None
    on_bar_end: Optional[Callable[[int], None]] = None
    on_statement: Optional[Callable[[StatementNode], None]] = None
    on_function_call: Optional[Callable[[FunctionCallExpression], None]] = None
    on_order: Optional[Callable[[str, Decimal], None]] = None


# ---------------------------------------------------------------------------
# Runtime environment
# ---------------------------------------------------------------------------

class RuntimeEnvironment:
    """Variable and scope environment for NTSL execution.

    Manages a stack of variable scopes, mirroring the symbol table
    structure from semantic analysis but with live values.

    Attributes:
        scopes: Stack of scope dicts (variable name -> value).
    """

    def __init__(self) -> None:
        """Initialize with a single global scope."""
        self.scopes: List[Dict[str, RuntimeValue]] = [{}]

    def push_scope(self) -> None:
        """Enter a new variable scope."""
        self.scopes.append({})

    def pop_scope(self) -> Dict[str, RuntimeValue]:
        """Exit the current scope, returning its variables."""
        return self.scopes.pop()

    def declare(self, name: str, value: RuntimeValue) -> None:
        """Declare a variable in the current scope.

        Args:
            name: Variable name.
            value: Initial value.
        """
        self.scopes[-1][name.lower()] = value

    def lookup(self, name: str) -> Optional[RuntimeValue]:
        """Look up a variable by name, searching from innermost scope outward.

        Args:
            name: Variable name (case-insensitive).

        Returns:
            The variable value if found, None otherwise.
        """
        lower = name.lower()
        for scope in reversed(self.scopes):
            if lower in scope:
                return scope[lower]
        return None

    def assign(self, name: str, value: RuntimeValue) -> bool:
        """Assign a value to an existing variable.

        Args:
            name: Variable name (case-insensitive).
            value: New value.

        Returns:
            True if variable was found and assigned, False otherwise.
        """
        lower = name.lower()
        for scope in reversed(self.scopes):
            if lower in scope:
                scope[lower] = value
                return True
        return False

    def get_current_scope(self) -> Dict[str, RuntimeValue]:
        """Get the current (innermost) scope."""
        return self.scopes[-1]


# ---------------------------------------------------------------------------
# Built-in function dispatcher
# ---------------------------------------------------------------------------

class BuiltinDispatcher:
    """Dispatcher for built-in NTSL functions.

    Routes function calls to their implementations.  Math functions
    are computed directly; indicator and trading functions delegate
    to the runtime or series engine.

    Attributes:
        runtime: Reference to the owning runtime (for series access).
    """

    def __init__(self, runtime: "NTSLRuntime") -> None:
        """Initialize the dispatcher.

        Args:
            runtime: The owning :class:`NTSLRuntime`.
        """
        self.runtime = runtime

    # Multi-timeframe series-reference functions (manual NTSL (Nelogica)
    # 15.7-15.53, 19.88): lowercase name -> (timeframe, OHLCV field) for
    # NTSLRuntime._tf_value(). One shared table instead of 21 near-
    # identical dispatcher branches.
    _TF_FUNCTIONS: Dict[str, tuple] = {
        "closed": ("day", "close"), "closew": ("week", "close"),
        "closem": ("month", "close"), "closey": ("year", "close"),
        "highd": ("day", "high"), "highw": ("week", "high"),
        "highm": ("month", "high"), "highy": ("year", "high"),
        "lowd": ("day", "low"), "loww": ("week", "low"),
        "lowm": ("month", "low"), "lowy": ("year", "low"),
        "opend": ("day", "open"), "openw": ("week", "open"),
        "openm": ("month", "open"), "openy": ("year", "open"),
        "opendaily": ("day", "open"),
        "volumed": ("day", "volume"), "volumew": ("week", "volume"),
        "volumem": ("month", "volume"), "volumey": ("year", "volume"),
    }

    def call(
        self,
        name: str,
        args: List[RuntimeValue],
    ) -> RuntimeValue:
        """Dispatch a built-in function call.

        Args:
            name: Function name (case-insensitive).
            args: List of evaluated argument values.

        Returns:
            The function result, or None for void functions.
        """
        lower = fold_builtin_name(name)

        # --- Math functions ---
        if lower == "abs":
            return abs(self._to_decimal(args[0]))
        if lower == "sqrt":
            # Sqrt de negativo devolve 0 em vez de estourar. O uso mais
            # comum de Sqrt em estrategia e o desvio-padrao pela forma
            # E[X²] - E[X]², que sofre cancelamento catastrofico quando
            # os dois termos sao grandes e quase iguais - no WIN, com
            # preco ~140.000, ambos ficam na casa de 2e10 e a diferenca
            # pode sair levemente negativa por erro de arredondamento
            # mesmo quando a variancia real e positiva. Decimal.sqrt()
            # levanta InvalidOperation nesse caso e derruba o backtest
            # inteiro (reproduzido: estrategia_H.ntsl, WIN 1min e 15min,
            # run abortada na primeira barra em que isso acontece).
            # O Profit Pro real nao mata a estrategia por causa disso,
            # entao propagar a excecao e divergencia do South Krenak, nao
            # fidelidade. Devolver 0 mantem a banda colada na media na
            # barra degenerada e a estrategia seguindo.
            valor = self._to_decimal(args[0])
            if valor < 0:
                self.runtime._warn_once(
                    "NTSL: Sqrt() recebeu um valor negativo e devolveu 0. "
                    "Quando isso vem de um desvio-padrao calculado como "
                    "Sqrt(Media(X*X) - Media(X)*Media(X)), a causa e perda "
                    "de precisao entre dois numeros grandes e quase iguais, "
                    "nao variancia realmente negativa - prefira StdDevs(Serie, "
                    "Periodo), que calcula pelos desvios e nao sofre disso."
                )
                return Decimal("0")
            return valor.sqrt()
        if lower == "square":
            val = self._to_decimal(args[0])
            return val * val
        if lower == "ceiling":
            val = self._to_decimal(args[0])
            return Decimal(int(val.to_integral_value(rounding="ROUND_CEILING")))
        if lower == "floor":
            val = self._to_decimal(args[0])
            return Decimal(int(val.to_integral_value(rounding="ROUND_FLOOR")))
        if lower == "round":
            val = self._to_decimal(args[0])
            return Decimal(int(val.to_integral_value()))
        if lower == "exp":
            import math
            return Decimal(str(math.exp(float(args[0]))))
        if lower == "log":
            import math
            return Decimal(str(math.log(float(args[0]))))
        if lower == "max":
            return max(self._to_decimal(args[0]), self._to_decimal(args[1]))
        if lower == "min":
            return min(self._to_decimal(args[0]), self._to_decimal(args[1]))
        if lower == "power":
            import math
            return Decimal(str(math.pow(float(args[0]), float(args[1]))))
        if lower == "sign":
            val = self._to_decimal(args[0])
            if val > 0:
                return Decimal("1")
            elif val < 0:
                return Decimal("-1")
            return Decimal("0")
        if lower == "neg":
            return -self._to_decimal(args[0])
        if lower == "sin":
            # Sin() - manual NTSL (Nelogica) 21.35: RADIANS (worked
            # example Sin(180)~=-0.80, matches math.sin(180) in radians).
            import math
            return Decimal(str(math.sin(float(args[0]))))
        if lower == "sine":
            # Sine() - manual NTSL (Nelogica) 21.36: DEGREES - a
            # genuinely DIFFERENT function from Sin(), not an alias
            # (bug found and fixed this round: it was aliased to Sin's
            # radians formula). No worked numeric example to cross-check
            # against, but the sibling Cosine()/Cotangent() functions
            # below both confirmed degrees via their own worked examples.
            import math
            return Decimal(str(math.sin(math.radians(float(args[0])))))
        if lower == "cos":
            # Cos() - manual NTSL (Nelogica) 21.5: RADIANS (worked
            # example Cos(180)~=-0.60, matches math.cos(180) in radians).
            import math
            return Decimal(str(math.cos(float(args[0]))))
        if lower == "cosine":
            # Cosine() - manual NTSL (Nelogica) 21.6: DEGREES (worked
            # example Cosine(45)~=0.71 only matches cos(45 DEGREES), not
            # cos(45 radians)~=0.53 - bug found and fixed this round: it
            # was aliased to Cos's radians formula).
            import math
            return Decimal(str(math.cos(math.radians(float(args[0])))))
        if lower == "tangent":
            # Tangent() - manual NTSL (Nelogica) 21.40: the manual's own
            # text doesn't state the unit and the worked example (45)
            # gives no numeric result to check against - inferred as
            # DEGREES by analogy with the sibling Cosine()/Cotangent()
            # (both confirmed degrees), NOT confirmed with a worked
            # example - documented assumption.
            import math
            return Decimal(str(math.tan(math.radians(float(args[0])))))
        if lower == "cotangent":
            # Cotangent() - manual NTSL (Nelogica) 21.7: DEGREES (worked
            # example Cotangent(30)~=1.73, matches 1/tan(30 degrees)).
            # Was previously entirely unimplemented (fell through to the
            # default-0 fallback).
            import math
            rad = math.radians(float(args[0]))
            tan_val = math.tan(rad)
            return Decimal(str(1 / tan_val)) if tan_val != 0 else Decimal("0")
        if lower == "arctangent":
            # Arctangent() - manual NTSL (Nelogica) 21.2: "retorna o
            # arcotangente (em graus)". Devolvia radianos, o que quebra o
            # codigo de Ehlers (Period = 360 / Arctangent(Im/Re)) e qualquer
            # combinacao com Sine()/Cosine(), que ja sao em graus.
            import math
            return Decimal(str(math.degrees(math.atan(float(args[0])))))
        if lower == "factorial":
            n = int(args[0])
            result = 1
            for i in range(2, n + 1):
                result *= i
            return Decimal(result)
        if lower == "mod":
            return Decimal(int(args[0]) % int(args[1]))
        if lower == "intportion":
            return Decimal(int(self._to_decimal(args[0])))
        if lower == "fracportion":
            val = self._to_decimal(args[0])
            return val - Decimal(int(val))

        # --- Pure math (round 13) ---
        if lower == "combination":
            import math
            n, k = int(args[0]), int(args[1])
            return Decimal(str(math.comb(n, k))) if 0 <= k <= n else Decimal("0")
        if lower == "permutation":
            import math
            n, k = int(args[0]), int(args[1])
            return Decimal(str(math.perm(n, k))) if 0 <= k <= n else Decimal("0")
        if lower == "gcd":
            import math
            return Decimal(str(math.gcd(int(self._to_decimal(args[0])), int(self._to_decimal(args[1])))))
        if lower == "expvalue":
            # ExpValue() - manual NTSL (Nelogica) 21.9: same worked
            # example as Exp() (ExpValue(2)=7.39=e^2) - alias.
            import math
            return Decimal(str(math.exp(float(args[0]))))
        if lower == "logn":
            # LogN(Base,Numero) - manual NTSL (Nelogica) 21.19: log of
            # Numero in base Base (worked example LogN(5,2)~=0.43 =
            # ln(2)/ln(5), confirmed log-base-5-of-2).
            import math
            base, num = float(args[0]), float(args[1])
            return Decimal(str(math.log(num) / math.log(base)))
        if lower == "powerf":
            return Decimal(str(float(args[0]) ** float(args[1])))
        if lower == "round2fraction":
            # Round2Fraction(Valor) - manual NTSL (Nelogica) 21.33:
            # rounds to the asset's own minimum price increment - no real
            # per-asset tick-size metadata available, defaults to 0.01
            # (matches the manual's own worked example exactly: Bovespa
            # stock, 31.626 -> 31.63), documented assumption for assets
            # with a different real tick size.
            val = self._to_decimal(args[0])
            return (val / Decimal("0.01")).quantize(Decimal("1")) * Decimal("0.01")
        if lower == "numunits":
            # NumUnits(Amnt,MinLot) - manual NTSL (Nelogica) 21.25: the
            # signature has no price parameter, but the worked example
            # only makes sense using the CURRENT bar's Close as the
            # implied price (15500/29.74=521 shares affordable, floored
            # to a multiple of MinLot=100 -> 500).
            amnt, min_lot = self._to_decimal(args[0]), int(args[1])
            price = self.runtime._current_close
            if price == 0 or min_lot <= 0:
                return Decimal("0")
            affordable = int(amnt / price)
            return Decimal(str((affordable // min_lot) * min_lot))
        if lower == "pos":
            # Pos() - manual NTSL (Nelogica) 21.28: absolute value
            # (same formula as Abs(), a genuinely separate function name).
            return abs(self._to_decimal(args[0]))
        if lower == "random":
            import random as _random
            limit = int(args[0])
            return Decimal(str(_random.randint(0, limit))) if limit >= 0 else Decimal("0")
        if lower in ("extremepriceratio", "extremepricevalue"):
            # ExtremePriceRatio(Length,UseLog) - manual NTSL (Nelogica)
            # 21.10 (the manual's own syntax line has a copy-paste typo
            # naming it "ExtremePriceValue", same pattern already seen
            # for ChaikinMoneyFlow/CCI - both names routed here).
            length = int(args[0])
            use_log = self._to_bool(args[1]) if len(args) > 1 else False
            high = self.runtime._get_series("high")
            low = self.runtime._get_series("low")
            highest = self._highest(high, length)
            lowest = self._lowest(low, length)
            if lowest == 0:
                return Decimal("0")
            ratio = highest / lowest
            if use_log:
                import math
                return Decimal(str(math.log10(float(ratio)))) if ratio > 0 else Decimal("0")
            return ratio

        # --- Simple Moving Average (Media) ---
        if lower == "media":
            period = int(args[0])
            price_series = self.runtime._get_price_series(args[1])
            return self._sma(price_series, period)
        if lower == "mediaexp" or lower == "xaverage":
            period = int(args[0])
            price_series = self.runtime._get_price_series(args[1])
            return self._ema(price_series, period)

        # --- Highest / Lowest ---
        if lower == "highest":
            period = int(args[1])
            price_series = self.runtime._get_price_series(args[0])
            return self._highest(price_series, period)
        if lower == "lowest":
            period = int(args[1])
            price_series = self.runtime._get_price_series(args[0])
            return self._lowest(price_series, period)
        if lower == "topbottomdetector":
            return self._top_bottom_detector(int(args[0]))

        # --- RSI ---
        if lower == "rsi":
            # RSI(Periodo, Tipo) - Tipo: 0=Classico (Wilder), 1=Simples.
            # Tipo is a calculation-method selector, not a price series -
            # RSI always operates on Close (manual NTSL (Nelogica) 19.103).
            period = int(args[0])
            rsi_type = int(args[1]) if len(args) > 1 else 0
            price_series = self.runtime._get_series("close")
            return self._rsi(price_series, period, rsi_type)

        # --- MACD (default/bare call = Linha, line 0; see call_line for
        # the |Linha| selector giving access to the Histograma, line 1) ---
        if lower == "macd":
            return self.call_line(name, args, 0)

        # --- Bollinger Bands (default/bare call = Superior, line 0) ---
        if lower == "bollingerbands":
            return self.call_line(name, args, 0)
        if lower == "bollingerbperc":
            desvio = self._to_decimal(args[0])
            periodo_media = int(args[1])
            tipo = int(args[2]) if len(args) > 2 else 0
            return self._bollinger_bperc(desvio, periodo_media, tipo)
        if lower == "bollingerbandw":
            desvio = self._to_decimal(args[0])
            periodo_media = int(args[1])
            tipo = int(args[2]) if len(args) > 2 else 0
            return self._bollinger_bandw(desvio, periodo_media, tipo)

        # --- ATR ---
        if lower == "atr":
            period = int(args[0])
            return self._atr(period)

        # --- ADX ---
        if lower == "adx":
            period = int(args[0])
            media = int(args[1]) if len(args) > 1 else period
            return self._adx(period, media)

        # --- DiPDiM (default/bare call = DI+, line 0) ---
        if lower == "dipdim":
            return self.call_line(name, args, 0)

        # --- VWAP ---
        if lower == "vwap":
            periodo = int(args[0]) if args else 0
            return self.runtime._vwap_value(periodo)

        # --- CloseD/W/M/Y, HighD/W/M/Y, LowD/W/M/Y, OpenD/W/M/Y,
        # VolumeD/W/M/Y, OpenDaily (manual NTSL (Nelogica) 15.7-15.53,
        # 19.88) - one shared table over NTSLRuntime._tf_value(), see
        # _update_timeframe_bars() for how the bar history is built. ---
        tf_field = self._TF_FUNCTIONS.get(lower)
        if tf_field is not None:
            tf, field = tf_field
            return self.runtime._tf_value(tf, field, int(args[0]))

        # --- OBV / OBVAvg ---
        if lower == "obv":
            return self.runtime._obv_value
        if lower == "obvavg":
            period = int(args[0])
            tipo = int(args[1]) if len(args) > 1 else 0
            obv_series = self.runtime._get_series("__obv__")
            return self._ma_by_type(obv_series, period, tipo)

        # --- RsiStochastic / MomentumStochastic ---
        if lower == "rsistochastic":
            return self._rsi_stochastic(int(args[0]))
        if lower == "momentumstochastic":
            return self._momentum_stochastic(int(args[0]))

        # --- Channel indicators (default/bare call = line 0; see
        # call_line for the |Linha| selector) ---
        if lower == "donchianch":
            return self.call_line(name, args, 0)
        if lower == "envelope":
            return self.call_line(name, args, 0)
        if lower == "keltnerch":
            return self.call_line(name, args, 0)
        if lower == "ichimokucloud":
            return self.call_line(name, args, 0)
        if lower == "dtoscillator":
            return self.call_line(name, args, 0)

        # --- Calendar functions ---
        if lower == "date":
            return self._date()
        if lower == "time":
            return self._time()
        if lower == "currentdate":
            return self._current_date()
        if lower == "currenttime":
            return self._current_time()
        if lower == "dayofmonth":
            return self._day_of_month(int(args[0]) if args else 0)
        if lower == "dayofweek":
            return self._day_of_week(int(args[0]) if args else 0)
        if lower == "currentbar":
            return Decimal(str(self.runtime.bar_index))
        if lower == "barcount":
            return Decimal(str(self.runtime.bar_count))
        if lower == "lastbaronchart":
            total_bars = self.runtime.config.total_bars
            if total_bars is None:
                # Not wired up by the caller (e.g. bare NTSLRuntime in a
                # unit test, no adapter) - comparing bar_index against
                # bar_count here would always be True (bar_count already
                # counts the bar currently being processed), a tautology
                # that isn't the real answer. Documented best-effort:
                # False (never claim to be the last bar) rather than a
                # guaranteed-wrong "always true".
                return False
            return self.runtime.bar_index == (total_bars - 1)

        # --- Bar info / extra calendar functions (round 12) ---
        if lower == "barannualization":
            return self._bar_annualization()
        if lower in ("barduration", "bardurationf"):
            return self._bar_duration_minutes()
        if lower == "bartype":
            return self._bartype()
        if lower == "rs_barsperday":
            return self._rs_bars_per_day()
        if lower == "calcdate":
            return self._calc_date(int(args[0]), int(args[1]))
        if lower == "calctime":
            return self._calc_time(int(args[0]), int(args[1]))
        if lower == "currentassetdate":
            return self._date()
        if lower == "eldate":
            return self._eldate(int(args[0]), int(args[1]), int(args[2]))
        if lower == "eldate_consol":
            return self._eldate_consol(int(args[0]))
        if lower == "findbar":
            return self._find_bar(int(args[0]), int(args[1]))
        if lower == "lastdayofmonth":
            return self._last_day_of_month(int(args[0]))
        if lower == "minutesintoweek":
            return self._minutes_into_week(int(args[0]), int(args[1]))
        if lower == "minutestotime":
            return self._minutes_to_time(int(args[0]))
        if lower == "timetominutes":
            return self._time_to_minutes(int(args[0]))
        if lower == "month":
            return Decimal(str(self._decode_date(int(args[0]))[1]))
        if lower == "year":
            return Decimal(str(self._decode_date(int(args[0]))[0]))
        if lower == "next3rdfriday":
            return self._next_3rd_friday(int(args[0]))
        if lower == "timeexchange":
            # No real exchange-timezone data available - falls back to
            # Time() (candle's own timestamp), documented limitation.
            return self._time()

        # --- Series functions ---
        if lower == "summation":
            period = int(args[1])
            price_series = self.runtime._get_price_series(args[0])
            return self._summation(price_series, period)
        if lower == "stddevs":
            period = int(args[1])
            price_series = self.runtime._get_price_series(args[0])
            return self._stddev(price_series, period)
        if lower == "stddevconstperiod":
            # Same signature/semantics as StdDevs - manual NTSL (Nelogica)
            # 19.120 vs 24.15.
            period = int(args[1])
            price_series = self.runtime._get_price_series(args[0])
            return self._stddev(price_series, period)
        if lower == "harmonicmean":
            period = int(args[1])
            return self._harmonic_mean(self.runtime._get_price_series(args[0]), period)
        if lower == "midpoint":
            period = int(args[1])
            return self._midpoint(self.runtime._get_price_series(args[0]), period)
        if lower == "percentchange":
            period = int(args[1])
            return self._percent_change(self.runtime._get_price_series(args[0]), period)
        if lower == "triaverage":
            period = int(args[1])
            return self._tri_average(self.runtime._get_price_series(args[0]), period)
        if lower == "ulcerindex":
            period = int(args[1])
            return self._ulcer_index(self.runtime._get_price_series(args[0]), period)
        if lower == "waverage":
            period = int(args[1])
            return self._weighted_ma(self.runtime._get_price_series(args[0]), period)
        if lower == "wellessum":
            period = int(args[0])
            offset = int(args[2]) if len(args) > 2 else 0
            return self._welles_sum(period, self.runtime._get_price_series(args[1]), offset)
        if lower == "fastkcustom":
            period = int(args[3])
            high_series = self.runtime._get_price_series(args[0])
            low_series = self.runtime._get_price_series(args[1])
            close_series = self.runtime._get_price_series(args[2])
            return self._fast_k_custom(high_series, low_series, close_series, period)

        # --- Round 15: MA family extra, Pivot, VWAP extra, asset metadata ---
        if lower == "adaptivemovingaverage":
            period = int(args[0])
            fast_sc = int(args[1])
            slow_sc = int(args[2])
            return self._adaptive_moving_average(period, fast_sc, slow_sc)
        if lower == "fastwma":
            period = int(args[0])
            return self._weighted_ma(self.runtime._get_series("close"), period)
        if lower == "tilson":
            fator = self._to_decimal(args[0])
            media = int(args[1])
            return self._tilson(fator, media)
        if lower == "kvo":
            return self.call_line(name, args, 0)
        if lower == "pivot":
            return self.call_line(name, args, 0)
        if lower == "vwapdate":
            data = int(args[0])
            time_val = int(args[1])
            return self.runtime._vwap_date_value(data, time_val)
        if lower == "vwapweekly":
            return self.runtime._vwap_value(2)
        if lower == "vwapmonthly":
            return self.runtime._vwap_value(3)
        if lower == "isbmf":
            return self.runtime._is_bmf()
        if lower == "lote":
            return self.runtime._asset_lote()
        if lower == "minpriceincrement":
            return self.runtime._asset_min_price_increment()
        if lower == "minorderincrement":
            return self.runtime._asset_min_order_increment()
        if lower == "minorderqty":
            return self.runtime._asset_min_order_qty()
        if lower == "autofibonacci":
            return self.call_line(name, args, 0)
        if lower == "autofibonaccicustom":
            periodo = int(args[0])
            valor_nivel = self._to_decimal(args[1])
            return self._auto_fibonacci_custom(periodo, valor_nivel)
        if lower == "darvasbox":
            return self.call_line(name, args, 0)
        if lower == "linearregressionchannel":
            return self.call_line(name, args, 0)

        # --- Cum ---
        if lower == "cum":
            self.runtime._cumulative += self._to_decimal(args[0])
            return self.runtime._cumulative

        # --- BoolToString ---
        if lower == "booltostring":
            return "true" if args[0] else "false"

        # --- CompareFloat ---
        if lower == "comparefloat":
            a, b = self._to_decimal(args[0]), self._to_decimal(args[1])
            if a > b:
                return 1
            elif a < b:
                return -1
            return 0

        # --- Multi-asset resource (manual NTSL (Nelogica) 4.4) ---
        if lower == "asset":
            # Asset(Name,Feed) was previously returning bar_index (a stale
            # placeholder unrelated to the real "Correlacao de multiplos
            # ativos" resource) - fixed to build a real AssetRef, the
            # value a `const WDO = Asset("WDOFUT", feedBMF);` declaration
            # is meant to hold (see AssetRef, GetAsset/GetFeed below, and
            # NTSLRuntime._eval_member_access for WDO.close/WDO.GetAsset).
            ticker = str(args[0]) if args else ""
            feed_code = int(args[1]) if len(args) > 1 else -1
            feed_name = self.runtime._FEED_NAMES.get(feed_code, "")
            return AssetRef(ticker, feed_name)
        if lower == "getasset":
            if args and isinstance(args[0], AssetRef):
                return args[0].ticker
            return self.runtime._current_symbol()
        if lower == "getfeed":
            if args and isinstance(args[0], AssetRef):
                return args[0].feed
            # No real feed/exchange metadata is available for the
            # currently-loaded symbol itself (South Krenak only has its OHLCV,
            # not its exchange classification) - honest empty default
            # rather than a guessed feed name.
            return ""
        if lower == "assethasvalue":
            # AssetHasValue(Asset) - manual NTSL (Nelogica) 25.1. South Krenak
            # loads exactly one symbol's market data per backtest, so this
            # can only honestly be True for that same symbol - any other
            # declared Asset genuinely has no data here, not a fabricated
            # answer either way.
            if not args or not isinstance(args[0], AssetRef):
                return False
            current = self.runtime._current_symbol()
            return bool(current) and args[0].ticker.lower() == current.lower()

        # --- Plotting (no-op in backtest, recorded for trace) ---
        # Plot()/Plot2()..Plot99() are a full numbered family per
        # manual NTSL (Nelogica) 18.19 ("up to 99 lines"), not just
        # the 3 numbers that happened to be hardcoded before (Rodada
        # 38 - matches the stdlib.py registry fix for the same gap).
        is_numbered_plot = lower == "plot" or (
            lower.startswith("plot") and lower[4:].isdigit()
            and 1 <= int(lower[4:]) <= 99
        )
        if is_numbered_plot or lower in ("paintbar",
                       "noplot", "alert", "consolelog", "horizontalline",
                       "verticalline", "setplotstyle",
                       "setplottype", "horizontallinecustom",
                       "verticallinecustom", "linesegment", "plotn",
                       "plottext", "xray", "select"):
            if self.runtime.config.enable_tracing:
                self.runtime.trace.append(TraceEntry(
                    bar_index=self.runtime.bar_index,
                    node_type="BuiltinCall",
                    details=f"{lower}({args})",
                ))
            return None
        if lower == "setplotcolor":
            self.runtime._plot_colors[int(args[0])] = self._to_decimal(args[1])
            return None
        if lower == "setplotwidth":
            self.runtime._plot_widths[int(args[0])] = self._to_decimal(args[1])
            return None
        if lower == "getplotcolor":
            return self.runtime._plot_colors.get(int(args[0]), Decimal("0"))
        if lower == "getplotwidth":
            return self.runtime._plot_widths.get(int(args[0]), Decimal("0"))

        # --- Bar-derived price/range indicators (round 12) ---
        if lower == "avgprice":
            o, h, l, c = self.runtime._current_open, self.runtime._current_high, self.runtime._current_low, self.runtime._current_close
            return (o + h + l + c) / Decimal("4")
        if lower == "range":
            return self.runtime._current_high - self.runtime._current_low
        if lower == "paintvar":
            # PaintVar() - manual NTSL (Nelogica) 17.3: "apenas retorna
            # o ultimo preco do ativo" (the coloring rule itself is
            # visual, no-op in a headless backtest).
            return self.runtime._current_close
        if lower == "rgb":
            # Standard 0xBBGGRR-style packed color (Red + Green*256 +
            # Blue*65536), the conventional Pascal/Delphi TColor encoding
            # this Pascal-family language's clRed/clBlue etc. already
            # follow.
            r, g, b = int(args[0]), int(args[1]), int(args[2])
            return Decimal(str(r + g * 256 + b * 65536))
        if lower == "graphicinterval":
            # No real "chart interval" concept in a headless backtest -
            # same value as BarDuration (the interval IS the bar size).
            return self._bar_duration_minutes()
        if lower == "graphicoffset":
            # No chart panning/offset concept in a headless backtest.
            return Decimal("0")
        if lower == "leader":
            # Leader() - manual NTSL (Nelogica) 18.12: 0 if the current
            # bar's midpoint < previous Low, 1 if > previous High. The
            # manual doesn't say what happens otherwise - defaults to 0
            # (documented assumption, no worked example for that case).
            high, low = self.runtime._get_series("high"), self.runtime._get_series("low")
            if high.bar_count < 2:
                return Decimal("0")
            midpoint = (high.get(0) + low.get(0)) / Decimal("2")
            if midpoint > high.get(1):
                return Decimal("1")
            return Decimal("0")
        if lower == "rangeleader":
            # RangeLeader() - manual NTSL (Nelogica) 18.23: 1 if BOTH
            # (midpoint outside the previous bar's High/Low) AND (this
            # bar's range > previous bar's range), else 0.
            high, low = self.runtime._get_series("high"), self.runtime._get_series("low")
            if high.bar_count < 2:
                return Decimal("0")
            midpoint = (high.get(0) + low.get(0)) / Decimal("2")
            outside = midpoint > high.get(1) or midpoint < low.get(1)
            wider = (high.get(0) - low.get(0)) > (high.get(1) - low.get(1))
            return Decimal("1") if (outside and wider) else Decimal("0")

        # --- Trading functions ---
        if lower in ("buyatmarket", "buyatmarket_q"):
            qty = self._to_decimal(args[0]) if args else self.runtime.config.default_quantity
            self.runtime._place_order("buy", qty, self.runtime._current_close, order_type="market")
            return None
        if lower in ("sellatmarket", "sellatmarket_q"):
            qty = self._to_decimal(args[0]) if args else self.runtime.config.default_quantity
            self.runtime._place_order("sell", qty, self.runtime._current_close, order_type="market")
            return None
        if lower in ("buylimit",):
            limit_price = self._to_decimal(args[0])
            qty = self._to_decimal(args[1]) if len(args) > 1 else self.runtime.config.default_quantity
            self.runtime._place_order("buy", qty, limit_price, order_type="limit", limit_price=limit_price)
            return None
        if lower in ("selllimit",):
            limit_price = self._to_decimal(args[0])
            qty = self._to_decimal(args[1]) if len(args) > 1 else self.runtime.config.default_quantity
            self.runtime._place_order("sell", qty, limit_price, order_type="limit", limit_price=limit_price)
            return None
        if lower in ("buystop",):
            stop_price = self._to_decimal(args[0])
            limit_price = self._to_decimal(args[1]) if len(args) > 1 else None
            qty = self._to_decimal(args[2]) if len(args) > 2 else self.runtime.config.default_quantity
            self.runtime._place_order("buy", qty, limit_price if limit_price is not None else stop_price,
                                      order_type="stop", stop_price=stop_price, limit_price=limit_price)
            return None
        if lower in ("sellstop",):
            stop_price = self._to_decimal(args[0])
            limit_price = self._to_decimal(args[1]) if len(args) > 1 else None
            qty = self._to_decimal(args[2]) if len(args) > 2 else self.runtime.config.default_quantity
            self.runtime._place_order("sell", qty, limit_price if limit_price is not None else stop_price,
                                      order_type="stop", stop_price=stop_price, limit_price=limit_price)
            return None
        if lower in ("sellshortatmarket", "sellshortatmarket_q"):
            qty = self._to_decimal(args[0]) if args else self.runtime.config.default_quantity
            self.runtime._place_order("sell", qty, self.runtime._current_close, order_type="market")
            return None
        if lower in ("sellshortlimit",):
            limit_price = self._to_decimal(args[0])
            qty = self._to_decimal(args[1]) if len(args) > 1 else self.runtime.config.default_quantity
            self.runtime._place_order("sell", qty, limit_price, order_type="limit", limit_price=limit_price)
            return None
        if lower in ("sellshortstop",):
            stop_price = self._to_decimal(args[0])
            limit_price = self._to_decimal(args[1]) if len(args) > 1 else None
            qty = self._to_decimal(args[2]) if len(args) > 2 else self.runtime.config.default_quantity
            self.runtime._place_order("sell", qty, limit_price if limit_price is not None else stop_price,
                                      order_type="stop", stop_price=stop_price, limit_price=limit_price)
            return None
        if lower in ("buytocoveratmarket", "buytocoveratmarket_q"):
            qty = self._to_decimal(args[0]) if args else self.runtime.config.default_quantity
            self.runtime._cover_position("buy", qty, self.runtime._current_close, order_type="market")
            return None
        if lower in ("buytocoverlimit",):
            limit_price = self._to_decimal(args[0])
            qty = self._to_decimal(args[1]) if len(args) > 1 else self.runtime.config.default_quantity
            self.runtime._cover_position("buy", qty, limit_price, order_type="limit", limit_price=limit_price)
            return None
        if lower in ("buytocoverstop",):
            stop_price = self._to_decimal(args[0])
            limit_price = self._to_decimal(args[1]) if len(args) > 1 else None
            qty = self._to_decimal(args[2]) if len(args) > 2 else self.runtime.config.default_quantity
            self.runtime._cover_position("buy", qty, limit_price if limit_price is not None else stop_price,
                                        order_type="stop", stop_price=stop_price, limit_price=limit_price)
            return None
        if lower in ("selltocoveratmarket",):
            qty = self._to_decimal(args[0]) if args else self.runtime.config.default_quantity
            self.runtime._cover_position("sell", qty, self.runtime._current_close, order_type="market")
            return None
        if lower in ("selltocoverlimit", "selltocoveratlimit"):
            limit_price = self._to_decimal(args[0])
            qty = self._to_decimal(args[1]) if len(args) > 1 else self.runtime.config.default_quantity
            self.runtime._cover_position("sell", qty, limit_price, order_type="limit", limit_price=limit_price)
            return None
        if lower in ("selltocoverstop",):
            stop_price = self._to_decimal(args[0])
            limit_price = self._to_decimal(args[1]) if len(args) > 1 else None
            qty = self._to_decimal(args[2]) if len(args) > 2 else self.runtime.config.default_quantity
            self.runtime._cover_position("sell", qty, limit_price if limit_price is not None else stop_price,
                                         order_type="stop", stop_price=stop_price, limit_price=limit_price)
            return None
        if lower == "sendorder":
            # SendOrder(Side,Type,Quantity,Limit,Stop) - 
            # manual NTSL (Nelogica) 14.31. Side/Type come in as the numeric
            # value of osCompra/osVenda / otMarket/otLimit/otStopLimit
            # (see NTSLRuntime._ORDER_SIDE_VALUES/_ORDER_TYPE_VALUES) -
            # routes to the same _place_order used by every other order
            # function rather than a separate code path.
            side_val = int(self._to_decimal(args[0]))
            type_val = int(self._to_decimal(args[1])) if len(args) > 1 else 0
            qty = self._to_decimal(args[2]) if len(args) > 2 else self.runtime.config.default_quantity
            limit_price = self._to_decimal(args[3]) if len(args) > 3 else None
            stop_price = self._to_decimal(args[4]) if len(args) > 4 else None
            side = "sell" if side_val == 1 else "buy"
            if type_val == 1:  # otLimit
                price = limit_price if limit_price is not None else self.runtime._current_close
                self.runtime._place_order(side, qty, price, order_type="limit", limit_price=price)
            elif type_val == 2:  # otStopLimit
                price = limit_price if limit_price is not None else (stop_price or self.runtime._current_close)
                self.runtime._place_order(side, qty, price, order_type="stop", stop_price=stop_price or price, limit_price=price)
            else:  # otMarket
                self.runtime._place_order(side, qty, self.runtime._current_close, order_type="market")
            return None
        if lower == "closeposition":
            self.runtime._close_position()
            return None
        if lower == "cancelpendingorders":
            self.runtime._cancel_pending_orders()
            return None
        if lower == "reverseposition":
            # Capture side/quantity from the real position BEFORE closing -
            # _close_position() clears it, so reading it afterward always
            # reversed to "buy" regardless of the original side.
            pos = self.runtime._get_position()
            if pos.is_flat:
                return None
            qty = pos.quantity
            reverse_side = "sell" if pos.is_long else "buy"
            self.runtime._close_position()
            self.runtime._place_order(reverse_side, qty, self.runtime._current_close, order_type="market")
            return None
        # --- Position queries (read the real position - see _get_position) ---
        if lower == "buyposition":
            pos = self.runtime._get_position()
            return int(pos.quantity) if pos.is_long else 0
        if lower == "buypositionqty":
            pos = self.runtime._get_position()
            return pos.quantity if pos.is_long else Decimal("0")
        if lower == "buyprice":
            pos = self.runtime._get_position()
            return pos.avg_entry_price if pos.is_long else Decimal("0")
        if lower == "sellposition":
            pos = self.runtime._get_position()
            return int(pos.quantity) if pos.is_short else 0
        if lower == "sellpositionqty":
            pos = self.runtime._get_position()
            return pos.quantity if pos.is_short else Decimal("0")
        if lower == "sellprice":
            pos = self.runtime._get_position()
            return pos.avg_entry_price if pos.is_short else Decimal("0")
        if lower == "position":
            # Manual 14.18: "positivo para compra e negativo para venda".
            # pos.quantity is unsigned, so a short used to read as a long.
            pos = self.runtime._get_position()
            return -pos.quantity if pos.is_short else pos.quantity
        if lower == "positionqty":
            return self.runtime._get_position().quantity
        if lower == "price":
            return self.runtime._current_close
        if lower == "myprice":
            pos = self.runtime._get_position()
            return pos.avg_entry_price if not pos.is_flat else Decimal("0")
        if lower == "dailyresult":
            # POINTS, unconditionally - see the note on "openresult"
            # immediately below, which applies here too.
            # Manual 14.12: DailyResult(True) = fechado + aberto,
            # DailyResult(False) = so o fechado. Sem argumento continua
            # so o fechado, como sempre foi aqui (no manual o padrao e
            # True; mudar o padrao mudaria runs antigas).
            if args and self._to_bool(args[0]):
                return self.runtime._daily_pnl + self.call("openresult", [])
            return self.runtime._daily_pnl
        if lower == "openresult":
            # Unrealized P&L of the currently open position, mark-to-
            # market vs the current close. Derived on demand from
            # _get_position() (same formula as
            # Position._calculate_unrealized_pnl) rather than a stored
            # _open_pnl field, which nothing ever updates.
            #
            # Deliberately returns POINTS, unconditionally - even when
            # self.runtime.pnl_calculator is set (engine/instruments/).
            # This is read by the STRATEGY SCRIPT itself and can drive
            # trading decisions (e.g. "if OpenResult() < -1000 then
            # ClosePosition"), so its value must never silently change
            # based on whether an InstrumentSpec happens to be attached
            # - that would make execution behavior depend on instrument
            # metadata, which is exactly the class of hard-to-reproduce
            # bug this architecture exists to rule out (see
            # the development history's Rodada 22).
            #
            # This is a compatibility BOUNDARY, not a placeholder
            # awaiting a "real" currency-denominated version: the
            # runtime's internal APIs work in points, full stop -
            # currency conversion belongs exclusively to the
            # presentation/reporting layer (self.runtime.pnl_calculator,
            # called externally on already-computed points figures
            # after a run completes). Do not make this conditional on
            # instrument_spec being set.
            pos = self.runtime._get_position()
            if pos.is_flat:
                return Decimal("0")
            if pos.is_long:
                return (self.runtime._current_close - pos.avg_entry_price) * pos.quantity
            return (pos.avg_entry_price - self.runtime._current_close) * pos.quantity
        if lower == "isbought":
            return self.runtime._get_position().is_long
        if lower == "issold":
            return self.runtime._get_position().is_short
        if lower == "hasposition":
            return not self.runtime._get_position().is_flat
        if lower == "haspendingorders":
            return len(self.runtime._get_pending_orders()) > 0
        if lower == "setstoploss":
            self.runtime._set_stop_loss(self._to_decimal(args[0]))
            return None
        if lower == "setprofittarget":
            self.runtime._set_profit_target(self._to_decimal(args[0]))
            return None
        if lower == "trailingstop":
            self.runtime._trailing_stop(self._to_decimal(args[0]), self._to_decimal(args[1]))
            return None

        # --- True Range family (reuses _true_range) ---
        if lower == "truerange":
            return self.runtime._true_range(0)
        if lower == "truehigh":
            prev_close = self.runtime._get_series("close").get(1)
            return max(self.runtime._current_high, prev_close)
        if lower == "truelow":
            prev_close = self.runtime._get_series("close").get(1)
            return min(self.runtime._current_low, prev_close)
        if lower == "truerangecustom":
            maxima, minima, fechamento = (self._to_decimal(a) for a in args[:3])
            return max(maxima - minima, abs(maxima - fechamento), abs(minima - fechamento))

        # --- IFR (1-arg alias for RSI Classico) ---
        if lower == "ifr":
            period = int(args[0])
            return self._rsi(self.runtime._get_series("close"), period, 0)

        # --- AvgTrueRange (Periodo, Tipo) ---
        if lower == "avgtruerange":
            period = int(args[0])
            tipo = int(args[1]) if len(args) > 1 else 0
            return self._avg_true_range(period, tipo)

        # --- Momentum / ROC / RateOfChange ---
        if lower == "momentum":
            return self._momentum(int(args[0]), int(args[1]), int(args[2]))
        if lower == "roc":
            return self._roc_indicator(int(args[0]), int(args[1]), int(args[2]))
        if lower == "rateofchange":
            price_series = self.runtime._get_price_series(args[0])
            period = int(args[1])
            base = price_series.get(period)
            if base == 0:
                return Decimal("0")
            return (price_series.get(0) - base) / base * Decimal("100")

        # --- Stochastic family ---
        if lower == "fastk":
            return self._fast_k(int(args[0]))
        if lower == "fastd":
            return self._fast_d(int(args[0]))
        if lower == "slowk":
            return self._slow_k(int(args[0]))
        if lower == "slowd":
            return self._slow_d(int(args[0]))
        if lower == "fullstochastic":
            # FullStochastic(Periodo) - manual NTSL (Nelogica) 19.55: genuinely a
            # single-parameter function (no PeriodoMedia/TipoMedia at
            # all), unlike its Fast/Slow siblings just below.
            return self._slow_d(int(args[0]))
        if lower == "slowstochastic":
            # SlowStochastic(Periodo, PeriodoMedia, TipoMedia) -
            # manual NTSL (Nelogica) 19.118: a DIFFERENT, 3-parameter function
            # from SlowK (21.37, single Periodo, its own separate manual
            # chapter) - "PeriodoMedia e TipoMedia sao opcionais, caso
            # nao sejam determinados, serao utilizados os valores 14 e 1
            # respectivamente" (14-bar EXPONENTIAL smoothing of raw %K
            # by default). This used to alias straight to SlowK's own
            # _slow_k() (== a 3-bar SIMPLE average of raw %K) - a much
            # more reactive/twitchy signal that crosses extreme
            # thresholds (e.g. an entry gate's "< 30" / "> 70") far more
            # often than the documented 14-bar EMA smoothing does.
            # Reproduced for real (estrategia_B.ntsl, WIN, the
            # exact same 4-month period): the script gates every entry
            # on SlowStochastic(14) crossing 30/70 - with the SlowK
            # substitution South Krenak traded 129-184 times; the user's real
            # Profit Pro automated backtest over the identical period
            # traded zero times.
            periodo = int(args[0])
            periodo_media = int(args[1]) if len(args) > 1 else 14
            tipo_media = int(args[2]) if len(args) > 2 else 1
            return self._slow_stochastic(periodo, periodo_media, tipo_media)
        if lower == "faststochastic":
            # FastStochastic(Periodo, PeriodoMedia, TipoMedia) -
            # manual NTSL (Nelogica) 19.48: same 3-parameter shape and same
            # documented 14/1 defaults as SlowStochastic just above (no
            # manual text disambiguates a different formula between the
            # two) - reuses the identical calculation until a concrete
            # divergence against real Profit Pro data says otherwise.
            periodo = int(args[0])
            periodo_media = int(args[1]) if len(args) > 1 else 14
            tipo_media = int(args[2]) if len(args) > 2 else 1
            return self._slow_stochastic(periodo, periodo_media, tipo_media)

        # --- CCI / Williams %R / Money Flow ---
        if lower == "cci":
            return self._cci(int(args[0]))
        if lower == "williams":
            return self._williams_r(int(args[0]))
        if lower == "percentr":
            # PercentR() - manual NTSL (Nelogica) 21.26: "porcentagem
            # indicando onde o preco atual esta em relacao a faixa" - same
            # description as Williams %R, reused directly.
            return self._williams_r(int(args[0]))
        if lower == "moneyflowindex":
            return self._money_flow_index(int(args[0]))
        if lower == "mfi":
            # Market Facilitation Index (19.71) - NOT MoneyFlowIndex (19.80).
            vol = self.runtime._current_volume
            if vol == 0:
                return Decimal("0")
            return (self.runtime._current_high - self.runtime._current_low) / vol

        # --- Volume/price indicators (AccuDistr family) ---
        if lower == "accudistr":
            return self.runtime._accudistr_value
        if lower == "accudistrw":
            return self.runtime._accudistrw_value
        if lower == "onbalancetr":
            return self.runtime._onbalancetr_value
        if lower == "pricevolumetrend":
            return self.runtime._pricevolumetrend_value
        if lower == "chaikinmoneyflow":
            return self._chaikin_money_flow(int(args[0]))
        if lower == "chaikinosc":
            return self._chaikin_osc(int(args[0]), int(args[1]))
        if lower == "armseaseofmov":
            return self._arms_ease_of_mov(int(args[0]), int(args[1]))
        if lower == "balanceofpower":
            return self._balance_of_power(int(args[0]), int(args[1]))
        if lower == "forceindex":
            return self._force_index(int(args[0]), int(args[1]))
        if lower == "bearpower":
            periodo_media = int(args[2]) if len(args) > 2 else 0
            return self._elder_power(int(args[0]), int(args[1]), periodo_media, use_high=False)
        if lower == "bullpower":
            periodo_media = int(args[2]) if len(args) > 2 else 0
            return self._elder_power(int(args[0]), int(args[1]), periodo_media, use_high=True)

        # --- Derived price series ---
        if lower == "typicalprice":
            return self._typical_price_at(0)
        if lower == "medianprice":
            return self._median_price_at(0)
        if lower == "weightedclose":
            return self._weighted_close_at(0)

        # --- Extra calendar functions ---
        if lower == "today":
            return self._today()
        if lower == "yesterday":
            return self._yesterday()
        if lower == "lastcalcdate":
            return self._last_calc_date()
        if lower == "lastcalctime":
            return self._last_calc_time()
        if lower in ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"):
            day_map = {"monday": 1, "tuesday": 2, "wednesday": 3, "thursday": 4,
                       "friday": 5, "saturday": 6, "sunday": 7}
            return Decimal(str(day_map[lower]))

        # --- HighestBar / LowestBar / AllTimeHigh / AllTimeLow / Aroon ---
        if lower == "highestbar":
            period = int(args[1])
            price_series = self.runtime._get_price_series(args[0])
            return self._highest_bar(price_series, period)
        if lower == "lowestbar":
            period = int(args[1])
            price_series = self.runtime._get_price_series(args[0])
            return self._lowest_bar(price_series, period)
        if lower == "alltimehigh":
            return self._all_time_high()
        if lower == "alltimelow":
            return self._all_time_low()
        if lower == "aroonlin":
            return self._aroon_up(int(args[0]))
        if lower == "aroonosc":
            return self._aroon_up(int(args[0])) - self._aroon_down(int(args[0]))

        # --- TRIX / VWMA / HullMovingAverage ---
        if lower == "trix":
            return self._trix(int(args[0]), int(args[1]))
        if lower == "trixm":
            return self._trixm(int(args[0]), int(args[1]))
        if lower == "vwma":
            return self._vwma(int(args[0]))
        if lower == "hullmovingaverage":
            return self._hull_ma(int(args[0]))
        if lower == "ravi":
            return self._ravi(int(args[0]), int(args[1]))
        if lower == "hiloactivator":
            return self.call_line(name, args, 0)
        if lower == "contadordecandle":
            return Decimal(str(self.runtime.bar_index + 1))
        if lower == "quantityvol":
            return self.runtime._current_volume

        # --- Oscillators (round 14) ---
        if lower == "priceosc":
            return self._price_osc(int(args[0]), int(args[1]), int(args[2]), int(args[3]))
        if lower == "priceoscillator":
            period_series = self.runtime._get_price_series(args[0])
            return self._price_oscillator(period_series, int(args[1]), int(args[2]))
        if lower == "ultimateoscillator":
            return self._ultimate_oscillator(int(args[0]), int(args[1]), int(args[2]))
        if lower == "volatility":
            return self._volatility(int(args[0]))
        if lower == "histvolatility":
            return self._hist_volatility(int(args[0]), int(args[1]))
        if lower == "volumeosc":
            return self._volume_osc(int(args[0]), int(args[1]))
        if lower == "volumeroc":
            return self._volume_roc(int(args[0]))
        if lower == "stopatr":
            dado = int(args[3]) if len(args) > 3 else 0
            return self._stop_atr(self._to_decimal(args[0]), int(args[1]), int(args[2]), dado)
        if lower == "didiindex":
            return self.call_line(name, args, 0)

        # --- ParabolicSAR / HeikinAshi ---
        if lower == "parabolicsar":
            return self._parabolic_sar(self._to_decimal(args[0]), self._to_decimal(args[1]))
        if lower == "heikinashi":
            linha = int(args[2]) if len(args) > 2 else 1
            return self._heikin_ashi(linha)

        # --- Candlestick pattern detectors ---
        if lower == "c_doji":
            return self._c_doji(args[0])
        if lower == "c_shootingstar":
            return self._c_shooting_star(int(args[0]), args[1])
        if lower == "c_hammer_hangingman":
            return self._c_hammer_hangingman(int(args[0]), args[1], args[2], args[3])
        if lower == "c_bulleng_beareng":
            return self._c_bull_bear_engulfing(int(args[0]), args[1], args[2])
        if lower == "c_mornstar_evestar":
            return self._c_morning_evening_star(int(args[0]), args[1], args[2])
        if lower == "c_morndoji_evedoji":
            return self._c_morning_evening_doji_star(int(args[0]), args[1], args[2], args[3])
        if lower == "c_pierceline_dkcloud":
            return self._c_piercing_darkcloud(int(args[0]), args[1], args[2])
        if lower == "c_3whsolds_3blkcrows":
            return self._c_3soldiers_3crows(int(args[0]), args[1], args[2], args[3])

        # --- Option Greeks (placeholders) ---
        if lower == "strike":
            return Decimal("0")
        if lower == "delta":
            return Decimal("0")
        if lower == "theta":
            return Decimal("0")
        if lower == "vega":
            return Decimal("0")
        if lower == "daystoexpiration":
            return Decimal("0")

        # Default: return 0 for unknown built-ins (error recovery)
        return Decimal("0")

    # --- Helper methods ---

    def _to_decimal(self, value: RuntimeValue) -> Decimal:
        """Convert a runtime value to Decimal."""
        if isinstance(value, Decimal):
            return value
        if isinstance(value, (int, float)):
            return Decimal(str(value))
        if isinstance(value, bool):
            return Decimal("1") if value else Decimal("0")
        if isinstance(value, str):
            try:
                return Decimal(value)
            except Exception:
                return Decimal("0")
        return Decimal("0")

    def _to_int(self, value: RuntimeValue) -> int:
        return int(self._to_decimal(value))

    def _to_bool(self, value: RuntimeValue) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float, Decimal)):
            return value != 0
        if isinstance(value, str):
            return value.lower() in ("true", "verdadeiro", "1", "yes", "sim")
        return False

    # --- Indicator helpers ---

    def _sma(self, series: SeriesBuffer, period: int) -> Decimal:
        """Simple Moving Average."""
        if period <= 0 or series.bar_count < period:
            return Decimal("0")
        total = Decimal("0")
        for i in range(period):
            total += series.get(i)
        return total / Decimal(period)

    # EMA/Wilder-MA/Wilder-RSI all seed their recursion from the oldest bar
    # in the buffer (see _ema docstring) - the seed's influence only decays
    # to a small fraction once enough real bars have smoothed over it.
    # Below this multiple of `period`, the result is still measurably
    # biased toward the seed rather than a genuinely continuous average -
    # not wrong, just not yet converged.
    _RECURSIVE_MA_CONVERGENCE_FACTOR = 3

    def _warn_if_undercooked(self, series: SeriesBuffer, period: int, fn_label: str) -> None:
        """Warn once when a recursive (seed-biased) indicator is evaluated
        for a real trading decision without enough history behind it to
        have converged. See the development history, Rodada 21
        (the exact same bias, found and root-caused against a real Profit
        Pro export) - this makes that failure mode visible instead of a
        silently-wrong signal near the start of whatever window was given."""
        if self.runtime._orders_suppressed:
            # Part of the runtime's own warmup pass - expected to still be
            # under-converged, not a user-facing problem.
            return
        threshold = period * self._RECURSIVE_MA_CONVERGENCE_FACTOR
        if series.bar_count < threshold:
            # Message text is the dedup key for _warn_once - deliberately
            # excludes the live bar_count (which changes every bar) so this
            # collapses to a single entry per (fn_label, period) instead of
            # firing once per bar for the whole under-converged stretch.
            self.runtime._warn_once(
                f"{fn_label} de periodo {period} foi calculada com menos "
                f"barras de historico do que o recomendado (>= {threshold}) "
                f"antes do inicio das decisoes de negociacao. O valor pode "
                f"nao estar convergido - sinais no comeco do periodo podem "
                f"nao bater com um indicador rodando continuamente ha mais "
                f"tempo (ex.: no Profit Pro real). Forneca mais historico "
                f"antes do periodo operado e aumente warmup_bars."
            )

    def _recursive_ma_step(
        self,
        series: SeriesBuffer,
        period: int,
        alpha: Decimal,
        cache_kind: str,
    ) -> Decimal:
        """Shared incremental engine for _ema (alpha=2/(period+1)) and
        _wilder_ma (alpha=1/period) - identical recursion shape, only the
        smoothing constant differs.

        Used to unconditionally recompute the whole recursion from the
        oldest available bar on every single call - correct, but O(bar_count)
        per call, and every bar re-does that full walk, so a script calling
        this a handful of times per bar on a real multi-thousand-bar
        dataset cost O(bars * bars_back) overall (confirmed: a real ~16k-bar
        backtest with 6 MediaExp calls took 828s). A true EMA only needs
        its own previous value and the newest price to advance by one bar
        (ema[t] = alpha*price[t] + (1-alpha)*ema[t-1]) - mathematically
        the SAME formula the full recompute already applies, just cached
        instead of redone.

        series.recursive_ma_cache stores (total_pushed_at_computation,
        value) per (cache_kind, period) key - total_pushed (see
        SeriesBuffer's docstring), not bar_count, because bar_count stops
        growing once the buffer hits max_size, which would otherwise look
        identical to "no bar elapsed" forever after that point:
        - total_pushed unchanged since last call: same bar, same answer -
          return the cached value with no work at all (a script can
          reference the same MediaExp(...) more than once per bar).
        - total_pushed advanced by exactly 1: the common case - one O(1)
          step from the cached previous value.
        - anything else (first call ever, or a gap - e.g. a script that
          only calls this inside a conditional that didn't run every bar):
          falls back to the original full recompute, then seeds the cache
          from that result so subsequent bars go back to O(1).

        Only diverges from the old always-recompute behavior once
        bar_count has been sitting at max_size for a while (eviction
        already underway): the old code reseeded its recursion from
        whatever was CURRENTLY the oldest bar in the window on every
        call, so the effective seed silently drifted forward over a long
        run; this carries one continuous value forward instead, which is
        the actual definition of a continuously-carried EMA (see this
        method's callers' own docstrings) - a correctness improvement on
        long runs, not just a speed one, but real for anyone diffing
        against pre-existing numbers from a multi-thousand-bar run.
        """
        cache_key = (cache_kind, period)
        cached = series.recursive_ma_cache.get(cache_key)
        if cached is not None:
            cached_total, cached_value = cached
            if cached_total == series.total_pushed:
                return cached_value
            if cached_total == series.total_pushed - 1:
                value = alpha * series.get(0) + (Decimal("1") - alpha) * cached_value
                series.recursive_ma_cache[cache_key] = (series.total_pushed, value)
                return value
        n = series.bar_count
        value = series.get(n - 1)
        for i in range(n - 2, -1, -1):
            value = alpha * series.get(i) + (Decimal("1") - alpha) * value
        series.recursive_ma_cache[cache_key] = (series.total_pushed, value)
        return value

    def _ema(self, series: SeriesBuffer, period: int) -> Decimal:
        """Exponential Moving Average - mathematically identical to a
        continuously-carried EMA (the standard used by every charting
        platform), unlike restarting the recursion from a single raw price
        every `period`-bar window, which forgets everything older than
        `period` bars and never converges to the real value. See
        _recursive_ma_step for how that recursion is actually carried
        forward in O(1) per bar instead of being redone from scratch.
        """
        if period <= 0 or series.bar_count == 0:
            return Decimal("0")
        alpha = Decimal("2") / (Decimal(period) + Decimal("1"))
        if series.bar_count < period:
            return self._sma(series, period)
        self._warn_if_undercooked(series, period, "MediaExp/XAverage")
        return self._recursive_ma_step(series, period, alpha, "ema")

    def _highest(self, series: SeriesBuffer, period: int) -> Decimal:
        """Highest value over period."""
        if period <= 0 or series.bar_count == 0:
            return Decimal("0")
        period = min(period, series.bar_count)
        highest = Decimal("-Infinity")
        for i in range(period):
            val = series.get(i)
            if val > highest:
                highest = val
        return highest

    def _lowest(self, series: SeriesBuffer, period: int) -> Decimal:
        """Lowest value over period."""
        if period <= 0 or series.bar_count == 0:
            return Decimal("0")
        period = min(period, series.bar_count)
        lowest = Decimal("Infinity")
        for i in range(period):
            val = series.get(i)
            if val < lowest:
                lowest = val
        return lowest

    def _top_bottom_detector(self, period: int) -> Decimal:
        """TopBottomDetector(Periodo) - "Detector de Topos e Fundos"
        (manual NTSL (Nelogica) 19.135): "identifica valores extremos
        no grafico... filtrando as oscilacoes menos significativas."

        BEST-EFFORT RECONSTRUCTION, not verified bit-exact against a
        real Profit Pro trade log (unlike the rest of this session's
        fixes) - the manual describes the function's purpose in prose
        but does not publish its formula, unlike almost every other
        NTSL builtin. If a script using this diverges from its real
        Profit Pro behavior, this is the first place to check.

        Implemented as a lagging swing tracker, the standard shape for
        a "top/bottom detector": whenever the current bar's High is
        the highest High of the last `period` bars, that High becomes
        the newly confirmed "top"; whenever the current Low is the
        lowest Low of the window, it becomes the newly confirmed
        "bottom". Between confirmations the last confirmed value holds
        steady (a flat line, like a lagging ZigZag/swing-point series)
        - this is what makes rising/falling comparisons against a past
        bar (e.g. `TopBottomDetector(3) > TopBottomDetector(3)[2]`)
        meaningful as a trend-direction filter.
        """
        if period <= 0:
            return Decimal("0")
        high_series = self.runtime._get_series("high")
        low_series = self.runtime._get_series("low")
        highest = self._highest(high_series, period)
        lowest = self._lowest(low_series, period)
        current_high = high_series.current
        current_low = low_series.current

        state = self.runtime._top_bottom_state.setdefault(
            period, {"value": Decimal("0")}
        )
        if current_high >= highest:
            state["value"] = current_high
        elif current_low <= lowest:
            state["value"] = current_low
        return state["value"]

    def _wilder_rsi_averages(self, series: SeriesBuffer, period: int) -> tuple:
        """Incremental engine for _rsi's rsi_type=0 (classic Wilder)
        branch - same idea as _recursive_ma_step, but the recursion
        carries TWO running values (avg_gain/avg_loss) instead of one, so
        it gets its own cache entry rather than reusing that helper.
        Falls back to the original full walk (seed from the oldest
        `period` changes, then one Wilder step per bar forward to the
        present) on the first call or after a gap - see
        _recursive_ma_step's docstring for the exact same reasoning
        (total_pushed vs bar_count, same-bar reuse, etc.), which applies
        here unchanged."""
        n = series.bar_count
        cache_key = ("rsi_wilder", period)
        cached = series.recursive_ma_cache.get(cache_key)
        if cached is not None:
            cached_total, (cached_gain, cached_loss) = cached
            if cached_total == series.total_pushed:
                return cached_gain, cached_loss
            if cached_total == series.total_pushed - 1:
                change = series.get(0) - series.get(1)
                gain = change if change >= 0 else Decimal("0")
                loss = -change if change < 0 else Decimal("0")
                avg_gain = (cached_gain * Decimal(period - 1) + gain) / Decimal(period)
                avg_loss = (cached_loss * Decimal(period - 1) + loss) / Decimal(period)
                series.recursive_ma_cache[cache_key] = (series.total_pushed, (avg_gain, avg_loss))
                return avg_gain, avg_loss
        gains = Decimal("0")
        losses = Decimal("0")
        for i in range(n - period - 1, n - 1):
            change = series.get(i) - series.get(i + 1)
            if change >= 0:
                gains += change
            else:
                losses += abs(change)
        avg_gain = gains / Decimal(period)
        avg_loss = losses / Decimal(period)
        for i in range(n - period - 2, -1, -1):
            change = series.get(i) - series.get(i + 1)
            gain = change if change >= 0 else Decimal("0")
            loss = -change if change < 0 else Decimal("0")
            avg_gain = (avg_gain * Decimal(period - 1) + gain) / Decimal(period)
            avg_loss = (avg_loss * Decimal(period - 1) + loss) / Decimal(period)
        series.recursive_ma_cache[cache_key] = (series.total_pushed, (avg_gain, avg_loss))
        return avg_gain, avg_loss

    def _rsi(self, series: SeriesBuffer, period: int, rsi_type: int = 0) -> Decimal:
        """Relative Strength Index.

        rsi_type: 0=Classico (Wilder) - seeded from the OLDEST `period`
        changes available, then smoothed forward through the rest of
        history in chronological order so the most recent change has the
        most influence, updating both the gain and loss averages on every
        step (the side with no change that step still decays toward 0,
        rather than being left untouched). 1=Simples - a plain average of
        the most recent `period` gains/losses, no persisted memory.
        """
        n = series.bar_count
        if period <= 0 or n < period + 1:
            return Decimal("50")
        if rsi_type == 1:
            gains = Decimal("0")
            losses = Decimal("0")
            for i in range(period):
                change = series.get(i) - series.get(i + 1)
                if change >= 0:
                    gains += change
                else:
                    losses += abs(change)
            avg_gain = gains / Decimal(period)
            avg_loss = losses / Decimal(period)
        else:
            self._warn_if_undercooked(series, period, "RSI/IFR (Wilder)")
            avg_gain, avg_loss = self._wilder_rsi_averages(series, period)
        if avg_loss == 0:
            return Decimal("100")
        rs = avg_gain / avg_loss
        return Decimal("100") - (Decimal("100") / (Decimal("1") + rs))

    def _wilder_ma(self, series: SeriesBuffer, period: int) -> Decimal:
        """Welles Wilder moving average - same recursion as _ema but with
        alpha=1/period instead of 2/(period+1). Shared "Tipo=2" branch for
        AvgTrueRange/Momentum/ROC (manual NTSL (Nelogica) 19.22/19.77/19.102).
        See _recursive_ma_step for the incremental (O(1)/bar) execution."""
        if period <= 0 or series.bar_count == 0:
            return Decimal("0")
        alpha = Decimal("1") / Decimal(period)
        if series.bar_count < period:
            return self._sma(series, period)
        self._warn_if_undercooked(series, period, "Media Wilder (Tipo=2)")
        return self._recursive_ma_step(series, period, alpha, "wilder")

    def _weighted_ma(self, series: SeriesBuffer, period: int) -> Decimal:
        """Linearly weighted moving average - most recent bar gets weight
        `period`, decaying to 1 for the oldest bar in the window. Shared
        "Tipo=3" branch for AvgTrueRange/Momentum/ROC."""
        if period <= 0 or series.bar_count < period:
            return Decimal("0")
        total_weight = Decimal(period * (period + 1) // 2)
        acc = Decimal("0")
        for i in range(period):
            weight = Decimal(period - i)
            acc += series.get(i) * weight
        return acc / total_weight

    def _ma_by_type(self, series: SeriesBuffer, period: int, tipo: int) -> Decimal:
        """Dispatch to the moving average matching NTSL's standard Tipo
        convention (0=Aritmetica,1=Exponencial,2=Welles Wilder,
        3=Ponderada), shared by AvgTrueRange/Momentum/ROC."""
        if tipo == 1:
            return self._ema(series, period)
        if tipo == 2:
            return self._wilder_ma(series, period)
        if tipo == 3:
            return self._weighted_ma(series, period)
        return self._sma(series, period)

    def _adaptive_moving_average(self, period: int, fast_sc: int, slow_sc: int) -> Decimal:
        """AdaptiveMovingAverage(Periodo,FastSC,SlowSC) - 
        manual NTSL (Nelogica) 19.6. Kaufman's Adaptive Moving Average (KAMA): an
        Efficiency Ratio (net change / sum of bar-to-bar changes over
        Periodo) scales the smoothing constant each bar between FastSC
        and SlowSC. Recomputed fresh each call, walking oldest-to-newest
        (same architecture as _ema/_rsi/_parabolic_sar) - seeded from the
        oldest available Close, no persisted cross-bar state."""
        close = self.runtime._get_series("close")
        n = close.bar_count
        if period <= 0 or n == 0:
            return Decimal("0")
        if n <= period:
            return close.get(0)
        fastest_sc = Decimal("2") / (Decimal(fast_sc) + Decimal("1"))
        slowest_sc = Decimal("2") / (Decimal(slow_sc) + Decimal("1"))
        vals = [close.get(i) for i in range(n - 1, -1, -1)]
        kama = vals[period]
        for i in range(period + 1, len(vals)):
            change = abs(vals[i] - vals[i - period])
            volatility = sum((abs(vals[j] - vals[j - 1]) for j in range(i - period + 1, i + 1)), Decimal("0"))
            er = change / volatility if volatility != 0 else Decimal("0")
            sc = (er * (fastest_sc - slowest_sc) + slowest_sc) ** 2
            kama = kama + sc * (vals[i] - kama)
        return kama

    def _tilson(self, fator: Decimal, media: int) -> Decimal:
        """Tilson(Fator,Media) - manual NTSL (Nelogica) 19.131. Tillson's
        T3 Moving Average: a sextuple-EMA cascade blended by the "volume
        factor" Fator, the standard public T3 formula (Tim Tillson,
        Stocks & Commodities 1998).

        The six EMAs are chained through _persistent_bar_series (one push
        per bar into a stable buffer) instead of being rebuilt over the
        whole history on every call. The old form ran _ema_series six
        times across all bars per call, and being called once per script
        bar that is O(bars^2) overall: measured at ~3s for 700 bars,
        which extrapolates to ~20 minutes on the 14,334-bar 1min WINV26
        dataset - the same hang already fixed in _macd_lines, _trix and
        _hull_ma. Chaining persistent levels keeps each EMA O(1) per bar
        via _recursive_ma_step's own cache.

        Also strictly more correct on long runs, for the reason _ema's
        docstring gives: a continuously-carried EMA never forgets bars
        older than `period`, whereas rebuilding from a sliding window
        reseeds the recursion at a point that drifts forward over time.
        """
        close = self.runtime._get_series("close")
        if media <= 0 or close.bar_count == 0:
            return Decimal("0")
        e1 = self._get_persistent_ma_level(close, "close", media, 1)
        e2 = self._get_persistent_ma_level(e1, f"t3e1_{media}", media, 1)
        e3 = self._get_persistent_ma_level(e2, f"t3e2_{media}", media, 1)
        e4 = self._get_persistent_ma_level(e3, f"t3e3_{media}", media, 1)
        e5 = self._get_persistent_ma_level(e4, f"t3e4_{media}", media, 1)
        e6 = self._get_persistent_ma_level(e5, f"t3e5_{media}", media, 1)
        c1 = -(fator ** 3)
        c2 = Decimal("3") * fator ** 2 + Decimal("3") * fator ** 3
        c3 = -Decimal("6") * fator ** 2 - Decimal("3") * fator - Decimal("3") * fator ** 3
        c4 = Decimal("1") + Decimal("3") * fator + fator ** 3 + Decimal("3") * fator ** 2
        return c1 * e6.get(0) + c2 * e5.get(0) + c3 * e4.get(0) + c4 * e3.get(0)

    def _ema_series(self, vals: List[Decimal], period: int) -> List[Decimal]:
        """EMA of a plain oldest-to-newest value list, returned as a list
        of the same length (each entry the EMA carried up to that point) -
        the list-based counterpart to _ema (which only returns the final
        value) needed to chain multiple EMA passes together (Tilson's T3
        cascade)."""
        if not vals:
            return []
        if period <= 0:
            return list(vals)
        alpha = Decimal("2") / (Decimal(period) + Decimal("1"))
        out = [vals[0]]
        for v in vals[1:]:
            out.append(alpha * v + (Decimal("1") - alpha) * out[-1])
        return out

    def _kvo_lines(self, media_longa: int, media_curta: int, sinal: int) -> tuple:
        """KVO(MediaLonga,MediaCurta,Sinal) - manual NTSL (Nelogica)
        19.66. Klinger Volume Oscillator: a "Volume Force" derived from
        each bar's trend direction (High+Low+Close vs the prior bar) and
        the cumulative daily range since the last trend reversal, then
        MACD-shaped (EMA(MediaCurta)-EMA(MediaLonga) of Volume Force,
        Signal=EMA(Sinal) of that line). Recomputed fresh each call,
        walking oldest-to-newest (same architecture as _macd_lines/
        _parabolic_sar) - no persisted cross-bar state."""
        high_s = self.runtime._get_series("high")
        low_s = self.runtime._get_series("low")
        close_s = self.runtime._get_series("close")
        volume_s = self.runtime._get_series("volume")
        n = close_s.bar_count
        if n < 2 or media_longa <= 0 or media_curta <= 0 or n <= media_longa:
            return Decimal("0"), Decimal("0")
        highs = [high_s.get(i) for i in range(n - 1, -1, -1)]
        lows = [low_s.get(i) for i in range(n - 1, -1, -1)]
        closes = [close_s.get(i) for i in range(n - 1, -1, -1)]
        volumes = [volume_s.get(i) for i in range(n - 1, -1, -1)]

        hlc = [highs[i] + lows[i] + closes[i] for i in range(n)]
        dm = [highs[i] - lows[i] for i in range(n)]
        trend = [Decimal("1")]
        cm = [dm[0]]
        for i in range(1, n):
            t = Decimal("1") if hlc[i] >= hlc[i - 1] else Decimal("-1")
            trend.append(t)
            if t == trend[i - 1]:
                cm.append(cm[i - 1] + dm[i])
            else:
                cm.append(dm[i - 1] + dm[i])
        vf = []
        for i in range(n):
            if cm[i] == 0:
                vf.append(Decimal("0"))
            else:
                vf.append(volumes[i] * abs(Decimal("2") * (dm[i] / cm[i] - Decimal("1"))) * trend[i] * Decimal("100"))

        kvo_vals = []
        for avail in range(media_longa, n + 1):
            sub = SeriesBuffer(name="_e_vf", values=vf[:avail])
            kvo_vals.append(self._ema(sub, media_curta) - self._ema(sub, media_longa))
        kvo_series = SeriesBuffer(name="_e_kvo", values=kvo_vals)
        kvo_line = kvo_series.get(0)
        signal_line = self._ema(kvo_series, sinal) if sinal > 0 else kvo_line
        return kvo_line, kvo_line - signal_line

    def _pivot_lines(self, normal: bool, tres_linhas: bool) -> tuple:
        """Pivot(Normal,TresLinhas) - manual NTSL (Nelogica) 19.94.
        Classic floor pivot points computed from the PREVIOUS completed
        day's High/Low/Close (Normal=True: (H+L+C)/3; Normal=False:
        (O+H+L+C)/4), reusing the daily bar history already built for
        CloseD/HighD/etc (_tf_bars/_tf_value). Standard floor-pivot R/S
        formulas (R1=2P-L, S1=2P-H, R2=P+(H-L), S2=P-(H-L),
        R3=H+2(P-L), S3=L-2(H-P)). Line order per the manual:
        TresLinhas=True -> [Pivot,R3,S3,R2,S2,R1,S1];
        TresLinhas=False -> [Pivot,R2,S2,R1,S1]."""
        rt = self.runtime
        prev_open = rt._tf_value("day", "open", 1)
        prev_high = rt._tf_value("day", "high", 1)
        prev_low = rt._tf_value("day", "low", 1)
        prev_close = rt._tf_value("day", "close", 1)
        if normal:
            pivot = (prev_high + prev_low + prev_close) / Decimal("3")
        else:
            pivot = (prev_open + prev_high + prev_low + prev_close) / Decimal("4")
        r1 = Decimal("2") * pivot - prev_low
        s1 = Decimal("2") * pivot - prev_high
        r2 = pivot + (prev_high - prev_low)
        s2 = pivot - (prev_high - prev_low)
        r3 = prev_high + Decimal("2") * (pivot - prev_low)
        s3 = prev_low - Decimal("2") * (prev_high - pivot)
        if tres_linhas:
            return (pivot, r3, s3, r2, s2, r1, s1)
        return (pivot, r2, s2, r1, s1)

    # Classic 8-level Fibonacci retracement ratios (manual NTSL (Nelogica)
    # 19.15), in the manual's own documented order.
    _FIB_RATIOS = [Decimal(r) for r in
                   ("0", "0.236", "0.382", "0.5", "0.618", "0.786", "1", "1.618")]

    def _auto_fibonacci(self, periodo: int, niveis: int, linha: int) -> Decimal:
        """AutoFibonacci(Periodo,Niveis)|Linha| - manual NTSL (Nelogica)
        19.15. Classic retracement levels over the Highest High/Lowest Low
        of the last Periodo bars. No worked numeric example confirms the
        anchor direction (retracement measured down from the High vs up
        from the Low) - implemented as the more common charting-platform
        default, 0%=High/100%=Low (documented assumption). Niveis caps how
        many of the 8 levels are considered valid; Linha (via |Linha|,
        default 0) selects among them."""
        high = self.runtime._get_series("high")
        low = self.runtime._get_series("low")
        hi = self._highest(high, periodo)
        lo = self._lowest(low, periodo)
        niveis = min(max(niveis, 1), 8)
        idx = min(max(linha, 0), niveis - 1, 7)
        ratio = self._FIB_RATIOS[idx]
        return hi - ratio * (hi - lo)

    def _auto_fibonacci_custom(self, periodo: int, valor_nivel: Decimal) -> Decimal:
        """AutoFibonacciCustom(Periodo,ValorDoNivel) - 
        manual NTSL (Nelogica) 19.16. Same retracement anchor as AutoFibonacci, but
        ValorDoNivel is a percentage (worked example: 75.5 -> 75.5%, not a
        0-1 ratio)."""
        high = self.runtime._get_series("high")
        low = self.runtime._get_series("low")
        hi = self._highest(high, periodo)
        lo = self._lowest(low, periodo)
        ratio = valor_nivel / Decimal("100")
        return hi - ratio * (hi - lo)

    def _darvas_box_lines(self) -> tuple:
        """DarvasBox()|Linha| - manual NTSL (Nelogica) 19.40 (0=Compra,
        1=Venda). The real Darvas Box technique is a discretionary,
        stateful "N consecutive bars failing to make a new high confirms
        the box" formation with no Periodo parameter documented at all -
        approximated here as a fixed 20-bar Highest High/Lowest Low
        channel (a conventional consolidation-window default, same idea
        as a Donchian Channel), documented assumption rather than the
        genuine discretionary algorithm."""
        high = self.runtime._get_series("high")
        low = self.runtime._get_series("low")
        period = min(20, high.bar_count) or 1
        return self._highest(high, period), self._lowest(low, period)

    def _linreg_channel_lines(
        self, periodo: int, usar_sup: bool, desvio_sup: Decimal,
        usar_inf: bool, desvio_inf: Decimal,
    ) -> tuple:
        """LinearRegressionChannel(Periodo,UsarDesvioSuperior,
        DesvioSuperior,UsarDesvioInferior,DesvioInferior) - 
        manual NTSL (Nelogica) 19.69. Standard least-squares regression line over
        the last Periodo closes (Central = the line's value at the
        current/most-recent bar), +/- DesvioX * standard error of the fit
        (population-style, matching "the channel's own deviation" rather
        than a sampling estimate) when the corresponding UsarDesvioX flag
        is set - otherwise that band collapses onto Central."""
        close = self.runtime._get_series("close")
        n = min(periodo, close.bar_count)
        if n < 2:
            c = close.get(0) if close.bar_count else Decimal("0")
            return c, c, c
        ys = [close.get(i) for i in range(n - 1, -1, -1)]
        xs = [Decimal(i) for i in range(n)]
        n_d = Decimal(n)
        sum_x = sum(xs, Decimal("0"))
        sum_y = sum(ys, Decimal("0"))
        sum_xy = sum((xs[i] * ys[i] for i in range(n)), Decimal("0"))
        sum_x2 = sum((x * x for x in xs), Decimal("0"))
        denom = n_d * sum_x2 - sum_x * sum_x
        if denom == 0:
            slope = Decimal("0")
            intercept = sum_y / n_d
        else:
            slope = (n_d * sum_xy - sum_x * sum_y) / denom
            intercept = (sum_y - slope * sum_x) / n_d
        central = intercept + slope * xs[-1]
        residuals_sq = sum(
            ((ys[i] - (intercept + slope * xs[i])) ** 2 for i in range(n)), Decimal("0"),
        )
        import math
        stderr = Decimal(str(math.sqrt(float(residuals_sq / n_d))))
        superior = central + desvio_sup * stderr if usar_sup else central
        inferior = central - desvio_inf * stderr if usar_inf else central
        return central, superior, inferior

    def _typical_price_at(self, offset: int) -> Decimal:
        """(High+Low+Close)/3 at a given bar offset."""
        h = self.runtime._get_series("high").get(offset)
        l = self.runtime._get_series("low").get(offset)
        c = self.runtime._get_series("close").get(offset)
        return (h + l + c) / Decimal("3")

    def _median_price_at(self, offset: int) -> Decimal:
        """(High+Low)/2 at a given bar offset."""
        h = self.runtime._get_series("high").get(offset)
        l = self.runtime._get_series("low").get(offset)
        return (h + l) / Decimal("2")

    def _weighted_close_at(self, offset: int) -> Decimal:
        """(High+Low+2*Close)/4 at a given bar offset."""
        h = self.runtime._get_series("high").get(offset)
        l = self.runtime._get_series("low").get(offset)
        c = self.runtime._get_series("close").get(offset)
        return (h + l + Decimal("2") * c) / Decimal("4")

    def _avg_true_range(self, period: int, tipo: int = 0) -> Decimal:
        """AvgTrueRange(Periodo, Tipo) - manual NTSL (Nelogica) 19.22.
        Reads the persistent True Range series pushed once per bar in
        on_bar() (same pattern as OBV/VWAP) instead of rebuilding it from
        scratch on every call, so _ma_by_type's Tipo=1/2 branches reuse
        the incremental EMA/Wilder caches instead of O(n) recompute."""
        tr_series = self.runtime._get_series("__true_range__")
        if period <= 0 or tr_series.bar_count == 0:
            return Decimal("0")
        return self._ma_by_type(tr_series, period, tipo)

    def _highest_bar(self, series: SeriesBuffer, period: int) -> Decimal:
        """HighestBar(SerieDeDados, Periodo) - manual NTSL (Nelogica) 24.5.
        Bars-ago offset of the highest value in the window (0 = current bar)."""
        n = series.bar_count
        if period <= 0 or n == 0:
            return Decimal("0")
        period = min(period, n)
        best_val = series.get(0)
        best_offset = 0
        for i in range(1, period):
            v = series.get(i)
            if v > best_val:
                best_val = v
                best_offset = i
        return Decimal(str(best_offset))

    def _lowest_bar(self, series: SeriesBuffer, period: int) -> Decimal:
        """LowestBar(SerieDeDados, Periodo) - manual NTSL (Nelogica) 24.7."""
        n = series.bar_count
        if period <= 0 or n == 0:
            return Decimal("0")
        period = min(period, n)
        best_val = series.get(0)
        best_offset = 0
        for i in range(1, period):
            v = series.get(i)
            if v < best_val:
                best_val = v
                best_offset = i
        return Decimal(str(best_offset))

    def _all_time_high(self) -> Decimal:
        """AllTimeHigh() - manual NTSL (Nelogica) 19.10. Highest(High) over
        the entire available history, reusing _highest."""
        high_series = self.runtime._get_series("high")
        return self._highest(high_series, high_series.bar_count)

    def _all_time_low(self) -> Decimal:
        """AllTimeLow() - manual NTSL (Nelogica) 19.11."""
        low_series = self.runtime._get_series("low")
        return self._lowest(low_series, low_series.bar_count)

    def _bars_since_extreme(self, series: SeriesBuffer, period: int, find_max: bool) -> int:
        n = series.bar_count
        period = min(period, n)
        if period <= 0:
            return 0
        best_val = series.get(0)
        best_offset = 0
        for i in range(1, period):
            v = series.get(i)
            if (find_max and v > best_val) or (not find_max and v < best_val):
                best_val = v
                best_offset = i
        return best_offset

    def _aroon_up(self, period: int) -> Decimal:
        if period <= 0:
            return Decimal("0")
        offset = self._bars_since_extreme(self.runtime._get_series("high"), period, True)
        return (Decimal(period - offset) / Decimal(period)) * Decimal("100")

    def _aroon_down(self, period: int) -> Decimal:
        if period <= 0:
            return Decimal("0")
        offset = self._bars_since_extreme(self.runtime._get_series("low"), period, False)
        return (Decimal(period - offset) / Decimal(period)) * Decimal("100")

    def _ma_series_by_type(self, series: SeriesBuffer, period: int, tipo: int, count: int) -> SeriesBuffer:
        """Build a series of up to `count` most-recent moving-average
        values (oldest first), each computed by _ma_by_type over its own
        `period`-bar window ending at that point. Shared by TRIX and
        HullMovingAverage, which both need a MA *series* (not just
        today's value) to smooth again on top."""
        n = series.bar_count
        count = max(0, min(count, n))
        values = []
        for offset in range(count - 1, -1, -1):
            avail = n - offset
            if avail < period:
                continue
            sub_values = [series.get(offset + k) for k in range(avail - 1, -1, -1)]
            sub = SeriesBuffer(name="_e_sub", values=sub_values)
            values.append(self._ma_by_type(sub, period, tipo))
        return SeriesBuffer(name="_e_ma_series", values=values)

    def _get_persistent_ma_level(self, source: SeriesBuffer, source_key: str, period: int, tipo: int) -> SeriesBuffer:
        """Return a persistent, incrementally-maintained SeriesBuffer
        holding `source`'s period-bar moving-average-by-type, one value
        pushed per bar - used to chain TRIX/TRIXM's triple smoothing
        (MA-of-MA-of-MA) without _ma_series_by_type's O(bars)-per-call
        ephemeral-sub-series rebuild (see _trix/_trixm below: that old
        approach was called once per script bar and itself did a full
        O(bars) recompute per call, so three chained levels made a real
        multi-thousand-bar backtest O(bars^2)-O(bars^3) overall - the
        same bug class fixed in _macd_lines; confirmed hung for 10+
        minutes on TRIX(...) over a real ~17k-bar 1min WIN backtest).

        `source_key` is a caller-supplied stable identity string (NOT
        `source`'s own id() - level2/level3's `source` is itself a fresh
        SeriesBuffer built by THIS method on the very first call, so
        pinning to Python object identity would work but reads less
        clearly than a caller-chosen name); combined with `period`/`tipo`
        it forms the cache key, since e.g. TRIX and TRIXM called with the
        same (media,tipo) legitimately share identical level1/level2/
        level3 series and should reuse one persisted buffer, not keep
        two redundant copies.

        Only `source.get(0)` (the value AS OF THIS BAR) is ever read -
        deliberately not using _ma_by_type on a growing window each time
        the way the old code did, since `_ema`/`_wilder_ma` already do
        that internally via their own recursive_ma_cache once `source`
        itself is a stable, continuously-carried object (true here,
        since this method always returns the SAME buffer for a given
        key across bars)."""
        key = f"__ma_level_{source_key}_{period}_{tipo}__"
        return self._persistent_bar_series(
            key, lambda: self._ma_by_type(source, period, tipo)
        )

    def _persistent_bar_series(self, key: str, compute) -> SeriesBuffer:
        """Persistent SeriesBuffer that takes exactly ONE push per bar,
        the first time it is asked for in that bar.

        The shared primitive behind every "derived series" an indicator
        needs to smooth again on top of (TRIX's triple chain,
        HullMovingAverage's WMA-of-WMA). Returning the SAME buffer
        object every bar is the point: _recursive_ma_step's incremental
        EMA/Wilder cache is keyed on the buffer instance, so this keeps
        those O(1) per bar. Rebuilding an ephemeral series per call
        instead - what _ma_series_by_type does - costs O(bars) per call
        and, being called once per bar, O(bars^2) to O(bars^3) overall;
        that is the exact shape of the hangs already fixed in
        _macd_lines and _trix (and, via this helper, _hull_ma).

        `compute` is only invoked on the bar's first request, so it must
        be a pure function of data already fixed for that bar.
        """
        buf = self.runtime._get_series(key)
        if self.runtime._ma_level_pushed_bar.get(key, -1) != self.runtime.bar_index:
            buf.push(compute())
            self.runtime._ma_level_pushed_bar[key] = self.runtime.bar_index
        return buf

    def _trix_levels(self, media: int, tipo: int) -> SeriesBuffer:
        """Shared triple-smoothing chain for _trix()/_trixm() - see
        _get_persistent_ma_level() for why this replaced the old
        _ma_series_by_type-based rebuild-from-scratch approach."""
        close = self.runtime._get_series("close")
        level1 = self._get_persistent_ma_level(close, "close", media, tipo)
        level2 = self._get_persistent_ma_level(level1, f"trixL1_{media}_{tipo}", media, tipo)
        level3 = self._get_persistent_ma_level(level2, f"trixL2_{media}_{tipo}", media, tipo)
        return level3

    def _trix(self, media: int, tipo: int) -> Decimal:
        """TRIX(Media, Tipo) - manual NTSL (Nelogica) 19.127. Percent
        rate-of-change of a triple-smoothed moving average of Close."""
        close = self.runtime._get_series("close")
        if media <= 0 or close.bar_count < media:
            return Decimal("0")
        level3 = self._trix_levels(media, tipo)
        if level3.bar_count < 2:
            return Decimal("0")
        today = level3.get(0)
        yesterday = level3.get(1)
        if yesterday == 0:
            return Decimal("0")
        return (today - yesterday) / yesterday * Decimal("100")

    def _trixm(self, media: int, tipo: int) -> Decimal:
        """TRIXM(Media,Tipo) - manual NTSL (Nelogica) 19.128. The
        manual describes it as "TRIX's own rate-of-variation measure"
        (more aggressive/momentum-like than TRIX itself) - implemented as
        TRIX's own bar-over-bar change (the derivative of TRIX, reusing
        the same triple-smoothed level3 series as _trix). No worked
        numeric example to confirm the exact convention - documented
        assumption."""
        close = self.runtime._get_series("close")
        if media <= 0 or close.bar_count < media:
            return Decimal("0")
        level3 = self._trix_levels(media, tipo)
        if level3.bar_count < 3:
            return Decimal("0")
        t0, t1, t2 = level3.get(0), level3.get(1), level3.get(2)
        if t1 == 0 or t2 == 0:
            return Decimal("0")
        trix_today = (t0 - t1) / t1 * Decimal("100")
        trix_yesterday = (t1 - t2) / t2 * Decimal("100")
        return trix_today - trix_yesterday

    def _ravi(self, media_longa: int, media_curta: int) -> Decimal:
        """Ravi(MediaLonga,MediaCurta) - manual NTSL (Nelogica) 19.106.
        Standard public RAVI (Range Action Verification Index):
        (SMA(Close,MediaCurta)-SMA(Close,MediaLonga))/SMA(Close,MediaLonga)*100."""
        close = self.runtime._get_series("close")
        curta = self._sma(close, media_curta)
        longa = self._sma(close, media_longa)
        if longa == 0:
            return Decimal("0")
        return (curta - longa) / longa * Decimal("100")

    def _hilo_activator_lines(self, periodo: int) -> tuple:
        """HiloActivator(Periodo)|Linha| - manual NTSL (Nelogica) 19.61.
        Chuck LeBeau's HiLo Activator: trails SMA(Low,Periodo) while in an
        uptrend (support) and SMA(High,Periodo) while in a downtrend
        (resistance), flipping trend whenever Close crosses to the other
        side of the current value. The very first bar's trend direction is
        seeded arbitrarily (Close>=SMA(Low)), an undocumented convention
        since the manual gives no worked example.
        Returns (Valor,Tendencia) - Tendencia: 0=Baixa,1=Alta.

        Carried forward incrementally through close.recursive_ma_cache,
        the same mechanism _recursive_ma_step uses for EMA/Wilder (see
        that method's docstring for the total_pushed convention). The
        recursion is a pure function of the High/Low/Close history, so it
        used to be re-derived by walking the WHOLE history
        oldest-to-newest on every call - rebuilding two full SMA series
        each time to do it. HiloActivator(...) is called at least once
        per script bar, which made a backtest O(bars^2): a 2.282-bar
        WINV26 15min run calling it once per bar did not finish in 10
        minutes, while the other 14 strategies in the same batch took
        5-10 seconds each. Same defect, and same fix, already documented
        for MACD in _macd_lines.

        Three cases, as in _recursive_ma_step:
        - total_pushed unchanged: same bar, return the cached state (a
          script can reference HiloActivator more than once per bar, and
          asking for |0| plus |1| is already two calls);
        - total_pushed advanced by exactly 1: one O(1) step, applying the
          same flip test the full loop body applies;
        - anything else (first call, or a gap because the call sits
          inside a conditional that did not run every bar): full
          recompute, then seed the cache.

        Like the EMA fix, this diverges from the old always-recompute
        behavior only once bar_count has been sitting at max_size long
        enough for eviction to matter: the old code reseeded its trend
        from whatever was CURRENTLY the oldest bar in the window on every
        call, so the seed silently drifted forward over a long run. This
        carries one continuous state forward instead, which is what a
        trailing activator actually is - a correctness improvement on
        long runs, not only a speed one.
        """
        close = self.runtime._get_series("close")
        high = self.runtime._get_series("high")
        low = self.runtime._get_series("low")
        n = close.bar_count
        if periodo <= 0 or n < periodo + 1:
            c = close.get(0) if n else Decimal("0")
            return c, Decimal("1")

        cache_key = ("hilo", periodo)
        cached = close.recursive_ma_cache.get(cache_key)
        if cached is not None:
            cached_total, cached_state = cached
            if cached_total == close.total_pushed:
                is_up, value = cached_state
                return value, (Decimal("1") if is_up else Decimal("0"))
            if cached_total == close.total_pushed - 1:
                is_up, value = cached_state
                sma_h = self._ma_by_type(high, periodo, 0)
                sma_l = self._ma_by_type(low, periodo, 0)
                c0 = close.get(0)
                if is_up:
                    if c0 < value:
                        is_up = False
                        value = sma_h
                    else:
                        value = sma_l
                else:
                    if c0 > value:
                        is_up = True
                        value = sma_l
                    else:
                        value = sma_h
                close.recursive_ma_cache[cache_key] = (
                    close.total_pushed, (is_up, value))
                return value, (Decimal("1") if is_up else Decimal("0"))

        sma_high = self._ma_series_by_type(high, periodo, 0, n)
        sma_low = self._ma_series_by_type(low, periodo, 0, n)
        count = min(sma_high.bar_count, sma_low.bar_count, n)
        if count == 0:
            return close.get(0), Decimal("1")
        closes = [close.get(i) for i in range(count - 1, -1, -1)]
        highs_ma = sma_high.values[-count:]
        lows_ma = sma_low.values[-count:]
        is_up = closes[0] >= lows_ma[0]
        value = lows_ma[0] if is_up else highs_ma[0]
        for i in range(1, count):
            if is_up:
                if closes[i] < value:
                    is_up = False
                    value = highs_ma[i]
                else:
                    value = lows_ma[i]
            else:
                if closes[i] > value:
                    is_up = True
                    value = lows_ma[i]
                else:
                    value = highs_ma[i]
        close.recursive_ma_cache[cache_key] = (close.total_pushed, (is_up, value))
        return value, (Decimal("1") if is_up else Decimal("0"))

    def _vwma(self, period: int) -> Decimal:
        """VWMA(Periodo) - manual NTSL (Nelogica) 19.152."""
        close = self.runtime._get_series("close")
        volume = self.runtime._get_series("volume")
        n = close.bar_count
        if period <= 0 or n < period:
            return Decimal("0")
        num = Decimal("0")
        den = Decimal("0")
        for i in range(period):
            v = volume.get(i)
            num += close.get(i) * v
            den += v
        if den == 0:
            return Decimal("0")
        return num / den

    def _hull_ma(self, period: int) -> Decimal:
        """HullMovingAverage(Periodo) - manual NTSL (Nelogica) 19.63.
        WMA(2*WMA(n/2) - WMA(n), sqrt(n)), reusing _ma_series_by_type
        (Tipo=3, Ponderada) for both the inner WMAs and the final smooth."""
        close = self.runtime._get_series("close")
        n = close.bar_count
        if period <= 0 or n < period:
            return Decimal("0")
        half = max(1, period // 2)
        sqrt_p = max(1, int(Decimal(period).sqrt()))
        # Persistent per-bar series (see _persistent_bar_series) rather
        # than _ma_series_by_type's full-history rebuild: this is called
        # once per bar and that rebuild is itself O(bars), so the old
        # form was O(bars^2)-O(bars^3) overall and hung outright - a real
        # 14.3k-bar WINV26 1min backtest sat on a single
        # HullMovingAverage(20) combination for 26+ minutes without
        # finishing, while every other strategy in the same batch took
        # 5-70 seconds. Same bug class as _macd_lines/_trix.
        wma_half = self._get_persistent_ma_level(close, "close", half, 3)
        wma_full = self._get_persistent_ma_level(close, "close", period, 3)
        if wma_half.bar_count == 0 or wma_full.bar_count == 0:
            return Decimal("0")
        raw = self._persistent_bar_series(
            f"__hull_raw_{period}__",
            lambda: Decimal("2") * wma_half.get(0) - wma_full.get(0),
        )
        return self._weighted_ma(raw, sqrt_p)

    def _parabolic_sar(self, fator: Decimal, limite: Decimal) -> Decimal:
        """ParabolicSAR(Fator, Limite) - manual NTSL (Nelogica) 19.92.

        Standard Wilder SAR. Despite carrying state (trend/EP/AF) across
        bars, the whole recursion is a pure function of the High/Low
        history and the two fixed parameters - no external state, no
        user interaction - so it is fully re-derivable by walking the
        history oldest-to-newest on every call, same as every other
        indicator in this file. No new persistent-state mechanism needed.
        """
        high_s = self.runtime._get_series("high")
        low_s = self.runtime._get_series("low")
        n = high_s.bar_count
        if n == 0:
            return Decimal("0")
        if n == 1:
            return low_s.get(0)
        highs = [high_s.get(i) for i in range(n - 1, -1, -1)]
        lows = [low_s.get(i) for i in range(n - 1, -1, -1)]

        is_long = highs[1] >= highs[0]
        if is_long:
            sar = lows[0]
            ep = highs[1]
        else:
            sar = highs[0]
            ep = lows[1]
        af = fator

        for i in range(2, n):
            prev_sar = sar
            sar = prev_sar + af * (ep - prev_sar)
            if is_long:
                sar = min(sar, lows[i - 1], lows[i - 2])
                if lows[i] <= sar:
                    is_long = False
                    sar = ep
                    ep = lows[i]
                    af = fator
                elif highs[i] > ep:
                    ep = highs[i]
                    af = min(af + fator, limite)
            else:
                sar = max(sar, highs[i - 1], highs[i - 2])
                if highs[i] >= sar:
                    is_long = True
                    sar = ep
                    ep = highs[i]
                    af = fator
                elif lows[i] < ep:
                    ep = lows[i]
                    af = min(af + fator, limite)
        return sar

    def _heikin_ashi_series(self) -> Dict[str, SeriesBuffer]:
        """Standard recursive Heikin-Ashi OHLC, oldest-to-newest, derived
        purely from the real O/H/L/C history (same "no external state"
        reasoning as _parabolic_sar).

        HA_Close = (O+H+L+C)/4
        HA_Open  = (prevHA_Open + prevHA_Close)/2  (seeded as (O+C)/2)
        HA_High  = max(H, HA_Open, HA_Close)
        HA_Low   = min(L, HA_Open, HA_Close)
        """
        open_s = self.runtime._get_series("open")
        high_s = self.runtime._get_series("high")
        low_s = self.runtime._get_series("low")
        close_s = self.runtime._get_series("close")
        n = open_s.bar_count
        ha_open, ha_high, ha_low, ha_close = [], [], [], []
        prev_open = prev_close = None
        for i in range(n - 1, -1, -1):
            o = open_s.get(i)
            h = high_s.get(i)
            l = low_s.get(i)
            c = close_s.get(i)
            hc = (o + h + l + c) / Decimal("4")
            ho = (o + c) / Decimal("2") if prev_open is None else (prev_open + prev_close) / Decimal("2")
            hh = max(h, ho, hc)
            hl = min(l, ho, hc)
            ha_open.append(ho)
            ha_high.append(hh)
            ha_low.append(hl)
            ha_close.append(hc)
            prev_open, prev_close = ho, hc
        return {
            "open": SeriesBuffer(name="_e_ha_open", values=ha_open),
            "high": SeriesBuffer(name="_e_ha_high", values=ha_high),
            "low": SeriesBuffer(name="_e_ha_low", values=ha_low),
            "close": SeriesBuffer(name="_e_ha_close", values=ha_close),
        }

    def _heikin_ashi(self, linha: int = 1) -> Decimal:
        """HeikinAshi(Periodo, Tipo[, Linha]) - manual NTSL (Nelogica)
        19.58. Linha: 0=Abertura,1=Fechamento,2=Maxima,3=Minima.

        ASSUMPTION FLAGGED: the manual documents Periodo/Tipo with the
        same Aritmetica/Exponencial/Wilder/Ponderada convention used
        elsewhere, but standard Heikin-Ashi has no period/smoothing-type
        parameter in its own definition, and the manual gives no worked
        numeric example to disambiguate what they modify. Implemented
        here as the textbook recursive Heikin-Ashi with Periodo/Tipo
        accepted but unused - marked (partial) in the compatibility
        table rather than claimed as a confirmed match.
        """
        ha = self._heikin_ashi_series()
        key = {0: "open", 1: "close", 2: "high", 3: "low"}.get(linha, "close")
        series = ha[key]
        if series.bar_count == 0:
            return Decimal("0")
        return series.get(0)

    # --- Candlestick pattern geometry helpers (shared by all C_* patterns) ---

    def _o(self, offset: int) -> Decimal:
        return self.runtime._get_series("open").get(offset)

    def _h(self, offset: int) -> Decimal:
        return self.runtime._get_series("high").get(offset)

    def _l(self, offset: int) -> Decimal:
        return self.runtime._get_series("low").get(offset)

    def _c(self, offset: int) -> Decimal:
        return self.runtime._get_series("close").get(offset)

    def _body_at(self, offset: int) -> Decimal:
        return abs(self._c(offset) - self._o(offset))

    def _is_bullish_at(self, offset: int) -> bool:
        return self._c(offset) > self._o(offset)

    def _is_bearish_at(self, offset: int) -> bool:
        return self._c(offset) < self._o(offset)

    def _is_doji_at(self, offset: int, percentual) -> bool:
        rng = self._h(offset) - self._l(offset)
        if rng == 0:
            return False
        threshold = (self._to_decimal(percentual) / Decimal("100")) * rng
        return self._body_at(offset) <= threshold

    def _assign_var(self, var_ref, value: bool) -> None:
        """Write a candlestick pattern flag back into the caller's
        Integer[var] argument, via the same RuntimeEnvironment.assign()
        an ordinary ":=" statement uses - no new write path."""
        if isinstance(var_ref, _VarRef):
            self.runtime.env.assign(var_ref.name, Decimal("1") if value else Decimal("0"))

    def _c_doji(self, percentual) -> Decimal:
        """C_Doji(Percentual) - manual NTSL (Nelogica) 16.3."""
        return Decimal("1") if self._is_doji_at(0, percentual) else Decimal("0")

    def _c_shooting_star(self, length: int, factor) -> Decimal:
        """C_ShootingStar(Length, Factor) - manual NTSL (Nelogica) 16.8.
        Small body near the low of the range, long upper shadow."""
        body = self._body_at(0)
        upper_shadow = self._h(0) - max(self._o(0), self._c(0))
        lower_shadow = min(self._o(0), self._c(0)) - self._l(0)
        if body == 0:
            return Decimal("0")
        factor_d = self._to_decimal(factor)
        is_shape = upper_shadow >= factor_d * body and lower_shadow <= body
        return Decimal("1") if is_shape else Decimal("0")

    def _c_hammer_hangingman(self, length: int, factor, out_hammer, out_hanging) -> Decimal:
        """C_Hammer_HangingMan(Length, Factor, oHammer, oHangingMan) -
        manual NTSL (Nelogica) 16.4. Same shape as ShootingStar but
        inverted (small body near the HIGH, long LOWER shadow); Hammer
        in a downtrend (bullish reversal) vs HangingMan in an uptrend
        (bearish reversal), trend judged by Close now vs Close[Length]."""
        body = self._body_at(0)
        upper_shadow = self._h(0) - max(self._o(0), self._c(0))
        lower_shadow = min(self._o(0), self._c(0)) - self._l(0)
        factor_d = self._to_decimal(factor)
        is_shape = body > 0 and lower_shadow >= factor_d * body and upper_shadow <= body
        is_downtrend = self._c(0) < self._c(length)
        is_hammer = is_shape and is_downtrend
        is_hanging = is_shape and not is_downtrend
        self._assign_var(out_hammer, is_hammer)
        self._assign_var(out_hanging, is_hanging)
        return Decimal("1") if (is_hammer or is_hanging) else Decimal("0")

    def _c_bull_bear_engulfing(self, length: int, out_bull, out_bear) -> Decimal:
        """C_BullEng_BearEng(Length, oBullishEngulfing, oBearishEngulfing) -
        manual NTSL (Nelogica) 16.2. Current candle's body completely
        engulfs the prior candle's body, with opposite polarity."""
        bull0 = self._is_bullish_at(0)
        bull1 = self._is_bullish_at(1)
        bearish_prior = not bull1
        bullish_engulf = bull0 and bearish_prior and self._o(0) <= self._c(1) and self._c(0) >= self._o(1)
        bearish_engulf = (not bull0) and bull1 and self._o(0) >= self._c(1) and self._c(0) <= self._o(1)
        self._assign_var(out_bull, bullish_engulf)
        self._assign_var(out_bear, bearish_engulf)
        return Decimal("1") if (bullish_engulf or bearish_engulf) else Decimal("0")

    def _c_morning_evening_star(self, length: int, out_morning, out_evening) -> Decimal:
        """C_MornStar_EveStar(Length, oMorningStar, oEveningStar) -
        manual NTSL (Nelogica) 16.6. 3-bar reversal: long candle, small
        "star" body, long candle closing beyond the first candle's
        midpoint."""
        body2 = self._body_at(2)
        body1 = self._body_at(1)
        mid2 = (self._o(2) + self._c(2)) / Decimal("2")
        bear2 = self._is_bearish_at(2)
        bull2 = self._is_bullish_at(2)
        small_star = body2 > 0 and body1 < body2 * Decimal("0.3")
        morning = bear2 and small_star and self._is_bullish_at(0) and self._c(0) > mid2
        evening = bull2 and small_star and self._is_bearish_at(0) and self._c(0) < mid2
        self._assign_var(out_morning, morning)
        self._assign_var(out_evening, evening)
        return Decimal("1") if (morning or evening) else Decimal("0")

    def _c_morning_evening_doji_star(self, length: int, percentual, out_morning, out_evening) -> Decimal:
        """C_MornDoji_EveDoji(Length, Percentual, oMorningDojiStar,
        oEveningDojiStar) - manual NTSL (Nelogica) 16.5. Same as
        Morning/Evening Star but the middle bar must be a Doji
        (reuses _is_doji_at) rather than merely "small"."""
        mid2 = (self._o(2) + self._c(2)) / Decimal("2")
        bear2 = self._is_bearish_at(2)
        bull2 = self._is_bullish_at(2)
        is_doji1 = self._is_doji_at(1, percentual)
        morning = bear2 and is_doji1 and self._is_bullish_at(0) and self._c(0) > mid2
        evening = bull2 and is_doji1 and self._is_bearish_at(0) and self._c(0) < mid2
        self._assign_var(out_morning, morning)
        self._assign_var(out_evening, evening)
        return Decimal("1") if (morning or evening) else Decimal("0")

    def _c_piercing_darkcloud(self, length: int, out_piercing, out_darkcloud) -> Decimal:
        """C_PierceLine_DkCloud(Length, oPiercingLine, oDarkCloud) -
        manual NTSL (Nelogica) 16.7. 2-bar reversal: gaps past the
        prior extreme, closes back beyond the prior body's midpoint."""
        bear1 = self._is_bearish_at(1)
        bull1 = self._is_bullish_at(1)
        mid1 = (self._o(1) + self._c(1)) / Decimal("2")
        piercing = bear1 and self._o(0) < self._l(1) and mid1 < self._c(0) < self._o(1)
        darkcloud = bull1 and self._o(0) > self._h(1) and self._o(1) < self._c(0) < mid1
        self._assign_var(out_piercing, piercing)
        self._assign_var(out_darkcloud, darkcloud)
        return Decimal("1") if (piercing or darkcloud) else Decimal("0")

    def _c_3soldiers_3crows(self, length: int, factor, out_soldiers, out_crows) -> Decimal:
        """C_3WhSolds_3BlkCrows(Length, Factor, o3WhiteSoldiers,
        o3BlackCrows) - manual NTSL (Nelogica) 16.1. Three consecutive
        same-direction candles with monotonically progressing closes."""
        bulls = [self._is_bullish_at(i) for i in range(3)]
        bears = [self._is_bearish_at(i) for i in range(3)]
        closes = [self._c(i) for i in range(3)]
        rising = closes[0] > closes[1] > closes[2]
        falling = closes[0] < closes[1] < closes[2]
        three_white = all(bulls) and rising
        three_black = all(bears) and falling
        self._assign_var(out_soldiers, three_white)
        self._assign_var(out_crows, three_black)
        return Decimal("1") if (three_white or three_black) else Decimal("0")

    def _momentum(self, period: int, media: int, tipo: int) -> Decimal:
        """Momentum(Periodo, Media, Tipo) - manual NTSL (Nelogica) 19.77.
        Raw momentum (Close - Close[Periodo]) smoothed via _ma_by_type."""
        close = self.runtime._get_series("close")
        n = close.bar_count
        if period <= 0 or n <= period:
            return Decimal("0")
        values = [close.get(i) - close.get(i + period) for i in range(n - 1 - period, -1, -1)]
        if not values:
            return Decimal("0")
        ephemeral = SeriesBuffer(name="_ephemeral_mom", values=values)
        return self._ma_by_type(ephemeral, media, tipo)

    def _roc_indicator(self, period: int, media: int, tipo: int) -> Decimal:
        """ROC(Periodo, Media, Tipo) - manual NTSL (Nelogica) 19.102.
        Raw percent rate-of-change smoothed via _ma_by_type."""
        close = self.runtime._get_series("close")
        n = close.bar_count
        if period <= 0 or n <= period:
            return Decimal("0")
        values = []
        for i in range(n - 1 - period, -1, -1):
            base = close.get(i + period)
            cur = close.get(i)
            values.append((cur - base) / base * Decimal("100") if base != 0 else Decimal("0"))
        if not values:
            return Decimal("0")
        ephemeral = SeriesBuffer(name="_ephemeral_roc", values=values)
        return self._ma_by_type(ephemeral, media, tipo)

    def _arms_ease_of_mov(self, media: int, tipo: int) -> Decimal:
        """ArmsEaseOfMov(Media,Tipo) - manual NTSL (Nelogica) 19.12.
        Raw EMV = DistanceMoved*(High-Low)/Volume, smoothed via
        _ma_by_type (same ephemeral-series pattern as Momentum/ROC)."""
        high = self.runtime._get_series("high")
        low = self.runtime._get_series("low")
        volume = self.runtime._get_series("volume")
        n = high.bar_count
        if n < 2:
            return Decimal("0")
        values = []
        for i in range(n - 2, -1, -1):
            mid_now = (high.get(i) + low.get(i)) / Decimal("2")
            mid_prev = (high.get(i + 1) + low.get(i + 1)) / Decimal("2")
            distance = mid_now - mid_prev
            vol = volume.get(i)
            values.append(distance * (high.get(i) - low.get(i)) / vol if vol != 0 else Decimal("0"))
        if not values:
            return Decimal("0")
        ephemeral = SeriesBuffer(name="_ephemeral_emv", values=values)
        return self._ma_by_type(ephemeral, media, tipo)

    def _balance_of_power(self, media: int, tipo: int) -> Decimal:
        """BalanceOfPower(Media,Tipo) - manual NTSL (Nelogica) 19.26.
        Raw BOP = (Close-Open)/(High-Low), smoothed via _ma_by_type."""
        open_s = self.runtime._get_series("open")
        high = self.runtime._get_series("high")
        low = self.runtime._get_series("low")
        close = self.runtime._get_series("close")
        n = close.bar_count
        if n == 0:
            return Decimal("0")
        values = []
        for i in range(n - 1, -1, -1):
            rng = high.get(i) - low.get(i)
            values.append((close.get(i) - open_s.get(i)) / rng if rng != 0 else Decimal("0"))
        ephemeral = SeriesBuffer(name="_ephemeral_bop", values=values)
        return self._ma_by_type(ephemeral, media, tipo)

    def _force_index(self, period: int, tipo: int) -> Decimal:
        """ForceIndex(Periodo,Tipo) - manual NTSL (Nelogica) 19.52.
        Raw Force = (Close-Close[1])*Volume, smoothed via _ma_by_type."""
        close = self.runtime._get_series("close")
        volume = self.runtime._get_series("volume")
        n = close.bar_count
        if n < 2:
            return Decimal("0")
        values = [
            (close.get(i) - close.get(i + 1)) * volume.get(i)
            for i in range(n - 2, -1, -1)
        ]
        ephemeral = SeriesBuffer(name="_ephemeral_force", values=values)
        return self._ma_by_type(ephemeral, period, tipo)

    def _elder_power(self, periodo: int, tipo_media: int, periodo_media: int, use_high: bool) -> Decimal:
        """BearPower/BullPower(Periodo,TipoMedia,PeriodoMedia) - docs/
        ntsl/manual NTSL (Nelogica) 19.27/19.31. Classic Elder Ray: High/Low
        minus a Tipo-selected moving average of Close over `Periodo`.
        The manual's own worked example passes PeriodoMedia=0, for which
        a moving average is undefined - interpreted as "no extra
        smoothing" (PeriodoMedia<=0 returns the raw Power line;
        PeriodoMedia>0 applies one more _ma_by_type pass on top) since
        no numeric example disambiguates further - documented assumption,
        same as AroonLin/MomentumStochastic in earlier rounds."""
        close = self.runtime._get_series("close")
        n = close.bar_count
        if periodo <= 0 or n < periodo:
            return Decimal("0")
        side = self.runtime._get_series("high" if use_high else "low")
        raw_values = []
        for offset in range(n - periodo, -1, -1):
            avail = n - offset
            sub_vals = [close.get(offset + k) for k in range(avail - 1, -1, -1)]
            sub = SeriesBuffer(name="_e_sub", values=sub_vals)
            ma = self._ma_by_type(sub, periodo, tipo_media)
            raw_values.append(side.get(offset) - ma)
        if not raw_values:
            return Decimal("0")
        if periodo_media <= 0:
            return raw_values[-1]
        ephemeral = SeriesBuffer(name="_ephemeral_power", values=raw_values)
        return self._ma_by_type(ephemeral, periodo_media, tipo_media)

    def _money_flow_multiplier_at(self, offset: int) -> Decimal:
        """((Close-Low)-(High-Close))/(High-Low) at a given bar offset -
        shared by AccuDistr (running total, see _update_cumulative_
        indicators) and ChaikinMoneyFlow (windowed average below)."""
        high = self.runtime._get_series("high").get(offset)
        low = self.runtime._get_series("low").get(offset)
        close = self.runtime._get_series("close").get(offset)
        rng = high - low
        if rng == 0:
            return Decimal("0")
        return ((close - low) - (high - close)) / rng

    def _chaikin_money_flow(self, period: int) -> Decimal:
        """ChaikinMoneyFlow(Periodo) - manual NTSL (Nelogica) 19.33
        (the manual's own syntax line is a copy-paste typo naming CCI;
        the description and worked example are unambiguously Chaikin
        Money Flow). Sum(MFM*Volume,Periodo)/Sum(Volume,Periodo)."""
        volume = self.runtime._get_series("volume")
        n = volume.bar_count
        if period <= 0 or n < period:
            return Decimal("0")
        mfv_sum = Decimal("0")
        vol_sum = Decimal("0")
        for i in range(period):
            mfv_sum += self._money_flow_multiplier_at(i) * volume.get(i)
            vol_sum += volume.get(i)
        return mfv_sum / vol_sum if vol_sum != 0 else Decimal("0")

    def _chaikin_osc(self, media_longa: int, media_curta: int) -> Decimal:
        """ChaikinOsc(MediaLonga,MediaCurta) - manual NTSL (Nelogica)
        19.34. MACD-style: EMA(ADLine,MediaCurta)-EMA(ADLine,MediaLonga),
        reusing AccuDistr's own running total (__accudistr__, pushed once
        per bar by _update_cumulative_indicators) as the AD line."""
        ad_line = self.runtime._get_series("__accudistr__")
        if ad_line.bar_count == 0:
            return Decimal("0")
        return self._ema(ad_line, media_curta) - self._ema(ad_line, media_longa)

    def _stoch_k_at(self, period: int, offset: int) -> Decimal:
        """Raw stochastic %K as of `offset` bars ago."""
        high_series = self.runtime._get_series("high")
        low_series = self.runtime._get_series("low")
        close_series = self.runtime._get_series("close")
        highest = Decimal("-Infinity")
        lowest = Decimal("Infinity")
        for k in range(period):
            h = high_series.get(offset + k)
            l = low_series.get(offset + k)
            if h > highest:
                highest = h
            if l < lowest:
                lowest = l
        rng = highest - lowest
        if rng == 0:
            return Decimal("50")
        return (close_series.get(offset) - lowest) / rng * Decimal("100")

    def _stoch_k_series_at(self, period: int, base_offset: int, count: int) -> SeriesBuffer:
        n = self.runtime.bar_count
        count = max(0, min(count, n - base_offset))
        values = [self._stoch_k_at(period, base_offset + o) for o in range(count - 1, -1, -1)]
        return SeriesBuffer(name="_ephemeral_stochk", values=values)

    def _fast_k(self, period: int) -> Decimal:
        return self._stoch_k_at(period, 0)

    def _fast_d(self, period: int) -> Decimal:
        series = self._stoch_k_series_at(period, 0, 3)
        return self._sma(series, series.bar_count) if series.bar_count else Decimal("50")

    def _slow_k(self, period: int) -> Decimal:
        return self._fast_d(period)

    def _slow_stochastic(self, periodo: int, periodo_media: int, tipo_media: int) -> Decimal:
        """SlowStochastic(Periodo, PeriodoMedia, TipoMedia) -
        manual NTSL (Nelogica) 19.118: raw %K over `periodo` bars, smoothed by
        `tipo_media` (0=Aritmetica,1=Exponencial,2=Wilder,3=Ponderada)
        over `periodo_media` bars - a DIFFERENT function from SlowK
        (21.37's fixed 3-bar simple average), not an alias for it. See
        the dispatcher's own note on why this exists separately."""
        if periodo_media <= 0:
            return Decimal("50")
        k_series = self._stoch_k_series_at(periodo, 0, periodo_media)
        return self._ma_by_type(k_series, periodo_media, tipo_media) if k_series.bar_count else Decimal("50")

    def _slow_d(self, period: int) -> Decimal:
        n = self.runtime.bar_count
        count = min(3, n)
        if count == 0:
            return Decimal("50")
        values = []
        for offset in range(count - 1, -1, -1):
            k_series = self._stoch_k_series_at(period, offset, 3)
            values.append(self._sma(k_series, k_series.bar_count) if k_series.bar_count else Decimal("50"))
        ephemeral = SeriesBuffer(name="_ephemeral_slowd", values=values)
        return self._sma(ephemeral, ephemeral.bar_count)

    def _rsi_series(self, series: SeriesBuffer, rsi_period: int, rsi_type: int, count: int) -> SeriesBuffer:
        """Build a series of the last `count` RSI values (oldest first),
        each computed by _rsi over its own truncated history ending at
        that point. Shared by RsiStochastic (19.108) and DTOscillator
        (19.39), which apply the Stochastic formula to RSI's own output
        rather than to price - same "MA of a derived series" pattern as
        _ma_series_by_type (TRIX/Hull)."""
        n = series.bar_count
        count = max(0, min(count, n))
        values = []
        for offset in range(count - 1, -1, -1):
            avail = n - offset
            if avail < rsi_period + 1:
                continue
            sub_vals = [series.get(offset + k) for k in range(avail - 1, -1, -1)]
            sub = SeriesBuffer(name="_e_sub", values=sub_vals)
            values.append(self._rsi(sub, rsi_period, rsi_type))
        return SeriesBuffer(name="_e_rsi_series", values=values)

    def _rsi_stochastic(self, period: int) -> Decimal:
        """RsiStochastic(Periodo) - manual NTSL (Nelogica) 19.108.
        Stochastic formula applied to RSI's own output instead of price.
        Manual explicitly says the range is 0..1 (not 0..100 like a
        price Stochastic)."""
        if period <= 0:
            return Decimal("0")
        close = self.runtime._get_series("close")
        rsi_series = self._rsi_series(close, period, 0, close.bar_count)
        n = rsi_series.bar_count
        if n < period:
            return Decimal("0")
        highest = self._highest(rsi_series, period)
        lowest = self._lowest(rsi_series, period)
        rng = highest - lowest
        if rng == 0:
            return Decimal("0")
        return (rsi_series.get(0) - lowest) / rng

    def _momentum_stochastic(self, period: int) -> Decimal:
        """MomentumStochastic(Periodo) - manual NTSL (Nelogica) 19.78:
        "relaciona o fechamento atual com o ponto medio da diferenca
        entre a minima e a maxima do periodo" - Close's position
        relative to the MIDPOINT of the High/Low range (not the low
        edge like FastK), scaled to +-100."""
        if period <= 0:
            return Decimal("0")
        high = self.runtime._get_series("high")
        low = self.runtime._get_series("low")
        close = self.runtime._get_series("close")
        highest = self._highest(high, period)
        lowest = self._lowest(low, period)
        half_range = (highest - lowest) / Decimal("2")
        if half_range == 0:
            return Decimal("0")
        midpoint = lowest + half_range
        return (close.get(0) - midpoint) / half_range * Decimal("100")

    def _dt_oscillator_lines(
        self, periodo_estocastico: int, periodo_sk: int, tipo_sk: int,
        periodo_sd: int, tipo_sd: int,
    ) -> tuple:
        """DTOscillator(...) - manual NTSL (Nelogica) 19.39: "versao
        suavizada do IFR Estocastico" (smoothed RSI Stochastic), two
        lines from double-smoothing RsiStochastic's output - reuses
        _rsi_series (RsiStochastic's own base infra) plus
        _ma_series_by_type (TRIX/Hull's double-smoothing pattern)."""
        close = self.runtime._get_series("close")
        rsi_series = self._rsi_series(close, periodo_estocastico, 0, close.bar_count)
        n = rsi_series.bar_count
        stoch_vals = []
        for offset in range(n - 1, -1, -1):
            avail = n - offset
            if avail < periodo_estocastico:
                continue
            window = [rsi_series.get(offset + k) for k in range(min(periodo_estocastico, avail))]
            hi, lo = max(window), min(window)
            rng = hi - lo
            stoch_vals.append((rsi_series.get(offset) - lo) / rng if rng != 0 else Decimal("0"))
        if not stoch_vals:
            return Decimal("0"), Decimal("0")
        rsi_stoch_series = SeriesBuffer(name="_e_rsistoch", values=stoch_vals)
        sk_series = self._ma_series_by_type(rsi_stoch_series, periodo_sk, tipo_sk, rsi_stoch_series.bar_count)
        if sk_series.bar_count == 0:
            return Decimal("0"), Decimal("0")
        line1 = sk_series.get(0)
        line2 = self._ma_by_type(sk_series, periodo_sd, tipo_sd) if sk_series.bar_count >= periodo_sd else line1
        return line1, line2

    def _donchian_lines(self, periodo: int) -> tuple:
        """DonchianCh(Periodo) - manual NTSL (Nelogica) 19.45. Returns
        (Media, Superior, Inferior)."""
        high = self.runtime._get_series("high")
        low = self.runtime._get_series("low")
        upper = self._highest(high, periodo)
        lower = self._lowest(low, periodo)
        return (upper + lower) / Decimal("2"), upper, lower

    def _envelope_lines(self, desvio: Decimal, periodo_media: int, tipo: int) -> tuple:
        """Envelope(Desvio,PeriodoMedia,Tipo) - manual NTSL (Nelogica)
        19.46. Returns (Ponto medio, Superior, Inferior): a Tipo-selected
        moving average (_ma_by_type) +/- Desvio percent."""
        close = self.runtime._get_series("close")
        mid = self._ma_by_type(close, periodo_media, tipo)
        pct = desvio / Decimal("100")
        return mid, mid * (Decimal("1") + pct), mid * (Decimal("1") - pct)

    def _keltner_lines(self, desvio: Decimal, periodo: int, tipo: int) -> tuple:
        """KeltnerCH(Desvio,Periodo,Tipo) - manual NTSL (Nelogica)
        19.67. Returns (Superior, Inferior): a Tipo-selected moving
        average of Close +/- Desvio * AvgTrueRange (reusing
        _avg_true_range with the same Tipo - the manual gives only one
        Tipo parameter, shared here between the MA and the band width)."""
        close = self.runtime._get_series("close")
        mid = self._ma_by_type(close, periodo, tipo)
        band = desvio * self._avg_true_range(periodo, tipo)
        return mid + band, mid - band

    def _ichimoku_lines(self, tenkan_period: int, kijun_period: int, senkou_b_period: int) -> tuple:
        """IchimokuCloud(Tenkan,Kijun,SenkouSpanB) - 
        manual NTSL (Nelogica) 19.64. Returns (Tenkan-Sen, Kijun-Sen, Chikou
        Span, Senkou Span A, Senkou Span B), all computed AT THE CURRENT
        BAR. The manual's forward/backward chart displacement (Chikou
        plotted `Kijun` bars in the past, Senkou A/B plotted `Kijun`
        bars into the future) is a charting concern this headless
        bar-by-bar engine has no equivalent for (same simplification
        already applied to Plot/PaintBar/SetPlotColor) - it does not
        change any of the underlying value computations."""
        high = self.runtime._get_series("high")
        low = self.runtime._get_series("low")
        close = self.runtime._get_series("close")
        tenkan_sen = (self._highest(high, tenkan_period) + self._lowest(low, tenkan_period)) / Decimal("2")
        kijun_sen = (self._highest(high, kijun_period) + self._lowest(low, kijun_period)) / Decimal("2")
        chikou_span = close.get(0)
        senkou_a = (tenkan_sen + kijun_sen) / Decimal("2")
        senkou_b = (self._highest(high, senkou_b_period) + self._lowest(low, senkou_b_period)) / Decimal("2")
        return tenkan_sen, kijun_sen, chikou_span, senkou_a, senkou_b

    def _cci(self, period: int) -> Decimal:
        """Commodity Channel Index - manual NTSL (Nelogica) 19.32."""
        n = self.runtime.bar_count
        if period <= 0 or n < period:
            return Decimal("0")
        tp_values = [self._typical_price_at(i) for i in range(period - 1, -1, -1)]
        ephemeral = SeriesBuffer(name="_ephemeral_tp", values=tp_values)
        sma_tp = self._sma(ephemeral, period)
        mean_dev = sum(abs(v - sma_tp) for v in tp_values) / Decimal(period)
        if mean_dev == 0:
            return Decimal("0")
        current_tp = tp_values[-1]
        return (current_tp - sma_tp) / (Decimal("0.015") * mean_dev)

    def _williams_r(self, period: int) -> Decimal:
        """Williams %R - manual NTSL (Nelogica) 19.156."""
        high_series = self.runtime._get_series("high")
        low_series = self.runtime._get_series("low")
        close_series = self.runtime._get_series("close")
        highest = self._highest(high_series, period)
        lowest = self._lowest(low_series, period)
        rng = highest - lowest
        if rng == 0:
            return Decimal("-50")
        return (highest - close_series.get(0)) / rng * Decimal("-100")

    def _price_osc(self, media1: int, tipo1: int, media2: int, tipo2: int) -> Decimal:
        """PriceOsc(Media1,TipoMedia1,Media2,TipoMedia2) - 
        manual NTSL (Nelogica) 19.97. Difference between two independently
        Tipo-selected moving averages of Close - a DIFFERENT indicator
        from PriceOscillator (19.98/24.12) despite the similar name (that
        one takes an explicit Serie argument and a fixed EMA-percentage
        formula, this one takes only Close and lets each side pick its
        own Tipo)."""
        close = self.runtime._get_series("close")
        return self._ma_by_type(close, media1, tipo1) - self._ma_by_type(close, media2, tipo2)

    def _price_oscillator(self, series: SeriesBuffer, rapido: int, lento: int) -> Decimal:
        """PriceOscillator(SerieDados,ComprimentoRapido,ComprimentoLento)
        - manual NTSL (Nelogica) 19.98/24.12. Classic percentage price
        oscillator: 100*(EMA_fast-EMA_slow)/EMA_slow (the manual's own
        text says "duas medias moveis EXPONENCIAIS", no Tipo parameter is
        exposed so EMA is the only option)."""
        ema_fast = self._ema(series, rapido)
        ema_slow = self._ema(series, lento)
        if ema_slow == 0:
            return Decimal("0")
        return (ema_fast - ema_slow) / ema_slow * Decimal("100")

    def _ultimate_oscillator(self, short: int, mid: int, long: int) -> Decimal:
        """UltimateOscillator(ShortLength,MiddLength,LongLength) - docs/
        ntsl/manual NTSL (Nelogica) 21.41. Larry Williams' Ultimate Oscillator:
        100*(4*Avg_short + 2*Avg_mid + Avg_long)/7, Avg_n =
        Sum(BuyingPressure,n)/Sum(TrueRange,n). The manual doesn't
        restate the 4:2:1 weighting (that's inherent to the published
        formula regardless of which periods are chosen, not tied to the
        classic 7/14/28 default)."""
        close = self.runtime._get_series("close")
        low = self.runtime._get_series("low")
        n = close.bar_count
        if n < 2:
            return Decimal("0")

        def avg(period: int) -> Decimal:
            period = min(period, n - 1)
            if period <= 0:
                return Decimal("0")
            bp_sum = Decimal("0")
            tr_sum = Decimal("0")
            for i in range(period):
                prev_close = close.get(i + 1)
                bp = close.get(i) - min(low.get(i), prev_close)
                bp_sum += bp
                tr_sum += self.runtime._true_range(i)
            return bp_sum / tr_sum if tr_sum != 0 else Decimal("0")

        avg_short, avg_mid, avg_long = avg(short), avg(mid), avg(long)
        return Decimal("100") * (Decimal("4") * avg_short + Decimal("2") * avg_mid + avg_long) / Decimal("7")

    def _volatility(self, period: int) -> Decimal:
        """Volatility(Period) - manual NTSL (Nelogica) 21.42. Annualized
        historical volatility: stdev of daily percent returns * sqrt(252)
        * 100 - standard textbook definition, no worked example in the
        manual to confirm the exact annualization convention."""
        close = self.runtime._get_series("close")
        n = close.bar_count
        if period <= 0 or n <= period:
            return Decimal("0")
        returns = []
        for i in range(period):
            prev = close.get(i + 1)
            if prev != 0:
                returns.append((close.get(i) - prev) / prev)
        if len(returns) < 2:
            return Decimal("0")
        mean = sum(returns, Decimal("0")) / Decimal(len(returns))
        variance = sum(((r - mean) * (r - mean) for r in returns), Decimal("0")) / Decimal(len(returns) - 1)
        import math
        return Decimal(str(math.sqrt(float(variance)) * math.sqrt(252) * 100))

    def _hist_volatility(self, media: int, tipo: int) -> Decimal:
        """HistVolatility(Media,Tipo) - manual NTSL (Nelogica) 19.62:
        "Historical Volatility Index" from Don Fishback's book, described
        as producing values between 0 and 1. Implemented as a Tipo-
        smoothed annualized historical volatility (_volatility),
        normalized against its own Highest/Lowest over the same window
        to squeeze into [0,1] - the specific published Fishback formula
        wasn't available to verify against, so this is a best-effort,
        documented reconstruction, not a confirmed match."""
        n = self.runtime.bar_count
        if media <= 1 or n < media + 1:
            return Decimal("0")
        # Build a short history of raw volatility values to normalize against.
        count = min(media, max(1, n - media))
        raw_values = []
        for offset in range(count - 1, -1, -1):
            close = self.runtime._get_series("close")
            avail = close.bar_count - offset
            if avail <= media:
                continue
            sub_vals = [close.get(offset + k) for k in range(avail - 1, -1, -1)]
            sub = SeriesBuffer(name="_e_sub", values=sub_vals)
            raw_values.append(self._historical_vol_of(sub, media))
        if not raw_values:
            return Decimal("0")
        ephemeral = SeriesBuffer(name="_e_histvol", values=raw_values)
        smoothed = self._ma_by_type(ephemeral, min(media, ephemeral.bar_count), tipo)
        hi = self._highest(ephemeral, ephemeral.bar_count)
        lo = self._lowest(ephemeral, ephemeral.bar_count)
        rng = hi - lo
        return (smoothed - lo) / rng if rng != 0 else Decimal("0")

    def _historical_vol_of(self, series: SeriesBuffer, period: int) -> Decimal:
        """Raw annualized stdev-of-returns volatility for an arbitrary
        series (shared building block for _hist_volatility)."""
        n = series.bar_count
        if period <= 0 or n <= period:
            return Decimal("0")
        returns = []
        for i in range(period):
            prev = series.get(i + 1)
            if prev != 0:
                returns.append((series.get(i) - prev) / prev)
        if len(returns) < 2:
            return Decimal("0")
        mean = sum(returns, Decimal("0")) / Decimal(len(returns))
        variance = sum(((r - mean) * (r - mean) for r in returns), Decimal("0")) / Decimal(len(returns) - 1)
        import math
        return Decimal(str(math.sqrt(float(variance)) * math.sqrt(252)))

    def _volume_osc(self, fast: int, slow: int) -> Decimal:
        """VolumeOsc(FastLength,SlowLength) - manual NTSL (Nelogica)
        21.43. SMA(Volume,Fast) - SMA(Volume,Slow) (no Tipo parameter
        documented - Aritmetica is the only option)."""
        volume = self.runtime._get_series("volume")
        return self._sma(volume, fast) - self._sma(volume, slow)

    def _volume_roc(self, length: int) -> Decimal:
        """VolumeROC(Length) - manual NTSL (Nelogica) 21.44."""
        volume = self.runtime._get_series("volume")
        if length <= 0 or volume.bar_count <= length:
            return Decimal("0")
        base = volume.get(length)
        if base == 0:
            return Decimal("0")
        return (volume.get(0) - base) / base * Decimal("100")

    def _stop_atr(self, desvio: Decimal, period: int, tipo: int, dado: int) -> Decimal:
        """StopATR(Desvio,Periodo,Tipo,[Dado]) - manual NTSL (Nelogica)
        19.121. Dado=0 (default): the trailing stop level itself
        (Tipo-selected MA of Close minus Desvio*AvgTrueRange, same
        "channel" pattern as KeltnerCH). Dado=1: a 0/1 flag for whether
        Close is currently above (1) or below (0) that level - the
        manual's own wording ("ATR+"/"ATR-") is vague enough that this is
        a documented best-effort interpretation, not a confirmed match."""
        close = self.runtime._get_series("close")
        mid = self._ma_by_type(close, period, tipo)
        stop_level = mid - desvio * self._avg_true_range(period, tipo)
        if dado == 1:
            return Decimal("1") if self.runtime._current_close > stop_level else Decimal("0")
        return stop_level

    def _didi_index(
        self, periodo_r: int, tipo_r: int, periodo_1: int, tipo_1: int,
        periodo_2: int, tipo_2: int,
    ) -> tuple:
        """DiDiIndex(PeriodoMediaR,TipoR,PeriodoMedia1,Tipo1,PeriodoMedia2,
        Tipo2) - manual NTSL (Nelogica) 19.43. Classic "agulhas" Didi
        Index: a reference MA plus a faster and a slower MA, each read as
        its distance from the reference. No worked numeric example in the
        manual to confirm the exact convention (difference vs percent) -
        implemented as a plain difference, documented assumption."""
        close = self.runtime._get_series("close")
        ma_ref = self._ma_by_type(close, periodo_r, tipo_r)
        ma1 = self._ma_by_type(close, periodo_1, tipo_1)
        ma2 = self._ma_by_type(close, periodo_2, tipo_2)
        return ma1 - ma_ref, ma2 - ma_ref

    def _money_flow_index(self, period: int) -> Decimal:
        """MoneyFlowIndex(Periodo) - manual NTSL (Nelogica) 19.80. NOT the
        same indicator as the parameterless MFI() (Market Facilitation
        Index, section 19.71) - both exist in the manual under similar
        names but are mathematically unrelated."""
        n = self.runtime.bar_count
        if period <= 0 or n < period + 1:
            return Decimal("50")
        pos_flow = Decimal("0")
        neg_flow = Decimal("0")
        volume_series = self.runtime._get_series("volume")
        for i in range(period):
            tp_cur = self._typical_price_at(i)
            tp_prev = self._typical_price_at(i + 1)
            raw_flow = tp_cur * volume_series.get(i)
            if tp_cur > tp_prev:
                pos_flow += raw_flow
            elif tp_cur < tp_prev:
                neg_flow += raw_flow
        if neg_flow == 0:
            return Decimal("100")
        money_ratio = pos_flow / neg_flow
        return Decimal("100") - (Decimal("100") / (Decimal("1") + money_ratio))

    def _today(self) -> Decimal:
        return self._date()

    def _yesterday(self) -> Decimal:
        cc = self.runtime._current_candle
        if cc is None or not hasattr(cc, "timestamp"):
            return Decimal("0")
        import datetime as _dt
        y = cc.timestamp - _dt.timedelta(days=1)
        return Decimal(f"1{y.year % 100:02d}{y.month:02d}{y.day:02d}")

    def _last_calc_date(self) -> Decimal:
        # In a backtest only closed candles are ever seen (see manual 4.4),
        # so the "last completed candle" is always the one being processed.
        return self._date()

    def _last_calc_time(self) -> Decimal:
        return self._current_time()

    def call_line(self, name: str, args: List[RuntimeValue], line: int) -> RuntimeValue:
        """Dispatch a multi-line indicator call and select one output
        line (e.g. MACD(...)|1| -> Histograma). See
        NTSLRuntime._eval_line_index / _MULTI_LINE_FUNCTIONS - the parser
        turns the postfix ``|Linha|`` syntax into a LineIndexExpression,
        which routes here instead of the regular single-value call()."""
        lower = fold_builtin_name(name)
        if lower == "macd":
            media_longa = int(args[0])
            media_curta = int(args[1])
            sinal = int(args[2]) if len(args) > 2 else 9
            macd_line, histogram = self._macd_lines(media_longa, media_curta, sinal)
            return histogram if line == 1 else macd_line
        if lower == "bollingerbands":
            desvio = self._to_decimal(args[0])
            periodo_media = int(args[1])
            tipo = int(args[2]) if len(args) > 2 else 0
            upper, lower_band = self._bollinger_lines(desvio, periodo_media, tipo)
            return lower_band if line == 1 else upper
        if lower == "dipdim":
            periodo = int(args[0])
            di_plus, di_minus = self._directional_indicators(periodo)
            return di_minus if line == 1 else di_plus
        if lower == "donchianch":
            periodo = int(args[0])
            media, superior, inferior = self._donchian_lines(periodo)
            return superior if line == 1 else inferior if line == 2 else media
        if lower == "envelope":
            desvio = self._to_decimal(args[0])
            periodo_media = int(args[1])
            tipo = int(args[2]) if len(args) > 2 else 0
            ponto_medio, superior, inferior = self._envelope_lines(desvio, periodo_media, tipo)
            return superior if line == 1 else inferior if line == 2 else ponto_medio
        if lower == "keltnerch":
            desvio = self._to_decimal(args[0])
            periodo = int(args[1])
            tipo = int(args[2]) if len(args) > 2 else 0
            superior, inferior = self._keltner_lines(desvio, periodo, tipo)
            return inferior if line == 1 else superior
        if lower == "ichimokucloud":
            tenkan = int(args[0])
            kijun = int(args[1])
            senkou_b_period = int(args[2])
            tenkan_sen, kijun_sen, chikou, senkou_a, senkou_b = self._ichimoku_lines(tenkan, kijun, senkou_b_period)
            return [tenkan_sen, kijun_sen, chikou, senkou_a, senkou_b][line] if 0 <= line <= 4 else tenkan_sen
        if lower == "dtoscillator":
            periodo_estocastico = int(args[0])
            periodo_sk = int(args[1])
            tipo_sk = int(args[2])
            periodo_sd = int(args[3])
            tipo_sd = int(args[4])
            line1, line2 = self._dt_oscillator_lines(periodo_estocastico, periodo_sk, tipo_sk, periodo_sd, tipo_sd)
            return line2 if line == 1 else line1
        if lower == "didiindex":
            linha1, linha2 = self._didi_index(
                int(args[0]), int(args[1]), int(args[2]), int(args[3]), int(args[4]), int(args[5]),
            )
            return linha2 if line == 1 else linha1
        if lower == "kvo":
            media_longa = int(args[0])
            media_curta = int(args[1])
            sinal = int(args[2]) if len(args) > 2 else 9
            kvo_line, histogram = self._kvo_lines(media_longa, media_curta, sinal)
            return histogram if line == 1 else kvo_line
        if lower == "pivot":
            normal = bool(args[0])
            tres_linhas = bool(args[1])
            lines = self._pivot_lines(normal, tres_linhas)
            return lines[line] if 0 <= line < len(lines) else lines[0]
        if lower == "autofibonacci":
            periodo = int(args[0])
            niveis = int(args[1])
            return self._auto_fibonacci(periodo, niveis, line)
        if lower == "darvasbox":
            compra, venda = self._darvas_box_lines()
            return venda if line == 1 else compra
        if lower == "linearregressionchannel":
            periodo = int(args[0])
            usar_sup = bool(args[1])
            desvio_sup = self._to_decimal(args[2])
            usar_inf = bool(args[3])
            desvio_inf = self._to_decimal(args[4])
            central, superior, inferior = self._linreg_channel_lines(periodo, usar_sup, desvio_sup, usar_inf, desvio_inf)
            return inferior if line == 2 else superior if line == 1 else central
        if lower == "hiloactivator":
            periodo = int(args[0])
            valor, tendencia = self._hilo_activator_lines(periodo)
            return tendencia if line == 1 else valor
        return self.call(name, args)

    def _macd_lines(self, media_longa: int, media_curta: int, sinal: int) -> tuple:
        """MACD(MediaLonga,MediaCurta,Sinal) - manual NTSL (Nelogica)
        19.70. Always operates on Close (no Serie argument is documented).
        Returns (Linha, Histograma): Linha = EMA(MediaCurta)-EMA(MediaLonga)
        (worked example MACD(26,12,9): MediaLonga=26=slow,
        MediaCurta=12=fast, matching the textbook MACD(12,26,9)), and
        Histograma = Linha - EMA(Linha, Sinal).

        Computes both EMAs directly off the persistent `close` series
        (O(1) per bar via _ema's own incremental cache - see
        _recursive_ma_step) instead of the previous approach, which
        rebuilt a brand-new ephemeral SeriesBuffer and recomputed the
        ENTIRE MACD-line history from scratch on every single call. That
        cost O(bars) per call and MACD(...) is called once per script
        bar, so a real multi-thousand-bar backtest was O(bars^2) to
        O(bars^3) overall and never finished in practice (confirmed: a
        real ~17k-bar 1min WIN backtest calling MACD(26,12,9) once per
        bar did not complete after 10+ minutes; the fix below finishes
        the same backtest in line with every other indicator).

        The signal line reuses the same "push once per bar into a
        persistent named series" pattern __true_range__/__dm_plus__ use
        (see on_bar()) so its own EMA gets the same O(1) fast path,
        keyed by (media_longa, media_curta) since two different MACD(...)
        parameter calls must never share one line's history. This also
        happens to be MORE correct than the old code, not just faster:
        _ema()'s own docstring notes that restarting an EMA recursion
        from a sliding window's oldest bar (what the old sub-array
        approach effectively did at every historical offset) "forgets
        everything older than period bars and never converges to the
        real value" - every EMA here is now continuously carried from
        the true start of history, same as Close's own EMA elsewhere.
        """
        close = self.runtime._get_series("close")
        if media_longa <= 0 or media_curta <= 0 or close.bar_count == 0:
            return Decimal("0"), Decimal("0")

        macd_line = self._ema(close, media_curta) - self._ema(close, media_longa)

        key = f"__macd_line_{media_longa}_{media_curta}__"
        macd_series = self.runtime._get_series(key)
        pushed_bar = self.runtime._macd_line_pushed_bar.get(key, -1)
        if pushed_bar != self.runtime.bar_index:
            macd_series.push(macd_line)
            self.runtime._macd_line_pushed_bar[key] = self.runtime.bar_index

        signal_line = self._ema(macd_series, sinal) if sinal > 0 else macd_line
        return macd_line, macd_line - signal_line

    def _bollinger_lines(self, desvio: Decimal, periodo_media: int, tipo: int) -> tuple:
        """BollingerBands(Desvio,PeriodoMedia,Tipo) - 
        manual NTSL (Nelogica) 19.30. Always operates on Close (no Serie
        argument is documented). Returns (Superior, Inferior): the
        Tipo-selected moving average (reusing _ma_by_type) +/- Desvio
        standard deviations (reusing _stddev)."""
        close = self.runtime._get_series("close")
        middle = self._ma_by_type(close, periodo_media, tipo)
        stddev = self._stddev(close, periodo_media)
        band = desvio * stddev
        return middle + band, middle - band

    def _bollinger_bperc(self, desvio: Decimal, periodo_media: int, tipo: int) -> Decimal:
        """BollingerBPerc(Desvio,PeriodoMedia,Tipo) - 
        manual NTSL (Nelogica) 19.28. %B: Close's position within the bands,
        0 = at the lower band, 1 = at the upper band (reuses
        _bollinger_lines - trivial derivation, no new math)."""
        upper, lower = self._bollinger_lines(desvio, periodo_media, tipo)
        rng = upper - lower
        if rng == 0:
            return Decimal("0")
        return (self.runtime._current_close - lower) / rng

    def _bollinger_bandw(self, desvio: Decimal, periodo_media: int, tipo: int) -> Decimal:
        """BollingerBandW(Desvio,PeriodoMedia,Tipo) - 
        manual NTSL (Nelogica) 19.29. Bandwidth: band width as a percentage of
        the middle band (reuses _bollinger_lines + _ma_by_type)."""
        upper, lower = self._bollinger_lines(desvio, periodo_media, tipo)
        close = self.runtime._get_series("close")
        middle = self._ma_by_type(close, periodo_media, tipo)
        if middle == 0:
            return Decimal("0")
        return (upper - lower) / middle * Decimal("100")

    def _atr(self, period: int) -> Decimal:
        """Average True Range."""
        if period <= 0 or self.runtime.bar_count < period:
            return Decimal("0")
        tr_sum = Decimal("0")
        for i in range(min(period, self.runtime.bar_count)):
            tr = self.runtime._true_range(i)
            tr_sum += tr
        return tr_sum / Decimal(min(period, self.runtime.bar_count))

    def _directional_indicators(self, period: int) -> tuple:
        """DI+/DI- at the current bar - manual NTSL (Nelogica) 19.42
        (DiPDiM), also the base measure ADX (19.2) smooths again.

        Rodada 67: this used to rebuild a FRESH, window-sliced copy of
        the raw +DM/-DM/TR history on every call and Wilder-smooth THAT
        - correct in isolation, but _wilder_ma's O(1)/bar incremental
        cache (recursive_ma_cache) lives on the SeriesBuffer OBJECT
        itself, so a fresh object every call always misses it and falls
        back to a full recompute - one that RESEEDS from whatever
        happens to be the oldest element of that bar's own sliding
        window, not from one continuously-carried value. That reseed
        point drifts forward by one bar every single call, which is NOT
        the same thing as a true Wilder average and let DI+/DI- (and
        ADX, which smooths these again) swing far more per bar than the
        real indicator would - confirmed for real
        (estrategia_B.ntsl, WIN 15min, 2026-04-17): ADX(14,0)
        jumped from 34.9 to 21.1 in ONE bar, which would need a single
        bar's DX to exceed 200 - impossible, since DX is bounded to
        [0,100] by construction. Now reads the SAME persistent
        __dm_plus__/__dm_minus__/__true_range__ buffers on_bar() pushes
        once per bar (see there) directly into _wilder_ma, so its cache
        engages exactly as it already does for AvgTrueRange/MediaExp -
        true O(1)/bar, and a real continuously-carried average with no
        reseed drift."""
        dm_plus = self.runtime._get_series("__dm_plus__")
        dm_minus = self.runtime._get_series("__dm_minus__")
        tr = self.runtime._get_series("__true_range__")
        if period <= 0 or dm_plus.bar_count < period:
            return Decimal("0"), Decimal("0")
        smoothed_tr = self._wilder_ma(tr, period)
        if smoothed_tr == 0:
            return Decimal("0"), Decimal("0")
        di_plus = Decimal("100") * self._wilder_ma(dm_plus, period) / smoothed_tr
        di_minus = Decimal("100") * self._wilder_ma(dm_minus, period) / smoothed_tr
        return di_plus, di_minus

    def _adx(self, period: int, media: int) -> Decimal:
        """ADX(Periodo,Media) - manual NTSL (Nelogica) 19.2. Wilder's
        Average Directional Index: DX[i] = 100*|DI+[i]-DI-[i]|/(DI+[i]+DI-[i])
        Wilder-smoothed over `Media` bars.

        Rodada 64: an explicit Media=0 used to hit a defensive guard and
        return a flat 0 for every single bar - a real ADX is essentially
        never exactly 0 over live market data, so this silently defeated
        any "ADX < limite" entry filter (0 satisfies any positive upper
        bound) instead of raising or genuinely computing. The call
        dispatcher (_eval_function_call) already treats an OMITTED
        Media argument as "same as Periodo" - an explicit 0 gets the
        same treatment here now, rather than being singled out as
        invalid. Reproduced for real (estrategia_C.ntsl, WIN
        15min, 2026-05-15): the script calls ADX(14, 0) and gates every
        entry on "ADX < 20" - with the flat-0 bug every gate passed
        trivially and the day traded 7 times; computed properly (Media
        defaulting to the 14-bar Periodo) the real ADX climbs into the
        20s-50s for most of the day and the filter correctly blocks
        every entry, for a real 0 trades that day - matching BOTH a
        real Profit Pro replay and its own backtest engine for the
        exact same script/day/data, neither of which traded either.

        Rodada 67: DX is itself Periodo-dependent (it smooths DI+/DI-,
        which are computed over `period` bars), so - unlike TrueRange -
        it cannot be pushed once per bar as a single universal series;
        a script could call ADX with different Periodo values. Instead
        this pushes to a PER-PERIOD persistent series
        (__dx_p<period>__), guarded to push at most once per bar (see
        _adx_dx_pushed_bar below) so repeated same-bar calls (or a
        script referencing ADX more than once) don't double-push - then
        Wilder-smooths THAT persistent series, getting the same true
        O(1)/bar, no-reseed-drift benefit _directional_indicators()
        just got for DI+/DI-."""
        if media <= 0:
            media = period
        if period <= 0 or media <= 0:
            return Decimal("0")
        di_plus, di_minus = self._directional_indicators(period)
        denom = di_plus + di_minus
        dx_today = Decimal("100") * abs(di_plus - di_minus) / denom if denom != 0 else Decimal("0")
        dx_series = self.runtime._get_series(f"__dx_p{period}__")
        pushed = self.runtime._adx_dx_pushed_bar.get(period, -1)
        if pushed != self.runtime.bar_index:
            dx_series.push(dx_today)
            self.runtime._adx_dx_pushed_bar[period] = self.runtime.bar_index
        return self._wilder_ma(dx_series, media)

    # --- Calendar helpers ---
    def _date(self) -> Decimal:
        """Current date as integer 1YYMMDD (manual NTSL (Nelogica) 15.14:
        format "1AnoMesDia" - worked example 01/04/2025 = 1250401)."""
        if self.runtime._current_candle and hasattr(self.runtime._current_candle, 'timestamp'):
            dt = self.runtime._current_candle.timestamp
            return Decimal(f"1{dt.year % 100:02d}{dt.month:02d}{dt.day:02d}")
        return Decimal("0")

    def _time(self) -> Decimal:
        """Time() - manual NTSL (Nelogica) 15.45: "retorna a hora de
        abertura do candle atual". Format HHMM, same as every other NTSL
        time function that documents one (CurrentTime 15.13, LastCalcTime
        15.27 both explicitly "formato: HHMM"; TimeToMinutes 15.47's own
        XTime->minutes conversion assumes HHMM too). 15.45 doesn't restate
        the format, but nothing in the manual ever mentions a seconds
        component anywhere. A prior HHMMSS guess here made Time() < a
        4-digit HHMM constant (the standard "horario de encerramento"
        idiom used by every strategy in ) structurally
        always false during real trading hours (Time()>=90000 > any 4-digit
        constant) - confirmed wrong by a real Profit Pro automated
        backtest of estrategia_A.ntsl showing 543 real
        trades on the exact same unmodified Time()-gated code, which is
        impossible under the HHMMSS reading. Time() differs from
        CurrentTime() in WHAT it measures (candle's own open time vs the
        live system clock), not in format - so it shares CurrentTime()'s
        implementation, just keyed off the candle's timestamp instead of
        wall-clock "now"."""
        if self.runtime._current_candle and hasattr(self.runtime._current_candle, 'timestamp'):
            dt = self.runtime._current_candle.timestamp
            return Decimal(f"{dt.hour:02d}{dt.minute:02d}")
        return Decimal("0")

    def _current_date(self) -> Decimal:
        return self._date()

    def _current_time(self) -> Decimal:
        """CurrentTime() - manual NTSL (Nelogica) 15.13: "formato: HHMM"."""
        if self.runtime._current_candle and hasattr(self.runtime._current_candle, 'timestamp'):
            dt = self.runtime._current_candle.timestamp
            return Decimal(f"{dt.hour:02d}{dt.minute:02d}")
        return Decimal("0")

    def _day_of_month(self, date_val: int) -> Decimal:
        if date_val == 0:
            return self._to_decimal(self._date() % 100)
        return Decimal(str(date_val % 100))

    def _day_of_week(self, date_val: int) -> Decimal:
        """manual NTSL (Nelogica) 15.16 - worked example:
        DayOfWeek(1250401) = 2 (01/04/2025 is a Tuesday), matching ISO
        weekday numbering (Monday=1 .. Sunday=7)."""
        if date_val == 0:
            cc = self.runtime._current_candle
            if cc is not None and hasattr(cc, "timestamp"):
                return Decimal(str(cc.timestamp.isoweekday()))
            return Decimal("1")
        import datetime as _dt
        year = 2000 + (date_val // 10000) % 100
        month = (date_val // 100) % 100
        day = date_val % 100
        try:
            return Decimal(str(_dt.date(year, month, day).isoweekday()))
        except ValueError:
            return Decimal("1")

    # --- Calendar helpers (round 12): date/time encode-decode, bar
    # duration, and simple date arithmetic. All reuse the same "1YYMMDD"
    # date / "HHMM" time integer conventions already established for
    # Date()/CurrentTime()/DayOfWeek() above. ---

    @staticmethod
    def _decode_date(date_val: int) -> "tuple":
        """1YYMMDD -> (year, month, day), year expanded to 2000+YY (same
        convention _day_of_week already uses)."""
        year = 2000 + (date_val // 10000) % 100
        month = (date_val // 100) % 100
        day = date_val % 100
        return year, month, day

    @staticmethod
    def _encode_date(year: int, month: int, day: int) -> Decimal:
        """(year, month, day) -> 1YYMMDD."""
        return Decimal(f"1{year % 100:02d}{month:02d}{day:02d}")

    _TIMEFRAME_MINUTES = {
        "M1": 1, "M5": 5, "M15": 15, "M30": 30,
        "H1": 60, "H4": 240, "D1": 1440, "W1": 10080, "MN": 43200,
        # Box Renko nao tem duracao: BarDuration = 0, e RS_BarsPerDay cai no
        # guarda de divisao (1). Convencao do South Krenak, nao conferida contra o
        # Profit - engine/renko/construtor.py.
        "RENKO": 0,
    }

    def _bar_duration_minutes(self) -> Decimal:
        """BarDuration()/BarDurationF() - manual NTSL (Nelogica)
        15.2/15.3. Minutes per bar, read from the candle's own
        CandleTimeframe (the authoritative source, rather than inferring
        it from consecutive timestamp deltas)."""
        cc = self.runtime._current_candle
        tf = getattr(cc, "timeframe", None)
        name = getattr(tf, "name", None)
        return Decimal(str(self._TIMEFRAME_MINUTES.get(name, 1)))

    def _bar_annualization(self) -> Decimal:
        """BarAnnualization() - manual NTSL (Nelogica) 15.1. Manual
        only documents 3 cases (daily=365, weekly=52, monthly=12); for
        intraday timeframes (not covered by the manual) uses the
        standard finance convention sqrt(252 trading days * bars/day) -
        documented assumption, no worked example to confirm against."""
        cc = self.runtime._current_candle
        name = getattr(getattr(cc, "timeframe", None), "name", None)
        import math
        if name == "D1":
            return Decimal(str(math.sqrt(365)))
        if name == "W1":
            return Decimal(str(math.sqrt(52)))
        if name == "MN":
            return Decimal(str(math.sqrt(12)))
        bars_per_day = self._rs_bars_per_day()
        return Decimal(str(math.sqrt(252 * float(bars_per_day))))

    def _bartype(self) -> Decimal:
        """Bartype() - manual NTSL (Nelogica) 15.4. The manual gives no
        numeric codes for this - internal South Krenak convention (0=intraday,
        1=daily, 2=weekly, 3=monthly), documented assumption, unverified
        against Profit's real codes."""
        cc = self.runtime._current_candle
        name = getattr(getattr(cc, "timeframe", None), "name", None)
        return Decimal(str({"D1": 1, "W1": 2, "MN": 3}.get(name, 0)))

    def _rs_bars_per_day(self) -> Decimal:
        """RS_BarsPerDay() - manual NTSL (Nelogica) 15.41."""
        cc = self.runtime._current_candle
        name = getattr(getattr(cc, "timeframe", None), "name", None)
        if name in ("D1", "W1", "MN"):
            return Decimal("1")
        minutes = self._bar_duration_minutes()
        return (Decimal("1440") / minutes) if minutes != 0 else Decimal("1")

    def _calc_date(self, ref_date: int, days_change: int) -> Decimal:
        """CalcDate(RefDate,DaysChange) - manual NTSL (Nelogica) 15.5."""
        import datetime as _dt
        year, month, day = self._decode_date(ref_date)
        try:
            base = _dt.date(year, month, day)
        except ValueError:
            return Decimal("0")
        shifted = base + _dt.timedelta(days=days_change)
        return self._encode_date(shifted.year, shifted.month, shifted.day)

    def _calc_time(self, ref_time: int, minute_change: int) -> Decimal:
        """CalcTime(RefTime,MinuteChange) - manual NTSL (Nelogica) 15.6.
        HHMM in, HHMM out, wrapped within a single 24h day (the manual's
        worked example never crosses midnight, and gives no date-rollover
        convention to follow if it did)."""
        hh, mm = ref_time // 100, ref_time % 100
        total = (hh * 60 + mm + minute_change) % 1440
        return Decimal(f"{(total // 60):02d}{(total % 60):02d}")

    def _time_to_minutes(self, x_time: int) -> Decimal:
        """TimeToMinutes(XTime) - manual NTSL (Nelogica) 15.47."""
        return Decimal(str((x_time // 100) * 60 + (x_time % 100)))

    def _minutes_to_time(self, minutes: int) -> Decimal:
        """MinutesToTime(Minutes) - manual NTSL (Nelogica) 21.22."""
        minutes = minutes % 1440
        return Decimal(f"{(minutes // 60):02d}{(minutes % 60):02d}")

    def _minutes_into_week(self, x_day: int, x_time: int) -> Decimal:
        """MinutesIntoWeek(XDay,XTime) - manual NTSL (Nelogica) 15.33."""
        return Decimal(str(x_day * 1440)) + self._time_to_minutes(x_time)

    def _eldate(self, year: int, month: int, day: int) -> Decimal:
        """ELDate(Year,Month,Day) - manual NTSL (Nelogica) 15.18. Full
        4-digit Year/Month/Day in, 1YYMMDD out (confirmed by the worked
        example: ELDate(2024,12,25) = 1241225)."""
        return self._encode_date(year, month, day)

    def _eldate_consol(self, date_val: int) -> Decimal:
        """ELDate_Consol(Date) - manual NTSL (Nelogica) 15.19. The
        manual's own text and worked example both say "YYYYMMDD in,
        YYYYMMDD out" (no actual conversion), which cannot be the real
        behavior - almost certainly a copy-paste error from a neighboring
        section. Implemented as the natural counterpart to ELDate(): a
        1YYMMDD South Krenak-native date IN, a full 4-digit-year YYYYMMDD OUT -
        documented assumption, unconfirmed against the manual."""
        year, month, day = self._decode_date(date_val)
        return Decimal(f"{year:04d}{month:02d}{day:02d}")

    def _last_day_of_month(self, month: int) -> Decimal:
        """LastDayOfMonth(Month) - manual NTSL (Nelogica) 15.28. Takes
        only the month (no year), so leap-year Fevereiro uses the CURRENT
        bar's year."""
        import calendar as _cal
        cc = self.runtime._current_candle
        year = cc.timestamp.year if cc is not None and hasattr(cc, "timestamp") else 2024
        try:
            return Decimal(str(_cal.monthrange(year, month)[1]))
        except (ValueError, IndexError):
            return Decimal("0")

    def _next_3rd_friday(self, series: int) -> Decimal:
        """Next3rdFriday(Series) - manual NTSL (Nelogica) 15.36.
        Business days (Mon-Fri, no holiday calendar available) remaining
        from the current bar's date to the 3rd Friday of the month
        `series` months from now (0=current month)."""
        import datetime as _dt
        cc = self.runtime._current_candle
        if cc is None or not hasattr(cc, "timestamp"):
            return Decimal("0")
        today = cc.timestamp.date()
        target_month_index = today.month - 1 + series
        target_year = today.year + target_month_index // 12
        target_month = target_month_index % 12 + 1
        fridays = []
        for d in range(1, 32):
            try:
                if _dt.date(target_year, target_month, d).weekday() == 4:
                    fridays.append(d)
            except ValueError:
                break
        if len(fridays) < 3:
            return Decimal("0")
        third_friday = _dt.date(target_year, target_month, fridays[2])
        if third_friday < today:
            return Decimal("0")
        business_days = 0
        d = today
        while d < third_friday:
            d += _dt.timedelta(days=1)
            if d.weekday() < 5:
                business_days += 1
        return Decimal(str(business_days))

    def _find_bar(self, target_date: int, target_time: int) -> Decimal:
        """FindBar(TargetDate,TargetTime) - manual NTSL (Nelogica)
        15.20. Searches the already-maintained per-bar date/time series
        backward from the current bar (offset 0) for the first match."""
        date_series = self.runtime._get_series("date")
        time_series = self.runtime._get_series("currenttime")
        n = date_series.bar_count
        for offset in range(n):
            if date_series.get(offset) == target_date and time_series.get(offset) == target_time:
                return Decimal(str(offset))
        return Decimal("-1")

    def _summation(self, series: SeriesBuffer, period: int) -> Decimal:
        if period <= 0 or series.bar_count < period:
            return Decimal("0")
        total = Decimal("0")
        for i in range(period):
            total += series.get(i)
        return total

    def _stddev(self, series: SeriesBuffer, period: int) -> Decimal:
        if period <= 1 or series.bar_count < period:
            return Decimal("0")
        mean = self._sma(series, period)
        variance = Decimal("0")
        for i in range(period):
            diff = series.get(i) - mean
            variance += diff * diff
        variance /= Decimal(period - 1)
        import math
        return Decimal(str(math.sqrt(float(variance))))

    def _harmonic_mean(self, series: SeriesBuffer, period: int) -> Decimal:
        """HarmonicMean(SerieDados,Periodo) - manual NTSL (Nelogica)
        24.3. N / Sum(1/x_i)."""
        if period <= 0 or series.bar_count < period:
            return Decimal("0")
        recip_sum = Decimal("0")
        for i in range(period):
            v = series.get(i)
            if v == 0:
                return Decimal("0")
            recip_sum += Decimal("1") / v
        return Decimal(period) / recip_sum

    def _midpoint(self, series: SeriesBuffer, period: int) -> Decimal:
        """MidPoint(SerieDados,Periodo) - manual NTSL (Nelogica) 24.10.
        (Highest+Lowest)/2 over the series' own window."""
        return (self._highest(series, period) + self._lowest(series, period)) / Decimal("2")

    def _percent_change(self, series: SeriesBuffer, period: int) -> Decimal:
        """PercentChange(SerieDados,Periodo) - manual NTSL (Nelogica)
        24.11. Percent change vs `period` bars ago."""
        if period <= 0 or series.bar_count <= period:
            return Decimal("0")
        base = series.get(period)
        if base == 0:
            return Decimal("0")
        return (series.get(0) - base) / base * Decimal("100")

    def _tri_average(self, series: SeriesBuffer, period: int) -> Decimal:
        """TriAverage(SerieDados,Periodo) - manual NTSL (Nelogica)
        24.17. Triangular moving average: SMA of SMA, each half the
        period (standard textbook definition - no worked numeric example
        in the manual to confirm the exact half-period rounding).

        Computed over the BOUNDED window it actually needs (n1+n2-1
        bars) instead of rebuilding the whole SMA history per call.
        The old form was

            sma_series = self._ma_series_by_type(series, n1, 0, series.bar_count)
            return self._ma_by_type(sma_series, n2, 0)

        and _ma_series_by_type is itself O(bars^2) - for each of `count`
        offsets it materialises a fresh sub-series of every remaining
        bar. Called once per script bar that makes a backtest O(bars^3):
        estrategia_G.ntsl calls TriAverage three times per bar and
        sat on a single 22.025-bar WINFUT run for over two hours without
        finishing, while its 35 predecessors averaged 101s each. Same bug
        class already fixed in _macd_lines, _trix/_hull_ma (via
        _get_persistent_ma_level) and _hilo_activator_lines.

        The triangular average is stateless - an SMA of an SMA over a
        fixed window - so unlike the TRIX chain it needs no persistent
        buffer and no cache: the outer average of n2 inner averages of
        n1 bars each only ever reads the newest n1+n2-1 values. That
        makes this O(n1*n2) per call (~25 operations at period 9),
        exact, and free of the warm-up drift a per-bar accumulating
        buffer would introduce.

        One deliberate difference from the old code, at the very first
        bars only: the guard now requires n1+n2-1 bars rather than
        `period`. For ODD periods those are the same number. For EVEN
        periods n1+n2-1 is period+1, so there is exactly one bar where
        the old code would return whatever _ma_by_type made of an
        under-length sub-series and this returns 0 - one bar earlier
        than any strategy's own warm-up guard would use it anyway.
        """
        if period <= 0:
            return Decimal("0")
        n1 = period // 2 + 1
        n2 = (period // 2 + 1) if period % 2 == 0 else (period + 1) // 2
        if series.bar_count < n1 + n2 - 1:
            return Decimal("0")
        total = Decimal("0")
        for j in range(n2):
            inner = Decimal("0")
            for k in range(n1):
                inner += series.get(j + k)
            total += inner / Decimal(n1)
        return total / Decimal(n2)

    def _ulcer_index(self, series: SeriesBuffer, period: int) -> Decimal:
        """UlcerIndex(SerieDados,Periodo) - manual NTSL (Nelogica)
        24.18. sqrt(mean(drawdown_i^2)), drawdown_i = (value_i -
        running_peak_i)/running_peak_i*100, running peak taken over the
        same `period`-bar window."""
        if period <= 0 or series.bar_count < period:
            return Decimal("0")
        peak = series.get(period - 1)
        sq_sum = Decimal("0")
        for i in range(period - 1, -1, -1):
            v = series.get(i)
            if v > peak:
                peak = v
            dd = (v - peak) / peak * Decimal("100") if peak != 0 else Decimal("0")
            sq_sum += dd * dd
        import math
        return Decimal(str(math.sqrt(float(sq_sum / Decimal(period)))))

    def _welles_sum(self, period: int, series: SeriesBuffer, offset: int) -> Decimal:
        """WellesSum(Periodo,Dados,Offset) - manual NTSL (Nelogica)
        24.20. Moving sum of `period` bars starting `offset` bars back."""
        if period <= 0 or series.bar_count < offset + period:
            return Decimal("0")
        return sum((series.get(offset + i) for i in range(period)), Decimal("0"))

    def _fast_k_custom(self, high: SeriesBuffer, low: SeriesBuffer, close: SeriesBuffer, period: int) -> Decimal:
        """FastKCustom(PriceH,PriceL,PriceC,Periodo) - 
        manual NTSL (Nelogica) 24.2. Same %K formula as FastK/_stoch_k_at, but
        against caller-supplied H/L/C series instead of the built-in
        ones."""
        if period <= 0 or high.bar_count < period:
            return Decimal("50")
        highest = self._highest(high, period)
        lowest = self._lowest(low, period)
        rng = highest - lowest
        if rng == 0:
            return Decimal("50")
        return (close.get(0) - lowest) / rng * Decimal("100")


# ---------------------------------------------------------------------------
# NTSL Runtime
# ---------------------------------------------------------------------------

_AVISO_CANCELA_RECOLOCA = (
    "O script cancelou ordens de protecao e recolocou na mesma barra. Medido no Profit Pro: a ordem recolocada NAO fica ativa, e a posicao segue sem protecao ate ser fechada por outro motivo. Este backtest mostra as protecoes funcionando e por isso e otimista demais. Coloque a ordem de protecao uma unica vez, sem cancelar e recolocar."
)


class NTSLRuntime:
    """Bar-by-bar execution engine for NTSL strategies.

    Executes the AST produced by the parser, evaluating expressions,
    managing variables, series, and order placement, bar by bar.

    Attributes:
        program: The compiled :class:`ProgramNode` AST.
        config: The :class:`RuntimeConfig`.
        env: The :class:`RuntimeEnvironment` for variables.
        dispatcher: The :class:`BuiltinDispatcher` for built-in calls.
        bar_index: Current bar index (0-based).
        bar_count: Total bar count.
        trace: List of :class:`TraceEntry` (if tracing enabled).
    """

    def __init__(
        self,
        program: Optional[ProgramNode] = None,
        config: Optional[RuntimeConfig] = None,
        *,
        source: Optional[str] = None,
        context: Optional[Any] = None,
        input_overrides: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize the runtime.

        Args:
            program: The compiled :class:`ProgramNode` AST.
            config: Optional :class:`RuntimeConfig`. Defaults used if None.
            source: Raw NTSL source code (keyword-only; compiles if program is None).
            context: Optional :class:`StrategyContext` from The South Krenak NTSL Engine.
                Provides access to portfolio, execution engine, data feed,
                indicators.
            input_overrides: Optional dict mapping input parameter names to
                override values.  When provided, these values replace the
                initial values declared in ``input Name(value)`` statements.
                This is the interface the Optimization Engine uses to inject
                parameter combinations without recompiling or source patching.
                Names are matched case-insensitively.  Overrides for names
                not declared as inputs are silently ignored.
        """
        # Compile if source provided
        if source:
            from .lexer import Lexer
            from .parser import Parser
            from .semantic import SemanticAnalyzer
            from .diagnostics_engine import DiagnosticsEngine

            lexer = Lexer(source)
            tokens = lexer.tokenize()
            parser = Parser(tokens, lexer.diagnostics)
            program = parser.parse_program()

            analyzer = SemanticAnalyzer(lexer.diagnostics)
            analyzer.analyze(program)

            diag_engine = DiagnosticsEngine(source)
            report = diag_engine.build_report(lexer.diagnostics)
            if report.has_errors:
                error_text = diag_engine.format_report(report)
                raise ValueError(f"NTSL compilation failed:\n{error_text}")

        if not program:
            raise ValueError("Must provide either program or source")

        self.program: ProgramNode = program
        self.config: RuntimeConfig = config or RuntimeConfig()
        self.context: Optional[Any] = context
        self._input_overrides: Dict[str, Any] = {
            k.lower(): v for k, v in (input_overrides or {}).items()
        }

        # Purely additive (see RuntimeConfig.instrument_spec's docstring):
        # None whenever no spec was configured (every caller today),
        # in which case this stays None and nothing else in this class
        # reads it. Order/fill/position logic and every NTSL-visible
        # builtin (OpenResult, DailyResult, etc.) operate in points
        # unconditionally, regardless of whether this is set - external
        # callers (the API/report layer) are the ones expected to use
        # this to convert an already-computed points figure to currency
        # AFTER a run completes.
        self.pnl_calculator: Optional[PnLCalculator] = (
            PnLCalculator(self.config.instrument_spec) if self.config.instrument_spec else None
        )
        self.env: RuntimeEnvironment = RuntimeEnvironment()
        self.dispatcher: BuiltinDispatcher = BuiltinDispatcher(self)
        self.bar_index: int = 0
        self.bar_count: int = 0

        # Series buffers
        self._series: Dict[str, SeriesBuffer] = {}

        # Bar data
        self._current_candle: Optional[Any] = None
        self._current_open: Decimal = Decimal("0")
        self._current_high: Decimal = Decimal("0")
        self._current_low: Decimal = Decimal("0")
        self._current_close: Decimal = Decimal("0")
        self._current_volume: Decimal = Decimal("0")

        # Position state - single source of truth. When a context with a
        # real portfolio is available, position queries read directly from
        # it (self.context.portfolio.position_manager) so the runtime can
        # never disagree with the account that actually holds the fills.
        # For context-less usage (unit tests, the CLI), fall back to a
        # locally-owned Position using the exact same accumulate/
        # partial-close/flip logic - see _get_position().
        from ..execution.position import Position
        self._local_position: Position = Position(symbol="LOCAL")

        # Resting Limit/Stop orders on the local path - see PendingOrder
        # and _process_pending_orders().
        self._pending_orders: List[PendingOrder] = []

        # How much of the current bar's real position has already been
        # claimed by a _cover_position() call THIS bar - see that
        # method's docstring. Reset once per bar in on_bar().
        self._cover_claimed_this_bar: Dict[Any, Decimal] = {}
        # Ver _cancel_pending_orders() / _cover_position(): registra que
        # ESTA barra ja cancelou alguma ordem de cobertura, para detectar
        # o padrao cancela-e-recoloca que o Profit nao honra.
        self._cover_cancelled_this_bar: bool = False
        # level -> quantity for every cover order _cover_position()
        # believes is currently resting (persists ACROSS bars, unlike
        # _cover_claimed_this_bar above). Lets a bar-by-bar re-
        # declaration of an UNCHANGED stop/target (the ordinary NTSL
        # idiom - see _cover_position()) skip the cancel-and-replace
        # entirely instead of touching an order that was already fine.
        # Cleared wherever the underlying book's cover orders are wiped
        # in bulk (flat-position cleanup in on_bar(), CancelPendingOrders,
        # ClosePosition) so it can never claim something is resting that
        # the real book no longer has.
        self._resting_cover_orders: Dict[Any, Decimal] = {}
        # Rodada 61: whether a plain entry order (Buy/Sell/SellShort
        # Stop/Limit, NOT a Cover order - those have their own tracking
        # above) has already been (re)placed THIS bar - see _place_order()
        # and manual NTSL (Nelogica) 10.4 ("ordens que aumentem a exposicao...
        # serao canceladas ou editadas quando o proximo candle finalizar").
        # Reset once per bar in on_bar().
        self._entry_claimed_this_bar: bool = False
        # Rodada 64: whether the position was flat at the end of the
        # PREVIOUS bar's processing - compared against the current
        # position at the top of THIS bar (after any fill this bar's
        # own pending orders produced) to detect "this position was
        # just opened THIS bar" - see _entered_position_this_bar and
        # _check_same_bar_cover_completion().
        self._position_flat_at_bar_end: bool = True
        self._entered_position_this_bar: bool = False
        # Rodada 64: statement-identity marker for the bar-scoped script
        # walk (_exec_block_bar_scoped/_exec_statement_bar_scoped) - see
        # those methods' docstrings. Reset once per bar in on_bar().
        self._bar_stmt_executed: set = set()
        # Rodada 67: period -> bar_index this period's __dx_p<period>__
        # persistent series was last pushed to - see _adx()/
        # _directional_indicators(). Guards against pushing more than
        # once per bar (a script can reference ADX(...) more than once,
        # or on_bar() can be re-entered for warmup replay). No reset
        # needed in on_bar(): bar_index only ever increases, so
        # comparing against it directly detects "a new bar" without a
        # separate per-bar clear.
        self._adx_dx_pushed_bar: Dict[int, int] = {}
        # Avisos nao-fatais colhidos durante a execucao, entregues junto
        # com o resultado do backtest.
        self.warnings: List[str] = []

        # SetStopLoss/SetProfitTarget/TrailingStop on the local (context-
        # less) path - see _process_local_stops(). These used to be
        # silent no-ops without a real broker Trade to attach a native
        # stop to (_get_broker_trade() returns None); found while
        # building the equivalence test suite's Stop+TakeProfit case.
        self._local_stop_loss: Optional[Decimal] = None
        self._local_take_profit: Optional[Decimal] = None

        # Cumulative sum for Cum() function
        self._cumulative: Decimal = Decimal("0")

        # See suppressed_orders(): when True, _place_order/_close_position
        # run their full script-visible logic but submit nothing to any
        # broker (real or local). Off by default - normal bar processing
        # is unaffected.
        self._orders_suppressed: bool = False

        # OBV (manual NTSL (Nelogica) 19.85) is a genuine running total
        # of signed volume, not derivable from a bounded lookback window
        # (SeriesBuffer.max_size caps history) - updated incrementally
        # once per bar in on_bar()/_update_obv(), the same pattern as
        # _cumulative above.
        self._obv_value: Decimal = Decimal("0")

        # Same reasoning as OBV above - AccuDistr/AccuDistrW/OnBalanceTR/
        # PriceVolumeTrend (manual NTSL (Nelogica) 19.4, 19.5, 19.87,
        # 19.98) are all genuine running totals, updated once per bar in
        # on_bar()/_update_cumulative_indicators(). Each is also pushed
        # to a hidden per-bar series (__accudistr__ etc.) so functions
        # built on top of the running total (ChaikinOsc's EMA of the AD
        # line) can read a full history, not just today's value.
        self._accudistr_value: Decimal = Decimal("0")
        self._accudistrw_value: Decimal = Decimal("0")
        self._onbalancetr_value: Decimal = Decimal("0")
        self._pricevolumetrend_value: Decimal = Decimal("0")

        # SetPlotColor/SetPlotWidth are otherwise no-ops in a headless
        # backtest (no chart to draw on) - but GetPlotColor/GetPlotWidth
        # (manual NTSL (Nelogica) 18.5/18.6) need to read SOMETHING
        # back, and the manual's own worked examples are a round-trip
        # through exactly this pair (SetPlotColor(2, GetPlotColor(1))) -
        # so Set* stores here, Get* reads back, keeping that round-trip
        # self-consistent without pretending to render anything.
        self._plot_colors: Dict[int, Decimal] = {}
        self._plot_widths: Dict[int, Decimal] = {}

        # TopBottomDetector(Periodo) (manual NTSL (Nelogica) 19.135) -
        # see _top_bottom_detector() for the best-effort reconstruction
        # and its caveats. Keyed by period since a script can call it
        # with different periods (e.g. TopBottomDetector(2) and
        # TopBottomDetector(3) both need independent tracking).
        self._top_bottom_state: Dict[int, Dict[str, Any]] = {}

        # Per-call-site history for SeriesAccessExpression.base_expression
        # (e.g. RSI(14)[1], TopBottomDetector(3)[2] - indexing a direct
        # indicator call rather than a Var/series name - see
        # _eval_series_access()). Keyed by id() of the SPECIFIC
        # SeriesAccessExpression AST node, which is a stable identity
        # for one source-code call-site across every bar (the same
        # parsed AST is walked once per bar, never rebuilt).
        self._expr_history: Dict[int, Dict[str, Any]] = {}

        # Last bar_index a given persistent MACD-line series (see
        # _macd_lines(), keyed by "__macd_line_{media_longa}_{media_curta}__")
        # was pushed to - guards against double-pushing the same bar's
        # value twice (e.g. a script referencing both MACD(...) and
        # MACD(...)|1| in the same bar), mirroring _expr_history's own
        # per-bar guard above.
        self._macd_line_pushed_bar: Dict[str, int] = {}

        # Same guard as _macd_line_pushed_bar above, for _trix()/_trixm()'s
        # persistent triple-smoothing levels (see
        # NTSLDispatcher._get_persistent_ma_level()) - keyed by that
        # method's own `key` string (already encodes level + period + tipo).
        self._ma_level_pushed_bar: Dict[str, int] = {}

        # Per-bar guard for the Var-backed Serie shadow buffers built by
        # _get_price_series() - see that method for why they exist.
        # Keyed by the shadow buffer's own name.
        self._var_serie_pushed_bar: Dict[str, int] = {}

        # VWAP (manual NTSL (Nelogica) 19.148) accumulates
        # Sum(TypicalPrice*Volume)/Sum(Volume) since the start of a
        # session that resets on a bucket boundary selected by Periodo
        # (0=Barra/never resets, 1=Diario, 2=Semanal, 3=Mensal). Kept as
        # incremental running state per bucket, updated once per bar in
        # on_bar()/_update_vwap() - see _vwap_value().
        self._vwap_state: Dict[int, Dict[str, Any]] = {
            p: {"bucket": None, "pv": Decimal("0"), "vol": Decimal("0")}
            for p in (0, 1, 2, 3)
        }

        # VWAPDate(Data,Time) (manual NTSL (Nelogica) 19.149) - a VWAP
        # bucket that starts accumulating from a specific date/time
        # constant and never resets, keyed by the (Data,Time) pair since
        # that constant is chosen at each call site. See
        # _vwap_date_value().
        self._vwap_date_state: Dict[Any, Dict[str, Any]] = {}

        # CloseD/W/M/Y, HighD/W/M/Y, LowD/W/M/Y, OpenD/W/M/Y, VolumeD/W/M/Y,
        # OpenDaily (manual NTSL (Nelogica) 15.7-15.53, 19.88): a history
        # of completed+in-progress daily/weekly/monthly/yearly OHLCV bars,
        # rolled up from the intraday candles this runtime actually
        # receives. Index -1 is the CURRENT (still-forming) period, -2 the
        # last COMPLETED one, etc. - so "N periods ago" (the manual's own
        # convention, confirmed by the worked example "OpenDaily(1) = a
        # abertura do dia ANTERIOR") is index -(N+1). Built once per bar in
        # on_bar()/_update_timeframe_bars(), reusing _calendar_bucket_keys()
        # (the same day/week/month/year boundary detection VWAP uses) -
        # see _tf_value() for the read side.
        self._tf_bars: Dict[str, List[Dict[str, Any]]] = {"day": [], "week": [], "month": [], "year": []}

        # User-defined functions
        self._user_functions: Dict[str, FunctionDeclaration] = {}

        # Execution hooks (compat with Strategy interface)
        self._on_order_callbacks: List[Callable] = []
        self._on_trade_callbacks: List[Callable] = []
        self._on_fill_callbacks: List[Callable] = []
        self._user_procedures: Dict[str, ProcedureDeclaration] = {}

        # Execution trace
        self.trace: List[TraceEntry] = []

        # Debugger hooks
        self.debugger: Optional[DebuggerHooks] = None

        # P&L tracking
        self._daily_pnl: Decimal = Decimal("0")
        self._open_pnl: Decimal = Decimal("0")
        # DailyResult()'s closed-P&L component (manual NTSL (Nelogica)
        # 14.12) - _daily_pnl_baseline snapshots the portfolio's
        # cumulative realized P&L at the first bar of the current day;
        # _daily_pnl above becomes (cumulative - baseline) each bar. See
        # _update_daily_result().
        self._daily_pnl_day: Optional[Any] = None
        self._daily_pnl_baseline: Decimal = Decimal("0")

        # Initialize declarations
        self._init_declarations()

        logger.info(f"NTSLRuntime initialized: bars_back={self.config.max_bars_back}, tracing={self.config.enable_tracing}")

    # -----------------------------------------------------------------
    # Initialization
    # -----------------------------------------------------------------

    def _init_declarations(self) -> None:
        """Initialize inputs, variables, consts, and user functions.

        Input overrides (if provided via constructor) are applied here:
        when an input name matches an override key (case-insensitive),
        the override value replaces the declared initial value.  This is
        the single injection point for the Optimization Engine.
        """
        # Process inputs
        for inp in self.program.inputs:
            val: RuntimeValue = None
            if inp.name.lower() in self._input_overrides:
                # Use override value from Optimization Engine
                override_val = self._input_overrides[inp.name.lower()]
                if isinstance(override_val, (Decimal, bool)):
                    # bool: entrada True/False ("SMC_FVG(True);") - virar
                    # Decimal("False") derrubava a inicializacao.
                    val = override_val
                else:
                    val = Decimal(str(override_val))
            elif inp.initial_value is not None:
                # _eval_expression, not _eval_literal: a NEGATIVE default
                # (e.g. "Sobrevenda(-100);" on a CCI or Williams %R
                # script - both natural, since those oscillators are
                # centred on 0 / bounded at -100) parses as a
                # UnaryExpression wrapping the literal, not as a
                # LiteralExpression. _eval_literal reads .literal_type
                # straight off the node, so it raised
                # "'UnaryExpression' object has no attribute
                # 'literal_type'" and the whole strategy failed to
                # initialize. _eval_expression dispatches on node type
                # and handles both - the same call the ConstDeclaration
                # branch just below already uses.
                val = self._eval_expression(inp.initial_value)
            self.env.declare(inp.name, val)

        # Process declarations
        for decl in self.program.declarations:
            if isinstance(decl, VariableDeclaration):
                self.env.declare(decl.name, self._default_for_type(decl))
            elif isinstance(decl, ConstDeclaration):
                val = None
                if decl.value is not None:
                    val = self._eval_expression(decl.value)
                self.env.declare(decl.name, val)
            elif isinstance(decl, FunctionDeclaration):
                self._user_functions[decl.name.lower()] = decl
            elif isinstance(decl, ProcedureDeclaration):
                self._user_procedures[decl.name.lower()] = decl

    def _default_for_type(self, decl: VariableDeclaration) -> RuntimeValue:
        """Get default value for a variable type.

        Args:
            decl: The variable declaration.

        Returns:
            Default value (0 for numeric, False for Boolean, "" for String).
        """
        if decl.is_array:
            return self._novo_vetor(decl)
        lower = decl.var_type.lower()
        if lower in ("boolean", "booleano"):
            return False
        if lower in ("string",):
            return ""
        return Decimal("0")

    def _novo_vetor(self, decl: VariableDeclaration) -> "VetorNTSL":
        """``nome : Array[ini..fim] of Tipo`` -> vetor com todos os elementos
        no valor padrao do tipo. ``Array[n]`` (sem faixa) vira ``0..n``: aceita
        tanto quem conta de 0 quanto de 1."""
        tamanho = decl.array_size
        if (isinstance(tamanho, BinaryExpression)
                and getattr(tamanho.operator, "type", None) == TokenType.DOT_DOT):
            ini = self._to_int(self._eval_expression(tamanho.left))
            fim = self._to_int(self._eval_expression(tamanho.right))
        elif tamanho is not None:
            ini, fim = 0, self._to_int(self._eval_expression(tamanho))
        else:
            raise ValueError(f"vetor {decl.name} sem tamanho")
        if ini < 0 or fim < ini:
            raise ValueError(f"vetor {decl.name}[{ini}..{fim}]: faixa invalida")
        tipo = (decl.array_element_type or "").lower()
        if tipo in ("boolean", "booleano"):
            padrao: RuntimeValue = False
        elif tipo == "string":
            padrao = ""
        else:
            padrao = Decimal("0")
        return VetorNTSL(decl.name, ini, fim, padrao)

    def _indice_do_vetor(self, vetor: "VetorNTSL", node: SeriesAccessExpression) -> int:
        idx = self._to_int(self._eval_expression(node.index))
        if not vetor.ini <= idx <= vetor.fim:
            raise ValueError(f"indice {idx} fora do vetor {vetor.nome}[{vetor.ini}..{vetor.fim}]")
        return idx

    # -----------------------------------------------------------------
    # Bar execution
    # -----------------------------------------------------------------

    def on_bar(self, candle: Any) -> None:
        """Process a single bar (candle).

        Args:
            candle: A Candle-like object with open, high, low, close,
                volume attributes.
        """
        from engine.execution.models import Candle

        self._current_candle = candle
        self._current_open = Decimal(str(candle.open))
        self._current_high = Decimal(str(candle.high))
        self._current_low = Decimal(str(candle.low))
        self._current_close = Decimal(str(candle.close))
        self._current_volume = Decimal(str(candle.volume))

        # Update series buffers
        self._push_series("open", self._current_open)
        self._push_series("abertura", self._current_open)
        self._push_series("high", self._current_high)
        self._push_series("maxima", self._current_high)
        self._push_series("low", self._current_low)
        self._push_series("minima", self._current_low)
        self._push_series("close", self._current_close)
        self._push_series("fechamento", self._current_close)
        # Persistent True Range series (one push per bar, like close/
        # high/low above) so AvgTrueRange() can reuse the incremental MA
        # caches instead of rebuilding an ephemeral series from scratch
        # on every call - see _avg_true_range().
        self._push_series("__true_range__", self._true_range(0))
        # Persistent +DM/-DM series (Rodada 67), same reasoning as
        # __true_range__ above - ADX()/DiPDiM()'s Wilder-smoothing of
        # these needs a STABLE, continuously-carried SeriesBuffer object
        # for _wilder_ma's incremental cache to actually engage (see
        # _directional_indicators()) - rebuilding a fresh, window-sliced
        # copy on every call (the previous approach) defeated that
        # cache and reseeded the Wilder recursion from a different
        # point in a sliding window every single bar, which is NOT the
        # same thing as a true continuously-carried average: confirmed
        # for real (estrategia_B.ntsl, WIN 15min, 2026-04-17)
        # where ADX(14,0) swung from 34.9 to 21.1 in ONE bar - a jump
        # that would require a single bar's raw DX to exceed 200,
        # mathematically impossible since DX is bounded to [0,100].
        _dm_plus, _dm_minus = self._dm_plus_minus(0)
        self._push_series("__dm_plus__", _dm_plus)
        self._push_series("__dm_minus__", _dm_minus)
        self._push_series("volume", self._current_volume)
        self._push_series("quantity", self._current_volume)
        self._push_series("trades", Decimal(str(candle.trades)))
        # Bare Date/Time (idiomatic NTSL, e.g. "Plot(Date)" - no parens)
        # resolve through _eval_identifier's series lookup, not the
        # dispatcher's Date()/Time() call path - so they need a real
        # pushed value each bar too, or they permanently read as 0 from
        # an always-empty buffer. Reuse the dispatcher as the single
        # source of truth instead of duplicating the date/time math here.
        self._push_series("date", self.dispatcher.call("date", []))
        self._push_series("time", self.dispatcher.call("time", []))
        self._push_series("currentdate", self.dispatcher.call("currentdate", []))
        self._push_series("currenttime", self.dispatcher.call("currenttime", []))
        self._push_series("today", self.dispatcher.call("today", []))
        self._push_series("yesterday", self.dispatcher.call("yesterday", []))
        self._push_series("lastcalcdate", self.dispatcher.call("lastcalcdate", []))
        self._push_series("lastcalctime", self.dispatcher.call("lastcalctime", []))
        self._push_series("alltimehigh", self.dispatcher.call("alltimehigh", []))
        self._push_series("alltimelow", self.dispatcher.call("alltimelow", []))

        # OBV/VWAP are running cumulative totals - must advance exactly
        # once per bar (unlike every other indicator here, which
        # recomputes fresh from the bounded history buffer on every
        # call), so the update happens here rather than in the dispatcher.
        self._update_obv()
        self._update_cumulative_indicators()
        self._update_vwap()
        self._update_daily_result()
        self._update_timeframe_bars()

        # Update bar index
        self.bar_count += 1
        self.bar_index = self.bar_count - 1

        # Reset cumulative for this bar
        self._cumulative = Decimal("0")
        # Reset the same-bar cover-order claim tracker - see
        # _cover_position() and its declaration in __init__.
        self._cover_claimed_this_bar = {}
        self._cover_cancelled_this_bar = False
        # Reset the same-bar entry-order claim tracker - see
        # _place_order() and its declaration in __init__.
        self._entry_claimed_this_bar = False
        # Reset the bar-scoped script-replay statement marker - see
        # _exec_statement_bar_scoped() and its declaration in __init__.
        self._bar_stmt_executed = set()

        # Fill any resting Limit/Stop orders this bar's range reached,
        # BEFORE the script body runs - see _process_pending_orders().
        self._process_pending_orders()
        # Enforce any local SetStopLoss/SetProfitTarget/TrailingStop
        # level the same way - see _process_local_stops().
        self._process_local_stops()

        # Rodada 64: was this position opened by a fill THIS bar (either
        # the local-path processing just above, or - for the real
        # broker/backtesting.py path - the execution engine's own
        # process_candle(), which always runs before this on_bar() call
        # even starts)? Read once, right after every source of this
        # bar's own fills has run and before the script body places any
        # cover order - see _check_same_bar_cover_completion().
        self._entered_position_this_bar = (
            self._position_flat_at_bar_end and not self._get_position().is_flat
        )

        # Rodada 62: a cover order still resting for a position that has
        # ALREADY gone flat (closed by a different order - e.g. its own
        # stop filled while this bracket's limit target was still
        # pending) must never be left to fill on its own. This mirrors
        # what cancel_cover_orders()'s own docstring in
        # the backtesting.py bridge (not in this repository) describes ("the instant the real
        # position they were meant to close goes flat... NTSLRuntime.
        # on_bar() calls this to drop the rest") - but nothing actually
        # called it outside of _cover_position()'s own re-issue path,
        # which never runs again once the script stops calling a Cover
        # function - the ordinary case once a position the script was
        # protecting is already closed (its gating condition, e.g. "if
        # SellPosition > 0", simply stops being true). Reproduced for
        # real (estrategia_E.ntsl, WIN 15min, 2026-04-23): a
        # BuyToCoverLimit take-profit for a 2-lot short (submitted
        # 12:00) was still resting after the position's own stop covered
        # it in full at 12:15 - nothing ever cancelled it, and it filled
        # on its own at 12:45, opening an accidental 1-lot LONG the
        # script never intended, confirmed against a real Profit Pro
        # replay of the exact same script/day/data showing no such
        # phantom position.
        if self._get_position().is_flat:
            engine = getattr(self.context, "execution_engine", None) if self.context else None
            if engine is not None and hasattr(engine, "cancel_cover_orders"):
                engine.cancel_cover_orders()
            self._resting_cover_orders = {}

        # Log bar info
        ntsl_logger.debug(f"Bar {self.bar_index}: {candle.timestamp} | O:{candle.open} H:{candle.high} L:{candle.low} C:{candle.close} V:{candle.volume}")

        # Debugger hook
        if self.debugger and self.debugger.on_bar_start:
            self.debugger.on_bar_start(self.bar_index)

        # Execute main body - bar-scoped (see _exec_statement_bar_scoped)
        # so _check_same_bar_cover_completion() below can safely give it
        # a second pass this same bar if a same-bar close happens.
        if self.program.body is not None:
            self._exec_block_bar_scoped(self.program.body)

        # Rodada 64: a position opened THIS bar can also have its
        # target/stop reachable within the REST of this same bar's
        # range - the script body just above is what places those
        # cover orders, so this is the first point they exist. See
        # _check_same_bar_cover_completion().
        self._check_same_bar_cover_completion()

        # manual NTSL (Nelogica) 10.4: entrada nao executada ate o fim do candle
        # seguinte e cancelada quando ele fecha, "de acordo com a
        # estrategia do usuario" - se o script a reenviou nesta barra,
        # _place_order() ja trocou a velha pela nova (Rodada 61); se NAO
        # reenviou, ela morre aqui. Antes so a troca existia: uma
        # BuyStop/SellShortStop/*Limit que o script parava de mandar
        # ficava viva por varias barras (sonda do lote Brooks,
        # WINFUT 5min: 51/268 entradas de br_h2_media e 60/253 de
        # br_cunha_bandeira eram ordens de ate 47 barras atras, que o
        # Profit nao executaria).
        if not self._entry_claimed_this_bar:
            engine = getattr(self.context, "execution_engine", None) if self.context else None
            if engine is not None and hasattr(engine, "cancel_entry_orders"):
                engine.cancel_entry_orders()

        # Optional "Zerar Posicao" platform setting (RuntimeConfig.
        # flatten_at_session_end) - AFTER the script body, so the
        # strategy's own logic for this bar runs first.
        self._process_session_end_flatten()
        # Same "Zerar Posicao" pattern for Horarios de Operacao's two
        # independent windows (manual NTSL (Nelogica) 10.5) - see
        # RuntimeConfig.execution_window_*/suspension_window_*.
        self._process_execution_window_flatten()
        self._process_suspension_window_flatten()

        # Record this bar's value of every global variable so bracket
        # indexing (Variavel[N], manual NTSL (Nelogica) 4.5) can look
        # back at what it held N bars ago, not just Open/Close/etc.
        # Reuses the same _series storage as the built-in series.
        # Boolean vars are Python bool (not Decimal) at runtime, so they
        # need their own branch - without it they're silently skipped
        # here and BoolVar[N] for N>=1 always reads back as an
        # uninitialized-series 0 (falsy) regardless of the var's real
        # history, no matter how many bars ago actually held True.
        for _var_name, _var_value in self.env.scopes[0].items():
            if isinstance(_var_value, Decimal):
                self._push_series(_var_name, _var_value)
            elif isinstance(_var_value, bool):
                self._push_series(_var_name, Decimal(1) if _var_value else Decimal(0))

        # Debugger hook
        if self.debugger and self.debugger.on_bar_end:
            self.debugger.on_bar_end(self.bar_index)

        # Rodada 64: snapshot for the NEXT bar's _entered_position_this_bar
        # check - must be the last thing this method does, after every
        # fill/flatten this bar could have produced.
        self._position_flat_at_bar_end = self._get_position().is_flat

    # -----------------------------------------------------------------
    # Series management
    # -----------------------------------------------------------------

    def _push_series(self, name: str, value: Decimal) -> None:
        """Push a value onto a named series buffer.

        Args:
            name: Series name (lowercase).
            value: The bar value.
        """
        if name not in self._series:
            self._series[name] = SeriesBuffer(
                name=name, max_size=self.config.max_bars_back,
            )
        self._series[name].push(value)

    def _get_series(self, name: str) -> SeriesBuffer:
        """Get a series buffer by name.

        Args:
            name: Series name (lowercase).

        Returns:
            The :class:`SeriesBuffer`.
        """
        if name not in self._series:
            self._series[name] = SeriesBuffer(
                name=name, max_size=self.config.max_bars_back,
            )
        return self._series[name]

    def _get_price_series(self, ref: RuntimeValue) -> SeriesBuffer:
        """Get a price series from a reference value.

        If ``ref`` is a string, use it as a series name.  If it's a
        Decimal, use the close series.

        Args:
            ref: The price reference.

        Returns:
            The corresponding :class:`SeriesBuffer`.
        """
        if isinstance(ref, str):
            name = ref.lower()
            # Rodada 63: "truerange" is a _KNOWN_SERIES_NAMES entry (so
            # a bare TrueRange identifier - e.g. Media(10, TrueRange) -
            # is recognized as a series argument by _build_call_args
            # instead of being evaluated to today's scalar value and
            # silently falling back to Close, the exact Rodada 34 trap).
            # The actual per-bar values live under "__true_range__"
            # (on_bar() pushes there so _avg_true_range()'s incremental
            # MA caches can be reused - see that push site) - route the
            # public name to that buffer rather than a second, empty one.
            # Reproduced for real (estrategia_F.ntsl, WIN):
            # Media(KeltnerPeriodo, TrueRange) came out identical to
            # Media(KeltnerPeriodo, Close), collapsing the Keltner lower
            # band to exactly 0 and crashing the very next BuyLimit(0)
            # with "Limit price must be positive".
            if name == "truerange":
                name = "__true_range__"
            # A global user Var routes to the shadow buffer (see
            # _var_backed_series) so a Serie-argument function sees the
            # value assigned THIS bar. Must be tested BEFORE _series,
            # because on_bar()'s end-of-bar push means _series already
            # holds a one-bar-stale entry under the Var's own name from
            # the second bar onward. Built-in series names win the tie:
            # a Var must never shadow Close/High/TrueRange/etc.
            if name not in self._KNOWN_SERIES_NAMES and self._is_global_var(name):
                return self._var_backed_series(name)
            return self._get_series(name)
        return self._get_series("close")

    def _is_global_var(self, name: str) -> bool:
        """True when `name` is a declared global (script-level) variable.

        env.scopes[0] is the global scope; its keys are the Var/Input
        names as declared. Compared case-insensitively because NTSL
        identifiers are case-insensitive while the scope dict preserves
        the source's own casing.
        """
        if not self.env.scopes:
            return False
        lowered = name.lower()
        return any(k.lower() == lowered for k in self.env.scopes[0])

    def _var_backed_series(self, name: str) -> SeriesBuffer:
        """Serie view of a global user Var that INCLUDES this bar's own
        value - e.g. ``vX := Close; vMed := Media(3, vX);``.

        Global Vars are recorded into `_series` only at the END of
        on_bar() (see that push site: the buffer exists so
        ``Variavel[N]`` can look back N bars, and _eval_series_access
        compensates by reading ``get(offset - 1)``). Handing that same
        end-of-bar buffer to a Serie-argument function meant the value
        just assigned THIS bar was invisible to it, so every
        ``Media(P, vX)`` silently averaged bars N-P..N-1 instead of
        N-P+1..N - a one-bar lag versus the identical
        ``Media(P, Close)``, confirmed empirically:

            bar close  Media(3,vX)  Media(3,Close)
              3   103        101.00          102.00
              4   104        102.00          103.00

        CONFIRMED AGAINST REAL PROFIT PRO (not inferred): the user ran

            vX := Close;
            vDiferenca := Media(3, vX) - Media(3, Close);
            Plot(vDiferenca);

        on a real WINV26 daily chart - the plot is a flat 0,00 across
        every bar, i.e. the two are identical there. So Profit Pro
        includes the current bar's Var value and the old lag was a
        silent wrong answer, not a convention. An earlier session had
        documented the lag as deliberate in tests/ntsl/test_runtime.py::
        TestSeriesArgOverCustomVar, reasoning from consistency with
        Variavel[1]; that rationale is now disproven by the real run
        and those tests were updated to assert parity instead.

        Fixed with a persistent SHADOW buffer per Var
        (``__var_serie_<name>__``) that takes one push per bar of the
        Var's live value, at the moment a Serie-argument function first
        asks for it in that bar. Deliberately a separate, stable buffer
        object rather than a freshly-built copy per call, for two
        reasons: (1) _recursive_ma_step's incremental EMA/Wilder cache
        is keyed on the buffer instance, so rebuilding per call would
        reintroduce the O(bars^2) blow-up already fixed in
        _macd_lines/_trix; (2) the real `_series[name]` entry must keep
        its end-of-bar push semantics untouched, or ``Variavel[N]``
        indexing (which compensates with ``offset - 1``) would shift by
        a bar.

        Reads the Var's value at CALL time, so a script that computes
        the average before assigning this bar's value sees the prior
        value - matching NTSL's own top-to-bottom statement order.
        """
        shadow_key = f"__var_serie_{name}__"
        buf = self._get_series(shadow_key)
        if self._var_serie_pushed_bar.get(shadow_key) != self.bar_index:
            value = self.env.lookup(name)
            if isinstance(value, bool):
                value = Decimal(1) if value else Decimal(0)
            elif not isinstance(value, Decimal):
                try:
                    value = Decimal(str(value))
                except Exception:
                    value = Decimal("0")
            buf.push(value)
            self._var_serie_pushed_bar[shadow_key] = self.bar_index
        return buf

    def _true_range(self, offset: int = 0) -> Decimal:
        """Calculate True Range for a given bar offset.

        Args:
            offset: Bar offset (0 = current).

        Returns:
            True Range value.
        """
        high = self._get_series("high").get(offset)
        low = self._get_series("low").get(offset)
        close_prev = self._get_series("close").get(offset + 1)

        tr1 = high - low
        tr2 = abs(high - close_prev)
        tr3 = abs(low - close_prev)

        return max(tr1, tr2, tr3)

    def _dm_plus_minus(self, offset: int = 0) -> tuple:
        """Raw +DM/-DM for a given bar offset - Rodada 67. Standard
        Wilder directional-movement definition: +DM = max(High[i]-
        High[i+1], 0) if it exceeds -DM's raw value, else 0 (and
        symmetrically for -DM). Sibling of _true_range() above, same
        offset convention (0 = current bar)."""
        high = self._get_series("high")
        low = self._get_series("low")
        up_move = high.get(offset) - high.get(offset + 1)
        down_move = low.get(offset + 1) - low.get(offset)
        dm_plus = up_move if (up_move > down_move and up_move > 0) else Decimal("0")
        dm_minus = down_move if (down_move > up_move and down_move > 0) else Decimal("0")
        return dm_plus, dm_minus

    def _update_obv(self) -> None:
        """Advance OBV by exactly one bar's signed volume - 
        manual NTSL (Nelogica) 19.85. Must run once per bar (see on_bar()), not
        be recomputed per-call, since it's an unbounded running total."""
        close = self._get_series("close")
        if close.bar_count >= 2:
            change = close.get(0) - close.get(1)
            if change > 0:
                self._obv_value += self._current_volume
            elif change < 0:
                self._obv_value -= self._current_volume
        self._push_series("__obv__", self._obv_value)

    def _update_cumulative_indicators(self) -> None:
        """Advance AccuDistr/AccuDistrW/OnBalanceTR/PriceVolumeTrend by
        exactly one bar - manual NTSL (Nelogica) 19.4, 19.5, 19.87,
        19.98. Same "genuine running total" reasoning as _update_obv."""
        close = self._get_series("close")
        prev_close = close.get(1) if close.bar_count >= 2 else None
        change = (self._current_close - prev_close) if prev_close is not None else Decimal("0")

        high, low = self._current_high, self._current_low
        rng = high - low
        mfm = ((self._current_close - low) - (high - self._current_close)) / rng if rng != 0 else Decimal("0")
        self._accudistr_value += mfm * self._current_volume

        if prev_close is not None:
            true_range = self._true_range(0)
            if change > 0:
                true_low = min(low, prev_close)
                self._accudistrw_value += (self._current_close - true_low)
                self._onbalancetr_value += true_range
            elif change < 0:
                true_high = max(high, prev_close)
                self._accudistrw_value += (self._current_close - true_high)
                self._onbalancetr_value -= true_range
            if prev_close != 0:
                self._pricevolumetrend_value += self._current_volume * change / prev_close

        self._push_series("__accudistr__", self._accudistr_value)
        self._push_series("__accudistrw__", self._accudistrw_value)
        self._push_series("__onbalancetr__", self._onbalancetr_value)
        self._push_series("__pricevolumetrend__", self._pricevolumetrend_value)

    def _calendar_bucket_keys(self) -> Dict[str, Any]:
        """Calendar bucket keys for the current bar's timestamp - the
        shared "what day/week/month/year is this bar in" building block
        behind both VWAP's reset buckets and the CloseD/W/M/Y family's
        timeframe-bar aggregation (_update_timeframe_bars). None for all
        four if there's no current candle yet."""
        cc = self._current_candle
        if cc is None or not hasattr(cc, "timestamp"):
            return {"day": None, "week": None, "month": None, "year": None}
        dt = cc.timestamp
        iso_year, iso_week, _ = dt.isocalendar()
        return {
            "day": (dt.year, dt.month, dt.day),
            "week": (iso_year, iso_week),
            "month": (dt.year, dt.month),
            "year": (dt.year,),
        }

    def _update_vwap(self) -> None:
        """Advance all four VWAP(Periodo) buckets by one bar - 
        manual NTSL (Nelogica) 19.148. Periodo selects the reset granularity
        (0=Barra/never resets, 1=Diario, 2=Semanal, 3=Mensal); each
        bucket accumulates Sum(TypicalPrice*Volume)/Sum(Volume) since its
        last reset. See _vwap_value() for the read side."""
        typical = self.dispatcher._typical_price_at(0)
        cal = self._calendar_bucket_keys()
        bucket_keys = {0: "_all_", 1: cal["day"], 2: cal["week"], 3: cal["month"]}
        for periodo, bucket_key in bucket_keys.items():
            state = self._vwap_state[periodo]
            if state["bucket"] != bucket_key:
                state["bucket"] = bucket_key
                state["pv"] = Decimal("0")
                state["vol"] = Decimal("0")
            state["pv"] += typical * self._current_volume
            state["vol"] += self._current_volume

    def _vwap_value(self, periodo: int) -> Decimal:
        """Read the current value of a VWAP(Periodo) bucket - see
        _update_vwap()."""
        state = self._vwap_state.get(periodo, self._vwap_state[0])
        if state["vol"] == 0:
            return Decimal("0")
        return state["pv"] / state["vol"]

    def _update_timeframe_bars(self) -> None:
        """Roll the current intraday bar into the daily/weekly/monthly/
        yearly OHLCV history - see _tf_bars above and _tf_value() for the
        read side. Same bucket-boundary detection as VWAP
        (_calendar_bucket_keys): a new bucket key starts a fresh entry
        (open=this bar's open, high/low/close/volume=this bar's), an
        unchanged key extends the current (still-forming) entry in
        place."""
        cal = self._calendar_bucket_keys()
        o, h, l, c, v = self._current_open, self._current_high, self._current_low, self._current_close, self._current_volume
        for tf, bucket_key in cal.items():
            history = self._tf_bars[tf]
            if not history or history[-1]["bucket"] != bucket_key:
                history.append({"bucket": bucket_key, "open": o, "high": h, "low": l, "close": c, "volume": v})
                if len(history) > self.config.max_bars_back:
                    history.pop(0)
            else:
                cur = history[-1]
                cur["high"] = max(cur["high"], h)
                cur["low"] = min(cur["low"], l)
                cur["close"] = c
                cur["volume"] += v

    def _tf_value(self, tf: str, field: str, periods_ago: int) -> Decimal:
        """CloseD/W/M/Y, HighD/W/M/Y, LowD/W/M/Y, OpenD/W/M/Y, VolumeD/W/M/Y,
        OpenDaily (manual NTSL (Nelogica) 15.7-15.53, 19.88). `tf` is
        "day"/"week"/"month"/"year", `field` is "open"/"high"/"low"/
        "close"/"volume", `periods_ago` is the manual's own N-periods-ago
        parameter (0 = current in-progress period, 1 = the last completed
        one, matching the worked example "OpenDaily(1) = a abertura do
        dia anterior")."""
        history = self._tf_bars.get(tf, [])
        idx = len(history) - 1 - periods_ago
        if idx < 0 or idx >= len(history):
            return Decimal("0")
        return history[idx][field]

    def _vwap_date_value(self, data: int, time_val: int) -> Decimal:
        """VWAPDate(Data,Time) - manual NTSL (Nelogica) 19.149. Same
        Sum(TypicalPrice*Volume)/Sum(Volume) accumulation as VWAP(Periodo)
        (_update_vwap/_vwap_value), but the reset point is a specific
        date/time constant instead of a recurring calendar boundary - so
        it never resets once started. Data/Time must be constants per the
        manual, so buckets are keyed by the (Data,Time) pair itself,
        lazily created on first use. `last_ts` guards against
        double-accumulating if the same call is evaluated more than once
        within the same bar (e.g. used twice in an expression)."""
        import datetime as _dt
        key = (data, time_val)
        state = self._vwap_date_state.get(key)
        if state is None:
            state = {"pv": Decimal("0"), "vol": Decimal("0"), "last_ts": None}
            self._vwap_date_state[key] = state
        cc = self._current_candle
        if cc is not None and hasattr(cc, "timestamp") and state["last_ts"] != cc.timestamp:
            state["last_ts"] = cc.timestamp
            year, month, day = self.dispatcher._decode_date(data)
            hh, mm = time_val // 100, time_val % 100
            try:
                start_dt = _dt.datetime(year, month, day, hh, mm)
            except ValueError:
                start_dt = None
            if start_dt is not None and cc.timestamp >= start_dt:
                typical = self.dispatcher._typical_price_at(0)
                state["pv"] += typical * self._current_volume
                state["vol"] += self._current_volume
        if state["vol"] == 0:
            return Decimal("0")
        return state["pv"] / state["vol"]

    # BM&F/BMF futures root prefixes (2-3 letters preceding the month+year
    # code) used to best-effort infer IsBMF()/Lote()/etc from the current
    # candle's symbol - manual NTSL (Nelogica) 20.9-20.13 document these
    # as taking no real parameters and there's no real per-instrument
    # metadata table available in a headless backtest, so this is a
    # documented heuristic, not authoritative instrument data.
    _BMF_ROOTS = {
        "win", "ind", "wdo", "dol", "bgi", "ccm", "icf", "sfi",
        "din", "dap", "frp", "ouz", "isp",
    }

    def _current_symbol(self) -> str:
        """The ticker of the symbol this runtime is actually processing
        (the current candle's own `symbol`) - the one asset South Krenak has
        real data for in a given backtest. Used by GetAsset()/
        AssetHasValue()/_eval_member_access to answer multi-asset
        (manual NTSL (Nelogica) 4.4) queries honestly."""
        cc = self._current_candle
        return getattr(cc, "symbol", "") or "" if cc is not None else ""

    def _is_bmf(self) -> bool:
        """IsBMF() - manual NTSL (Nelogica) 20.9. Best-effort heuristic:
        matches the current candle's symbol against known BM&F futures
        root prefixes (WIN, WDO, IND, DOL, etc.) - no real instrument
        segment data available."""
        cc = self._current_candle
        symbol = getattr(cc, "symbol", "") if cc is not None else ""
        prefix = "".join(ch for ch in symbol if ch.isalpha()).lower()
        return any(prefix.startswith(root) for root in self._BMF_ROOTS)

    def _asset_lote(self) -> Decimal:
        """Lote() - manual NTSL (Nelogica) 20.10. No real instrument
        metadata available - heuristic default: 1 for BM&F futures
        (_is_bmf), 100 for the standard B3 equity round lot."""
        return Decimal("1") if self._is_bmf() else Decimal("100")

    def _asset_min_price_increment(self) -> Decimal:
        """MinPriceIncrement() - manual NTSL (Nelogica) 20.11. No real
        instrument metadata available (real B3 tick sizes vary widely per
        contract) - documented flat default of 0.01."""
        return Decimal("0.01")

    def _asset_min_order_increment(self) -> Decimal:
        """MinOrderIncrement() - manual NTSL (Nelogica) 20.12. No real
        instrument metadata available - same documented default as
        MinPriceIncrement (0.01)."""
        return Decimal("0.01")

    def _asset_min_order_qty(self) -> Decimal:
        """MinOrderQty() - manual NTSL (Nelogica) 20.13. No real
        instrument metadata available - documented default of 1."""
        return Decimal("1")

    def _cumulative_realized_pnl(self) -> Decimal:
        """Portfolio-level cumulative realized P&L since the start of the
        backtest - the building block for DailyResult()'s closed-P&L
        component. Reads through ctx.portfolio.realized_pnl (the one
        place fills actually land) when a context is wired up, the same
        real-vs-local branching _get_position() uses; falls back to the
        local Position's own realized_pnl for context-less usage (unit
        tests, CLI)."""
        ctx = self.context
        portfolio = getattr(ctx, "portfolio", None) if ctx is not None else None
        if portfolio is not None and hasattr(portfolio, "realized_pnl"):
            return portfolio.realized_pnl
        return self._local_position.realized_pnl

    def _update_daily_result(self) -> None:
        """Advance DailyResult()'s closed-P&L component by one bar -
        manual NTSL (Nelogica) 14.12. Snapshots the cumulative realized
        P&L at the first bar of each calendar day, then _daily_pnl becomes
        (cumulative - that snapshot) - the same "bucket that resets on a
        calendar boundary" pattern as VWAP's daily bucket (_update_vwap),
        applied to realized P&L instead of price*volume."""
        cc = self._current_candle
        if cc is not None and hasattr(cc, "timestamp"):
            dt = cc.timestamp
            day_key = (dt.year, dt.month, dt.day)
        else:
            day_key = None
        cumulative = self._cumulative_realized_pnl()
        if self._daily_pnl_day != day_key:
            self._daily_pnl_day = day_key
            self._daily_pnl_baseline = cumulative
        self._daily_pnl = cumulative - self._daily_pnl_baseline

    # -----------------------------------------------------------------
    # Expression & Statement Execution
    # -----------------------------------------------------------------

    def _eval_expression(self, node: ExpressionNode) -> RuntimeValue:
        """Evaluate an expression node.

        Args:
            node: The :class:`ExpressionNode` to evaluate.

        Returns:
            The evaluated value.
        """
        if node is None:
            return Decimal("0")

        if isinstance(node, LiteralExpression):
            return self._eval_literal(node)

        if isinstance(node, IdentifierExpression):
            return self._eval_identifier(node)

        if isinstance(node, BinaryExpression):
            return self._eval_binary(node)

        if isinstance(node, UnaryExpression):
            return self._eval_unary(node)

        if isinstance(node, FunctionCallExpression):
            return self._eval_function_call(node)

        if isinstance(node, SeriesAccessExpression):
            return self._eval_series_access(node)

        if isinstance(node, MemberAccessExpression):
            return self._eval_member_access(node)

        if isinstance(node, ArrayAccessExpression):
            return self._eval_array_access(node)

        if isinstance(node, LineIndexExpression):
            return self._eval_line_index(node)

        return Decimal("0")

    # Named-constant values (manual NTSL (Nelogica) 4.7 for colors/
    # feeds/order-side/option-type/order-type; Math_* values are standard
    # mathematical constants). The manual documents these constants by
    # name only, without numeric values, EXCEPT colors (already had real
    # values here) - for order-side/order-type/option-type the numbering
    # below is South Krenak's own internal convention (0-based, in the order
    # the manual lists them), not a documented Profit value; scripts only
    # ever compare/pass the named constant, never a literal number, so
    # this is safe as long as it's used consistently (see SendOrder).
    _COLOR_VALUES: Dict[str, int] = {
        "claqua": 1, "clazulclaro": 2, "clblack": 3, "clpreto": 3,
        "clazul": 4, "clcreme": 5, "clcizescuro": 6, "clfucsia": 7,
        "clciza": 8, "clverde": 9, "clverdelimao": 10,
        "clcizclaro": 11, "clmarrom": 12, "clcizaomedio": 13,
        "clverdeclaro": 14, "clazulmarinho": 15, "clverdeoliva": 16,
        "clpurpura": 17, "clvermelho": 18, "clprata": 19,
        "clteal": 20, "clbranco": 21, "clamarelo": 22,
        "clcinzaescuro": 23, "clcizesclaro": 24, "clcizaoclaro": 25,
        "clcinza": 26, "clcinzaclaro": 28,
        "clcinzamedio": 29, "cllime": 30, "clgreen": 31, "clred": 32,
        "clblue": 33, "clwhite": 34, "clyellow": 36,
        "clsilver": 38, "clnavy": 40,
        "clolive": 41, "clpurple": 42, "clmaroon": 43, "clgray": 44,
        "clfuchsia": 45, "clorange": 47, "clpink": 48,
    }
    _FEED_VALUES: Dict[str, int] = {
        name: i for i, name in enumerate((
            "feedbcb", "feedbmf", "feedbmfsynthetic", "feedbovespa",
            "feedcme", "feeddowjones", "feedeconomic", "feedmetrics",
            "feednasdaq", "feednyse", "feedoxr", "feedvector",
            "feedactivtrades",
        ))
    }
    # Reverse of _FEED_VALUES (int -> canonical feed name) - Asset(Name,
    # Feed) (manual NTSL (Nelogica) 4.4) receives the feed as its
    # already-resolved integer constant, but GetFeed() must hand back a
    # human-readable String, so the AssetRef stores the name, not the code.
    _FEED_NAMES: Dict[int, str] = {v: k for k, v in _FEED_VALUES.items()}
    _ORDER_SIDE_VALUES: Dict[str, int] = {
        "oscompra": 0, "osbuy": 0, "osvenda": 1, "ossell": 1,
    }
    _ORDER_TYPE_VALUES: Dict[str, int] = {
        "otmarket": 0, "otlimit": 1, "otstoplimit": 2,
    }
    _OPTION_TYPE_VALUES: Dict[str, int] = {
        "optcall": 0, "optput": 1,
    }
    # TextPosition of HorizontalLineCustom/LineSegment (manual 18.10): the
    # manual lists only the names, so 0..3 (in the manual's order) is
    # South Krenak's own convention - South Krenak never draws, it only passes the value
    # through to the trace.
    _TEXT_POSITION_VALUES: Dict[str, int] = {
        "tptopleft": 0, "tptopright": 1, "tpbottomleft": 2, "tpbottomright": 3,
    }
    # Standard mathematical constants (manual NTSL (Nelogica) lists the
    # names only). Well-known ones use full precision; the handful of
    # rarely-referenced research constants (Feigenbaum, twin-prime,
    # Meissel-Mertens, Brun's, de Bruijn-Newman, Landau-Ramanujan,
    # Viswanath, Legendre, Ramanujan-Soldner, Erdos-Borwein, Liouville)
    # use standard literature values, unverified against Profit itself
    # (no numeric worked example exists to check against).
    _MATH_VALUES: Dict[str, str] = {
        "math_pi": "3.14159265358979323846",
        "math_sqrt2": "1.41421356237309504880",
        "math_euler": "2.71828182845904523536",
        "math_log2e": "1.44269504088896340736",
        "math_log10e": "0.43429448190325182765",
        "math_ln2": "0.69314718055994530942",
        "math_ln10": "2.30258509299404568402",
        "math_pi_div2": "1.57079632679489661923",
        "math_pi_div4": "0.78539816339744830962",
        "math_1divpi": "0.31830988618379067154",
        "math_2divpi": "0.63661977236758134308",
        "math_2divsqrtpi": "1.12837916709551257390",
        "math_1divsqrt2": "0.70710678118654752440",
        "math_sqrtpi": "1.77245385090551602730",
        "math_eulermascheroni": "0.57721566490153286061",
        "math_phi": "1.61803398874989484820",
        "math_embreetrefethen": "0.70258",
        "math_feigenbaumdelta": "4.66920160910299067185",
        "math_feigenbaumalpha": "2.50290787509589282228",
        "math_twinprime": "0.66016181584686957392",
        "math_meisselmertens": "0.26149721284764278375",
        "math_bbruntwinprimes": "1.90216058310",
        "math_brunquadruples": "0.87058838000",
        "math_bruijnnewman": "0",  # proven in [0, 0.2]; RH implies 0
        "math_catalan": "0.91596559417721901505",
        "math_landauramanujan": "0.76422365358922066299",
        "math_viswanath": "1.13198824",
        "math_legendre": "1.08366",
        "math_ramanujansoldner": "1.45136923488338105028",
        "math_erdosborwein": "1.60669515241529176378",
        "math_liouville": "0.11000100000000000000000100000000000000000000000000000001",
        "math_minint": "-2147483648",
        "math_maxint": "2147483647",
    }

    def _constant_value(self, name: str) -> Decimal:
        """Resolve a named constant (color/feed/order-side/option-type/
        order-type/math) to its real numeric value - see the
        _COLOR_VALUES/_FEED_VALUES/etc. tables above. Falls back to 0 for
        an unrecognized name (should not happen if the lexer already
        classified it as a constant token)."""
        lower = name.lower()
        for table in (
            self._COLOR_VALUES, self._FEED_VALUES, self._ORDER_SIDE_VALUES,
            self._ORDER_TYPE_VALUES, self._OPTION_TYPE_VALUES,
            self._TEXT_POSITION_VALUES,
        ):
            if lower in table:
                return Decimal(str(table[lower]))
        if lower in self._MATH_VALUES:
            return Decimal(self._MATH_VALUES[lower])
        return Decimal("0")

    def _eval_literal(self, node: LiteralExpression) -> RuntimeValue:
        """Evaluate a literal expression."""
        if node.literal_type == TokenType.INTEGER_LITERAL:
            return Decimal(node.value)
        if node.literal_type == TokenType.FLOAT_LITERAL:
            return Decimal(node.value)
        if node.literal_type == TokenType.STRING_LITERAL:
            return node.value
        if node.literal_type in (TokenType.TRUE, TokenType.VERDADEIRO):
            return True
        if node.literal_type in (TokenType.FALSE, TokenType.FALSO):
            return False
        if node.literal_type in (
            TokenType.COLOR_CONST, TokenType.FEED_CONST,
            TokenType.ORDER_SIDE_CONST, TokenType.OPTION_TYPE_CONST,
            TokenType.ORDER_TYPE_CONST, TokenType.MATH_CONST,
            TokenType.TEXT_POSITION_CONST,
        ):
            return self._constant_value(node.value)
        return Decimal("0")

    def _eval_identifier(self, node: IdentifierExpression) -> RuntimeValue:
        """Evaluate an identifier reference."""
        name = node.name
        lower = name.lower()

        # Check built-in series (Open, Close, High, Low, etc.)
        series_names = {
            "open": "open", "abertura": "open",
            "close": "close", "fechamento": "close",
            "high": "high", "maxima": "high",
            "low": "low", "minima": "low",
            "volume": "volume", "quantity": "volume",
            "trades": "trades",
            # Calendar/historical series (indexable like Date[1], Time[1])
            "date": "date", "time": "time",
            "currentdate": "currentdate", "currenttime": "currenttime",
            "dayofmonth": "dayofmonth", "dayofweek": "dayofweek",
            "currentbar": "currentbar", "barcount": "barcount",
            "today": "today", "yesterday": "yesterday",
            "lastcalcdate": "lastcalcdate", "lastcalctime": "lastcalctime",
            "alltimehigh": "alltimehigh", "alltimelow": "alltimelow",
        }
        if lower in series_names:
            # Special handling for currentbar and barcount - they are scalars, not series
            if lower in ("currentbar", "barcount"):
                # These are scalars, not series - return directly
                if lower == "currentbar":
                    # CurrentBar is 0-based index (bar_index)
                    return Decimal(str(self.bar_index))
                elif lower == "barcount":
                    # BarCount is total bars processed (bar_count)
                    return Decimal(str(self.bar_count))
            return self._get_series(series_names[lower]).current

        # Check built-in boolean constants
        if lower in ("true", "verdadeiro"):
            return True
        if lower in ("false", "falso"):
            return False

        # Named constants (colors/feeds/order-side/option-type/order-type/
        # math) - in practice the lexer always classifies these names as
        # their own constant token type (see classify_identifier() in
        # tokens.py), so a bare IdentifierExpression never actually
        # reaches this branch for a real constant name; kept as a
        # defensive fallback using the same value tables as the literal
        # path (_constant_value) instead of subscripting the *_CONSTANTS
        # frozensets directly (they're sets, not dicts - doing that would
        # raise TypeError if this branch were ever reached).
        from .tokens import COLOR_CONSTANTS, FEED_CONSTANTS, MATH_CONSTANTS
        if lower in COLOR_CONSTANTS or lower in FEED_CONSTANTS or lower in MATH_CONSTANTS:
            return self._constant_value(lower)

        # Check variable environment
        val = self.env.lookup(name)
        if val is not None:
            # If it's a SeriesBuffer, return current value
            from .runtime import SeriesBuffer
            if isinstance(val, SeriesBuffer):
                return val.current
            return val

        # Check user-defined functions (no-arg call)
        if lower in self._user_functions:
            return self._call_user_function(self._user_functions[lower], [])

        # Check user-defined procedures (no-arg call)
        if lower in self._user_procedures:
            self._call_user_procedure(self._user_procedures[lower], [])
            return None

        # Check built-in no-arg functions
        from .stdlib import get_signature
        sig = get_signature(name)
        if sig is not None:
            min_args = len(sig.parameters) - sig.optional_params
            if min_args == 0:
                return self.dispatcher.call(name, [])

        return Decimal("0")

    def _eval_binary(self, node: BinaryExpression) -> RuntimeValue:
        """Evaluate a binary expression."""
        left = self._eval_expression(node.left)
        right = self._eval_expression(node.right)
        op = node.operator.type

        # Debug: log the types. Lazy %-style args (not an f-string) so
        # the interpolation itself is skipped whenever DEBUG is
        # disabled (the default - see this module's logging setup),
        # not just the write.
        logger.debug("_eval_binary: left=%s (type=%s), right=%s (type=%s), op=%s", left, type(left), right, type(right), op)

        ld = self._to_decimal(left)
        rd = self._to_decimal(right)

        if op == TokenType.PLUS:
            if isinstance(left, str) or isinstance(right, str):
                return str(left) + str(right)
            return ld + rd
        if op == TokenType.MINUS:
            return ld - rd
        if op == TokenType.STAR:
            return ld * rd
        if op == TokenType.SLASH:
            if rd == Decimal("0"):
                return Decimal("0")
            return ld / rd

        # Relational
        if op == TokenType.EQUAL:
            return ld == rd
        if op == TokenType.NOT_EQUAL:
            return ld != rd
        if op == TokenType.LESS:
            return ld < rd
        if op == TokenType.GREATER:
            return ld > rd
        if op == TokenType.LESS_EQUAL:
            return ld <= rd
        if op == TokenType.GREATER_EQUAL:
            return ld >= rd

        # Logical
        if op == TokenType.AND:
            return self._to_bool(left) and self._to_bool(right)
        if op == TokenType.OR:
            return self._to_bool(left) or self._to_bool(right)

        return Decimal("0")

    def _eval_unary(self, node: UnaryExpression) -> RuntimeValue:
        """Evaluate a unary expression."""
        operand = self._eval_expression(node.operand)
        op = node.operator.type

        if op == TokenType.NOT:
            return not self._to_bool(operand)
        if op == TokenType.MINUS:
            return -self._to_decimal(operand)
        if op == TokenType.PLUS:
            return self._to_decimal(operand)

        return Decimal("0")

    # Argument index (0-based) that is documented as a price Serie for
    # each of these builtins - see _eval_function_call. Canonical copy
    # lives in stdlib next to the signatures it was transcribed from, so
    # SemanticAnalyzer's S014 swapped-argument check and this dispatcher
    # can never drift apart.
    _SERIES_ARG_INDEX = SERIES_ARG_INDEX
    _KNOWN_SERIES_NAMES = KNOWN_SERIES_NAMES

    # Argument indices (0-based) documented as Integer[var] "out"
    # parameters for the candlestick pattern detectors - the callee
    # writes the per-pattern flag back into the caller's own variable.
    # See _eval_function_call.
    _VAR_ARG_INDICES = {
        "c_3whsolds_3blkcrows": (2, 3),
        "c_bulleng_beareng": (1, 2),
        "c_hammer_hangingman": (2, 3),
        "c_morndoji_evedoji": (2, 3),
        "c_mornstar_evestar": (1, 2),
        "c_pierceline_dkcloud": (1, 2),
    }

    # Functions with more than one documented output line, selected via
    # the postfix "|Linha|" syntax (e.g. MACD(26,12,9)|1|) rather than an
    # extra positional argument - see LineIndexExpression / _eval_line_index.
    # Each entry maps to a BuiltinDispatcher method: (args, line) -> Decimal.
    _MULTI_LINE_FUNCTIONS = {
        "macd", "bollingerbands", "dipdim",
        "donchianch", "envelope", "keltnerch", "ichimokucloud", "dtoscillator",
        "didiindex", "kvo", "pivot", "autofibonacci", "darvasbox",
        "linearregressionchannel", "hiloactivator",
    }

    def _build_call_args(self, node: FunctionCallExpression) -> list:
        """Evaluate a function call's arguments, honoring special-cased
        positions (price Serie args, Integer[var] out-params).

        Shared by :meth:`_eval_function_call` and :meth:`_eval_line_index`
        so multi-line calls (``MACD(...)|1|``) get identical argument
        handling to a plain call.
        """
        lower = fold_builtin_name(node.function_name)

        # Highest/Lowest/Media/MediaExp/Summation/StdDevS/RateOfChange take
        # a price Serie argument (Open/High/Low/Close/Volume, OR a
        # user-declared global Var/Input - e.g. MediaExp(14, vTrueRange)
        # to smooth a hand-computed True Range into an ATR). Evaluating
        # that argument like any other expression turns it into today's
        # numeric value before _get_price_series ever sees it -
        # "Highest(Open,5)" and "Highest(High,5)" become indistinguishable
        # and both silently fall back to Close (same for any custom Var:
        # MediaExp(14, vTR) silently computed MediaExp of CLOSE instead of
        # vTR, with no error - confirmed as a real, previously-undetected
        # engine gap while debugging a user's ATR calculation coming out
        # at the price's own magnitude instead of a small range - see
        # the development history's Rodada 34). Pass the bare
        # identifier's NAME through for that one argument position
        # instead of its evaluated value.
        #
        # Global Vars/Inputs already get a same-named entry in
        # self._series every bar (see on_bar()'s "Reuses the same
        # _series storage" comment, feeding Variavel[N] bracket
        # indexing) - _get_price_series/_get_series can resolve ANY such
        # name via that same mechanism, not just the 5 built-in OHLCV
        # ones. Checking self.env.scopes[0] (the outermost/global scope)
        # rather than passing every identifier through unconditionally
        # deliberately excludes locals (User Function parameters, for-
        # loop counters) - those never get pushed into _series and have
        # no meaningful cross-bar history to average over.
        series_idx = self._SERIES_ARG_INDEX.get(lower)
        series_indices = series_idx if isinstance(series_idx, tuple) else (series_idx,)
        var_indices = self._VAR_ARG_INDICES.get(lower, ())
        args = []
        for i, arg_node in enumerate(node.arguments):
            is_series_arg = i in series_indices
            if i in var_indices and isinstance(arg_node, IdentifierExpression):
                # Candlestick Integer[var] output params: pass the raw
                # variable name through unevaluated (its current value
                # doesn't matter - it's write-only here) so the
                # dispatcher can assign the detected pattern flag back
                # into it via self.env.assign(), the same mechanism a
                # normal ":=" assignment statement already uses.
                args.append(_VarRef(arg_node.name))
            elif (
                is_series_arg
                and isinstance(arg_node, IdentifierExpression)
                and (
                    arg_node.name.lower() in self._KNOWN_SERIES_NAMES
                    or arg_node.name.lower() in self.env.scopes[0]
                )
            ):
                args.append(arg_node.name)
            else:
                if is_series_arg and not isinstance(arg_node, IdentifierExpression):
                    # A series-typed argument position got something
                    # other than a bare series/Var name - most often
                    # Serie[N] (SeriesAccessExpression), which evaluates
                    # to a single scalar before this call ever runs.
                    # _get_price_series then has no series name to work
                    # with and silently falls back to Close - the same
                    # silent-wrong-answer trap Rodada 34 fixed for bare
                    # identifiers, just a different AST shape slipping
                    # past it (confirmed against a real user script:
                    # Highest(High[1], N) computed Highest(Close, N)
                    # instead with no error, zeroing out every entry
                    # condition that depended on it). Message text is
                    # the _warn_once dedup key - deliberately excludes
                    # bar-specific data so this fires once per (function,
                    # call site) instead of once per bar.
                    self._warn_once(
                        f"{node.function_name}() recebeu Serie[N] (indice dentro "
                        f"da chamada) no argumento que deveria ser o nome de uma "
                        f"serie. Isso vira um numero antes da chamada acontecer, "
                        f"entao a funcao nao sabe mais qual serie era e usa Close "
                        f"por padrao, sem erro. Se a intencao era 'o resultado de "
                        f"N barras atras', indexe o RESULTADO da funcao, nao o "
                        f"argumento: {node.function_name}(Serie, Periodo)[N] em "
                        f"vez de {node.function_name}(Serie[N], Periodo)."
                    )
                args.append(self._eval_expression(arg_node))
        return args

    def _eval_function_call(self, node: FunctionCallExpression) -> RuntimeValue:
        """Evaluate a function call expression."""
        name = node.function_name
        lower = name.lower()
        args = self._build_call_args(node)

        # User-defined function
        if lower in self._user_functions:
            return self._call_user_function(self._user_functions[lower], args)

        # Built-in
        return self.dispatcher.call(name, args)

    def _eval_line_index(self, node: LineIndexExpression) -> RuntimeValue:
        """Evaluate a multi-line indicator selector (e.g. MACD(...)|1|).

        Falls back to the plain (line-0) call for any function that isn't
        registered in ``_MULTI_LINE_FUNCTIONS`` - a bare index on a
        single-output function is a no-op, matching how the manual only
        documents ``|Linha|`` for indicators that actually have more than
        one output.
        """
        call = node.call
        line = int(self._to_decimal(self._eval_expression(node.index))) if node.index is not None else 0
        if isinstance(call, FunctionCallExpression) and fold_builtin_name(call.function_name) in self._MULTI_LINE_FUNCTIONS:
            args = self._build_call_args(call)
            return self.dispatcher.call_line(call.function_name, args, line)
        # A bare (parenless) multi-line function, e.g. DarvasBox|1| -
        # manual NTSL (Nelogica) 19.40's own worked example never adds
        # parens - the parser hands back a plain IdentifierExpression for
        # `call` in that case (see parser.py's LineIndexExpression
        # construction), not a FunctionCallExpression.
        if isinstance(call, IdentifierExpression) and fold_builtin_name(call.name) in self._MULTI_LINE_FUNCTIONS:
            return self.dispatcher.call_line(call.name, [], line)
        return self._eval_expression(call)

    def _eval_series_access(self, node: SeriesAccessExpression) -> RuntimeValue:
        """Evaluate a series access expression (e.g., Close[1])."""
        if node.base_expression is None:
            # Vetor declarado: nome[i] e o elemento i, nao o historico
            vetor = self.env.lookup(node.series_name)
            if isinstance(vetor, VetorNTSL):
                return vetor[self._indice_do_vetor(vetor, node)]

        offset = self._to_int(self._eval_expression(node.index))

        if node.base_expression is not None:
            return self._eval_expression_history(node.base_expression, offset)

        series_name = node.series_name.lower()

        # Map series names
        series_map = {
            "open": "open", "abertura": "open",
            "close": "close", "fechamento": "close",
            "high": "high", "maxima": "high",
            "low": "low", "minima": "low",
            "volume": "volume", "quantity": "volume",
        }
        mapped = series_map.get(series_name, series_name)

        # Check if it's a variable used as series
        var_val = self.env.lookup(node.series_name)
        if var_val is not None and not isinstance(var_val, SeriesBuffer):
            if offset == 0:
                return var_val
            # Variable history is pushed at the END of each bar (after
            # the script computes that bar's value) in on_bar(), so
            # mid-script the buffer only holds bars 0..N-1 - one behind
            # Open/Close's start-of-bar push. "N bars ago" is therefore
            # the buffer's (N-1)-th most recent entry, not its N-th.
            return self._get_series(series_name).get(offset - 1)

        return self._get_series(mapped).get(offset)

    def _eval_expression_history(self, base: ExpressionNode, offset: int) -> RuntimeValue:
        """Resolve `[offset]` applied directly to an arbitrary expression
        (e.g. ``RSI(14)[1]``, ``TopBottomDetector(3)[2]``) - the common
        real-NTSL idiom of indexing an indicator call without first
        assigning it to a Var.

        There's no pre-existing per-bar buffer for an inline expression
        the way there is for Open/Close or a Var (see _push_series() /
        on_bar()), so one is built here on demand: keyed by `id(base)` -
        the specific AST node for THIS call-site, stable across bars
        since the same parsed tree is walked once per bar and never
        rebuilt - a small ring buffer accumulates the base expression's
        own value once per bar, offset 0 = this bar, offset 1 = the
        previous bar, etc., mirroring Close[N]'s own convention.

        Evaluating `base` fresh is safe to repeat within a bar (e.g. if
        the same call-site's `[N]` is referenced more than once before
        advancing to the next bar): every builtin this can index reads
        only from data already fixed for the bar (OHLCV, a rolling
        window, or - as with TopBottomDetector - state that only
        depends on this bar's own High/Low), so re-evaluating it twice
        in the same bar yields the same value both times, not a second
        state transition.
        """
        key = id(base)
        state = self._expr_history.setdefault(key, {"values": [], "bar": -1})
        if state["bar"] != self.bar_index:
            value = self._to_decimal(self._eval_expression(base))
            state["values"].insert(0, value)
            state["bar"] = self.bar_index
            # Cap retained history - nothing legitimate indexes further
            # back than the runtime's own configured lookback window.
            max_len = max(self.config.max_bars_back, 1)
            if len(state["values"]) > max_len:
                del state["values"][max_len:]
        values = state["values"]
        if 0 <= offset < len(values):
            return values[offset]
        return Decimal("0")

    def _eval_member_access(self, node: MemberAccessExpression) -> RuntimeValue:
        """Evaluate a member access expression (e.g., WDO.close,
        WDO.GetAsset) - manual NTSL (Nelogica) 4.4. Previously this
        ignored `node.object_name` entirely and always resolved the
        member against the CURRENT chart's own series, silently treating
        any `X.close` as plain `Close` regardless of which Asset `X` was
        - a real bug, not just a multi-asset limitation, since even
        `WDO.GetAsset` would have returned Close's value. Now resolves
        `object_name` to its declared AssetRef (see the `Asset(...)`
        builtin) and honors it: series members answer correctly only
        when the AssetRef's ticker matches the symbol South Krenak actually has
        data for in this backtest (_current_symbol) - any OTHER asset
        gets a documented 0, never fabricated data."""
        member = node.member_name.lower()
        series_map = {
            "open": "open", "abertura": "open",
            "close": "close", "fechamento": "close",
            "high": "high", "maxima": "high",
            "low": "low", "minima": "low",
            "volume": "volume",
        }
        asset_val = self.env.lookup(node.object_name)
        if isinstance(asset_val, AssetRef):
            if member == "getasset":
                return asset_val.ticker
            if member == "getfeed":
                return asset_val.feed
            if member in series_map:
                current = self._current_symbol()
                if not current or asset_val.ticker.lower() != current.lower():
                    return Decimal("0")
                return self._get_series(series_map[member]).current
            return Decimal("0")
        # object_name isn't a declared Asset (e.g. a plain variable used
        # with dot-syntax by mistake) - fall back to the previous
        # behavior (resolve the member as a series on the current chart)
        # rather than erroring, so this stays a no-op for any script that
        # never uses the Asset resource at all.
        mapped = series_map.get(member, member)
        return self._get_series(mapped).current

    def _eval_array_access(self, node: ArrayAccessExpression) -> RuntimeValue:
        """Evaluate an array access expression."""
        arr = self.env.lookup(node.array_name)
        if arr is None or not isinstance(arr, list):
            return Decimal("0")
        idx = self._to_int(self._eval_expression(node.index))
        if 0 <= idx < len(arr):
            return arr[idx]
        return Decimal("0")

    # -----------------------------------------------------------------
    # Statement execution
    # -----------------------------------------------------------------

    def _exec_block(self, node: BlockStatement) -> None:
        """Execute a block of statements."""
        for stmt in node.statements:
            if stmt is None:
                continue
            if self.debugger and self.debugger.on_statement:
                self.debugger.on_statement(stmt)
            if self.config.enable_tracing:
                self.trace.append(TraceEntry(
                    bar_index=self.bar_index,
                    node_type=stmt.__class__.__name__,
                    details="",
                ))
            self._exec_statement(stmt)

    def _exec_statement(self, node: StatementNode) -> None:
        """Execute a single statement."""
        if isinstance(node, AssignmentStatement):
            self._exec_assignment(node)
        elif isinstance(node, IfStatement):
            self._exec_if(node)
        elif isinstance(node, ForStatement):
            self._exec_for(node)
        elif isinstance(node, WhileStatement):
            self._exec_while(node)
        elif isinstance(node, RepeatStatement):
            self._exec_repeat(node)
        elif isinstance(node, ExpressionStatement):
            self._eval_expression(node.expression)
        elif isinstance(node, TradingStatement):
            self._exec_trading(node)
        elif isinstance(node, BlockStatement):
            self._exec_block(node)

    def _exec_assignment(self, node: AssignmentStatement) -> None:
        """Execute an assignment statement."""
        if node.target is None:
            return
        value = self._eval_expression(node.value)
        if isinstance(node.target, SeriesAccessExpression):
            # nome[i] := x so existe para vetor; historico e somente leitura
            nome = node.target.series_name or "?"
            vetor = (self.env.lookup(nome) if node.target.base_expression is None
                     else None)
            if not isinstance(vetor, VetorNTSL):
                raise ValueError(f"'{nome}[...] :=': {nome} nao e um vetor (Array) declarado")
            vetor[self._indice_do_vetor(vetor, node.target)] = value
            return
        self.env.assign(node.target.name, value)

    def _exec_if(self, node: IfStatement) -> None:
        """Execute an if statement."""
        condition = self._to_bool(self._eval_expression(node.condition))
        if condition:
            if node.then_branch:
                if isinstance(node.then_branch, BlockStatement):
                    self._exec_block(node.then_branch)
                else:
                    # Single statement (IfStatement, etc.)
                    self._exec_statement(node.then_branch)
        elif node.else_branch:
            if isinstance(node.else_branch, BlockStatement):
                self._exec_block(node.else_branch)
            else:
                # Single statement (IfStatement for elseif chain, etc.)
                self._exec_statement(node.else_branch)

    def _exec_block_bar_scoped(self, node: BlockStatement) -> None:
        """Rodada 64: like _exec_block, but every statement goes through
        _exec_statement_bar_scoped instead of _exec_statement - see that
        method's docstring for why, and _check_same_bar_cover_completion
        for where this gets called a second time in one bar."""
        for stmt in node.statements:
            if stmt is None:
                continue
            if self.debugger and self.debugger.on_statement:
                self.debugger.on_statement(stmt)
            if self.config.enable_tracing:
                self.trace.append(TraceEntry(
                    bar_index=self.bar_index,
                    node_type=stmt.__class__.__name__,
                    details="",
                ))
            self._exec_statement_bar_scoped(stmt)

    def _exec_statement_bar_scoped(self, node: StatementNode) -> None:
        """Rodada 64: on_bar() runs the script body exactly once per
        bar, before _check_same_bar_cover_completion() can close a
        position later in that same bar's processing (see that
        method's docstring) - so "if not HasPosition then ..." has
        already evaluated, and skipped, by the time the position goes
        flat. Confirmed against a real 488-trade Profit Pro export of
        estrategia_A.ntsl (2026-06-23 11:15->11:30):
        a position opens and closes within bar 11:15 there, and the
        very next real entry fills at bar 11:30's open - one bar
        earlier than South Krenak, which only gets to re-check "not
        HasPosition" on bar 11:30's OWN script pass (SinalCompra was
        confirmed still True at 11:15's own close too, directly
        instrumented - this is not a signal/indicator bug, purely a
        timing one).

        This is the entry point used for the script body (on_bar()) AND
        for a deliberate SECOND pass _check_same_bar_cover_completion()
        triggers right after such a same-bar close, letting the script
        react to ITS OWN bar's data a second time - without letting any
        already-executed statement (an assignment, a trading call, a
        loop) fire twice in that same bar:

        - IfStatement conditions are ALWAYS re-evaluated fresh, on
          every visit (cheap, side-effect-free reads by NTSL convention
          - conditions don't place orders or assign variables) - never
          marked/skipped themselves, so a branch that was false on the
          first pass (e.g. "not HasPosition") gets a genuine second
          look if state changed. Only the branch actually TAKEN recurses
          through this same bar-scoped path, so a statement inside a
          branch that fires on the replay is reached for the first time
          this bar and executes normally.
        - Everything else (assignments, trading calls, loops, procedure
          calls, nested blocks) is an atomic, mark-once unit, keyed by
          the statement's own object identity (stable for the whole
          backtest - the AST is built once and walked repeatedly, never
          rebuilt bar-to-bar) in _bar_stmt_executed (reset once per bar
          in on_bar()). The regular _exec_statement dispatcher runs it
          IN FULL, completely unmodified, the first time this exact
          node is reached in a given bar; a later replay sees it
          already marked and skips it outright - a bar counter
          ("n := n + 1") or a loop can only ever contribute once per
          bar, no matter how many times this bar is (re)entered.

        Deliberately does NOT recurse this marking scheme into a loop's
        own body: a ForStatement/WhileStatement/RepeatStatement is
        itself the atomic mark-once unit (matched above), and its body
        runs through the plain, unmodified _exec_block/_exec_statement
        for every iteration, exactly as before this feature exists - a
        for-loop inside a script behaves identically whether or not a
        same-bar replay ever happens elsewhere in that same bar."""
        if isinstance(node, IfStatement):
            condition = self._to_bool(self._eval_expression(node.condition))
            if condition:
                if node.then_branch:
                    if isinstance(node.then_branch, BlockStatement):
                        self._exec_block_bar_scoped(node.then_branch)
                    else:
                        self._exec_statement_bar_scoped(node.then_branch)
            elif node.else_branch:
                if isinstance(node.else_branch, BlockStatement):
                    self._exec_block_bar_scoped(node.else_branch)
                else:
                    self._exec_statement_bar_scoped(node.else_branch)
            return
        if id(node) in self._bar_stmt_executed:
            return
        self._bar_stmt_executed.add(id(node))
        self._exec_statement(node)

    def _exec_for(self, node: ForStatement) -> None:
        """Execute a for loop."""
        var_name = node.loop_var
        start = self._to_int(self._eval_expression(node.start))
        end = self._to_int(self._eval_expression(node.end))
        is_downto = node.is_downto

        self.env.declare(var_name, Decimal(str(start)))

        if is_downto:
            current = start
            while current >= end:
                self.env.assign(var_name, Decimal(str(current)))
                if node.body:
                    if isinstance(node.body, BlockStatement):
                        self._exec_block(node.body)
                    else:
                        self._exec_statement(node.body)
                current -= 1
        else:
            current = start
            while current <= end:
                self.env.assign(var_name, Decimal(str(current)))
                if node.body:
                    if isinstance(node.body, BlockStatement):
                        self._exec_block(node.body)
                    else:
                        self._exec_statement(node.body)
                current += 1

    def _exec_while(self, node: WhileStatement) -> None:
        """Execute a while loop."""
        while self._to_bool(self._eval_expression(node.condition)):
            if node.body:
                if isinstance(node.body, BlockStatement):
                    self._exec_block(node.body)
                else:
                    self._exec_statement(node.body)

    def _exec_repeat(self, node: RepeatStatement) -> None:
        """Execute a repeat-until loop."""
        while True:
            if node.body:
                if isinstance(node.body, BlockStatement):
                    self._exec_block(node.body)
                else:
                    self._exec_statement(node.body)
            if self._to_bool(self._eval_expression(node.condition)):
                break

    def _exec_trading(self, node: TradingStatement) -> None:
        """Execute a trading statement (BuyAtMarket, etc.)."""
        # Already handled via function call in dispatcher
        self._eval_function_call(node.call)

    # -----------------------------------------------------------------
    # User-defined functions
    # -----------------------------------------------------------------

    def _call_user_function(self, func: FunctionDeclaration, args: List[RuntimeValue]) -> RuntimeValue:
        """Call a user-defined function."""
        self.env.push_scope()

        for param, val in zip(func.parameters, args):
            self.env.declare(param.name, val)

        for lv in func.local_vars:
            self.env.declare(lv.name, self._default_for_type(lv))

        # Declare the function name as a local variable for return value assignment
        # (In NTSL, the function name acts as a local variable that holds the return value)
        self.env.declare(func.name.lower(), Decimal("0"))

        if func.body is not None:
            self._exec_block(func.body)

        # Read return value from function-scoped variable with same name
        # Must do this BEFORE popping the scope
        # The function name is case-insensitive, use lowercased key
        return_val = self.env.lookup(func.name.lower()) or Decimal("0")

        self.env.pop_scope()
        return return_val

    def _call_user_procedure(self, proc: ProcedureDeclaration, args: List[RuntimeValue]) -> None:
        """Call a user-defined procedure."""
        self.env.push_scope()

        for param, val in zip(proc.parameters, args):
            self.env.declare(param.name, val)

        for lv in proc.local_vars:
            self.env.declare(lv.name, self._default_for_type(lv))

        if proc.body is not None:
            self._exec_block(proc.body)

        self.env.pop_scope()

    # -----------------------------------------------------------------
    # Order management
    # -----------------------------------------------------------------

    def _get_position(self):
        """Return the authoritative :class:`Position` for this runtime's
        symbol.

        Uses the real portfolio position when a context is wired up -
        the only place fills actually land, so this can never disagree
        with the account. Falls back to a locally-owned Position for
        context-less usage (unit tests, the CLI), applying fills through
        the exact same :meth:`Position.apply_fill` logic either way -
        one implementation of position accounting, not two.

        Reads through ``portfolio.get_position(symbol)`` - the one method
        every portfolio-like object in this codebase implements (the real
        Portfolio, and the backtesting.py-backed adapter's
        BacktestingPortfolio) - rather than reaching into
        ``portfolio.position_manager``, which only the real Portfolio has.
        Whatever comes back (a real Position, None, or a minimal
        quantity/avg_entry_price object) is normalized into the same
        Position value object, so callers never special-case the shape.
        """
        from ..execution.position import Position, PositionSide

        ctx = self.context
        portfolio = getattr(ctx, "portfolio", None) if ctx is not None else None
        if portfolio is not None:
            data = getattr(ctx, "data", None)
            symbol = "WDO"
            if data is not None and getattr(data, "symbols", None):
                symbol = data.symbols[0]
            raw = portfolio.get_position(symbol)
            if isinstance(raw, Position):
                return raw
            qty = getattr(raw, "quantity", Decimal("0")) if raw is not None else Decimal("0")
            if qty > 0:
                side = PositionSide.LONG
            elif qty < 0:
                side = PositionSide.SHORT
            else:
                side = PositionSide.FLAT
            return Position(
                symbol=symbol,
                side=side,
                quantity=abs(qty),
                avg_entry_price=getattr(raw, "avg_entry_price", Decimal("0")) if raw is not None else Decimal("0"),
            )
        return self._local_position

    def _get_pending_orders(self) -> List[Any]:
        """Return the real pending (unfilled limit/stop) orders - the
        execution engine's broker when a context is wired up, otherwise
        the local PendingOrder queue (see _process_pending_orders()).
        Previously context-less usage (unit tests, CLI) always reported
        no pending orders because Limit/Stop orders filled instantly
        instead of resting - see PendingOrder's docstring for that bug."""
        ctx = self.context
        if ctx is not None and getattr(ctx, "execution_engine", None) is not None:
            return list(ctx.execution_engine.pending_orders)
        return list(self._pending_orders)

    def _get_broker_trades(self) -> List[Any]:
        """Return EVERY open backtesting.py Trade backing the current
        position, if the wired-up execution engine exposes them.

        SetStopLoss/SetProfitTarget/TrailingStop are implemented on top
        of backtesting.py's native Trade.sl/Trade.tp (writable properties
        that create/replace a contingent stop/limit order, evaluated
        intrabar with SL-before-TP priority by the vendor broker itself -
        see the backtesting.py bridge (not in this repository)). Context-less usage and
        execution-engine backends without a vendor broker have nothing to
        attach a stop to, so this returns [] and the callers no-op.

        Returns the whole list, not trades[-1]. NTSL has ONE position
        with ONE average price and ONE protective level; backtesting.py
        represents that same position as N separate Trade objects once a
        script pyramids (a grid scaling into six levels holds six of
        them). Attaching the stop to the last one alone left the other
        five contracts completely unprotected while the backtest
        displayed a risk that did not exist - see "Rodada 44" in
        the development history. Callers derive the level from
        the POSITION's average entry price and write it to every trade,
        so all contracts exit together at the single price NTSL means.
        """
        ctx = self.context
        ee = getattr(ctx, "execution_engine", None) if ctx is not None else None
        broker = getattr(ee, "broker", None)
        trades = getattr(broker, "trades", None)
        if not trades:
            return []
        return list(trades)

    def _set_stop_loss(self, points: Decimal) -> None:
        """NTSL SetStopLoss(points): protective exit `points` away from
        the average entry price, on the losing side. With a real broker
        Trade attached, uses its native sl. Otherwise (context-less path
        - unit tests, CLI, the equivalence harness) tracks the level
        itself and enforces it in _process_local_stops() - previously a
        silent no-op there."""
        trades = self._get_broker_trades()
        if trades:
            pos = self._get_position()
            if pos.is_flat:
                return
            entry = pos.avg_entry_price
            level = float(entry - points) if pos.is_long else float(entry + points)
            for trade in trades:
                trade.sl = level
            return
        pos = self._local_position
        if pos.is_flat:
            return
        entry = pos.avg_entry_price
        self._local_stop_loss = (entry - points) if pos.is_long else (entry + points)

    def _set_profit_target(self, points: Decimal) -> None:
        """NTSL SetProfitTarget(points): profit-taking exit `points` away
        from the average entry price, on the winning side. See
        _set_stop_loss for the local-path fallback."""
        trades = self._get_broker_trades()
        if trades:
            pos = self._get_position()
            if pos.is_flat:
                return
            entry = pos.avg_entry_price
            level = float(entry + points) if pos.is_long else float(entry - points)
            for trade in trades:
                trade.tp = level
            return
        pos = self._local_position
        if pos.is_flat:
            return
        entry = pos.avg_entry_price
        self._local_take_profit = (entry + points) if pos.is_long else (entry - points)

    def _trailing_stop(self, trigger: Decimal, distance: Decimal) -> None:
        """NTSL TrailingStop(trigger, distance): once price has moved
        `trigger` points in favor of the position, maintain a stop
        `distance` points behind the current price - ratcheting only in
        the favorable direction, never loosening. See _set_stop_loss for
        the local-path fallback."""
        trades = self._get_broker_trades()
        if trades:
            pos = self._get_position()
            if pos.is_flat:
                return
            entry = pos.avg_entry_price
            current = self._current_close
            # One ratchet for the whole position, computed from its
            # average entry, then written to every open trade - see
            # _get_broker_trades(). Comparing against the existing level
            # keeps the "never loosens" guarantee; the trades all carry
            # the same level, so reading the first is enough.
            existing = trades[0].sl
            if pos.is_long:
                if current - entry < trigger:
                    return
                new_stop = current - distance
                if existing is not None and new_stop <= Decimal(str(existing)):
                    return
            else:
                if entry - current < trigger:
                    return
                new_stop = current + distance
                if existing is not None and new_stop >= Decimal(str(existing)):
                    return
            for trade in trades:
                trade.sl = float(new_stop)
            return

        pos = self._local_position
        if pos.is_flat:
            return
        entry = pos.avg_entry_price
        current = self._current_close
        if pos.is_long:
            if current - entry < trigger:
                return
            new_stop = current - distance
            if self._local_stop_loss is None or new_stop > self._local_stop_loss:
                self._local_stop_loss = new_stop
        else:
            if entry - current < trigger:
                return
            new_stop = current + distance
            if self._local_stop_loss is None or new_stop < self._local_stop_loss:
                self._local_stop_loss = new_stop

    # Read-only views over _get_position(), kept for backward compatibility
    # (terminal.py, tests) - none of these are stored/mutated state, so
    # there is nothing left to drift out of sync with the real position.
    @property
    def _position_side(self) -> Optional[str]:
        pos = self._get_position()
        if pos.is_flat:
            return None
        return "buy" if pos.is_long else "sell"

    @property
    def _position_size(self) -> Decimal:
        return self._get_position().quantity

    @property
    def _entry_price(self) -> Optional[Decimal]:
        pos = self._get_position()
        return None if pos.is_flat else pos.avg_entry_price

    @property
    def _buy_lots(self) -> int:
        pos = self._get_position()
        return int(pos.quantity) if pos.is_long else 0

    @property
    def _sell_lots(self) -> int:
        pos = self._get_position()
        return int(pos.quantity) if pos.is_short else 0

    @property
    def _buy_price(self) -> Optional[Decimal]:
        pos = self._get_position()
        return pos.avg_entry_price if pos.is_long else None

    @property
    def _sell_price(self) -> Optional[Decimal]:
        pos = self._get_position()
        return pos.avg_entry_price if pos.is_short else None

    @contextmanager
    def suppressed_orders(self) -> Iterator[None]:
        """Run script logic (indicators, Vars, signal conditions) with
        every _place_order/_close_position call reduced to a no-op -
        nothing reaches any broker, real or local.

        Exists for warmup replays that feed real historical bars through
        on_bar() purely to seed indicator state (see
        NTSLStrategyAdapter._warmup_ntsl_runtime in the backtesting.py bridge (not in this repository)).
        Root cause this fixes: when a context-connected runtime is warmed
        up this way, _place_order's orders reach backtesting.py's broker
        queue (broker.new_order()), but that broker's own fill mechanism
        (_Broker.next()/_process_orders()) only runs inside
        backtesting.py's own main loop - never during Strategy.init(),
        where the warmup replay happens. Every order submitted during
        warmup was sitting unfilled, invisible to _get_position(), so
        every ClosePosition() call in the same warmup replay saw a
        perpetually-flat position and silently dropped the exit signal -
        then ALL of warmup's un-closed entries got flushed in a single
        batch the instant the main loop's first broker.next() ran,
        landing on the same synthetic bar/price and producing duplicate
        Trade objects (confirmed via targeted instrumentation - see
        the development history's "Rodada 22.1" section).
        Suppressing submission during warmup means the broker never sees
        those orders at all, so this class of corruption cannot occur -
        validated by comparing the resulting fill sequence bar-for-bar,
        price-for-price against the context-less local runtime path,
        which never depended on a broker to begin with (50/50 fills
        matched exactly, zero deltas).
        """
        previous = self._orders_suppressed
        self._orders_suppressed = True
        try:
            yield
        finally:
            self._orders_suppressed = previous

    def _place_order(
        self,
        side: str,
        quantity: Decimal,
        price: Decimal,
        *,
        order_type: str = "market",
        limit_price: Optional[Decimal] = None,
        stop_price: Optional[Decimal] = None,
        tags: Optional[List[str]] = None,
    ) -> None:
        """Place a trading order.

        Args:
            side: "buy" or "sell".
            quantity: Order quantity.
            price: Execution price.
            tags: Passed through to the Order/broker order for callers
                that need to identify the order later - see
                _cover_position()'s "cover" tag and its cancellation in
                on_bar() once the position it covers goes flat.
        """
        logger.info(f"ORDER: {side.upper()} qty={quantity} @ {price} | bar={self.bar_index}")
        position_logger.info(f"Order placed: {side} {quantity} @ {price} (bar={self.bar_index})")

        if self._orders_suppressed:
            # See suppressed_orders() - reaches neither the real broker
            # nor the local pending-order book.
            position_logger.info(
                f"Order SUPPRESSED (suppressed_orders active): {side} {quantity} @ {price} (bar={self.bar_index})"
            )
        elif not self._orders_allowed_by_window():
            # Outside RuntimeConfig's Intervalo de Execucao, or inside
            # its Intervalo de Suspensao (manual NTSL (Nelogica)
            # 10.5) - the strategy isn't paused, it just doesn't get to
            # send a NEW order this bar. Resting orders placed earlier
            # are unaffected (still checked normally in
            # _process_pending_orders()).
            position_logger.info(
                f"Order REJECTED (outside execution window / inside suspension window): "
                f"{side} {quantity} @ {price} (bar={self.bar_index})"
            )
        # Submit order to execution engine if context is available
        elif self.context and hasattr(self.context, 'execution_engine') and self.context.execution_engine:
            from ..execution.orders import (
                market_buy, market_sell, limit_buy, limit_sell,
                stop_buy, stop_sell, stop_limit_buy, stop_limit_sell,
            )

            symbol = self.context.data.symbols[0] if self.context.data.symbols else "WDO"
            order_tags = list(tags) if tags else []

            if order_type in ("limit", "stop") and not tags:
                # Rodada 61: manual NTSL (Nelogica) 10.4 - "Ordens que aumentem a
                # exposicao para o mercado e foram enviadas ao final de
                # um candle e que nao forem executadas ate o final do
                # candle seguinte serao canceladas ou editadas quando o
                # proximo candle finalizar, de acordo com a estrategia do
                # usuario." A plain entry order (BuyStop/SellStop/
                # SellShortStop/*Limit - NOT a Cover order, those are
                # tracked separately above) had no such handling at all:
                # only _cover_position() replaced a stale same-role
                # order before resting a new one. A script that re-issues
                # its entry order every bar it wants one live (the
                # ordinary, manual-documented way to keep it re-priced -
                # this strategy recomputes its stop-entry price from
                # each bar's own Low) instead queued a BRAND NEW resting
                # order alongside every earlier bar's still-unfilled one.
                # Reproduced for real (estrategia_E.ntsl, WIN
                # 15min, 2026-04-23 11:45-13:15): a SellShortStop
                # reissued every bar while a retest condition held
                # pyramided a short from 1 to 8 contracts as each bar's
                # own resting stop independently triggered later, instead
                # of only ever having ONE live entry order at a time -
                # confirmed against a real Profit Pro replay of the exact
                # same script/day/data, which shows no such accumulation.
                if not self._entry_claimed_this_bar:
                    engine = getattr(self.context, "execution_engine", None)
                    if engine is not None and hasattr(engine, "cancel_entry_orders"):
                        engine.cancel_entry_orders()
                    self._entry_claimed_this_bar = True
                order_tags = ["entry"]

            if order_type == "limit":
                fn = limit_buy if side == "buy" else limit_sell
                order = fn(symbol=symbol, quantity=quantity, limit_price=limit_price or price, tags=order_tags)
            elif order_type == "stop":
                # A supplied Limit is a genuine execution cap even when it
                # equals the trigger (manual NTSL (Nelogica) 14.6) - dropping it
                # whenever the two matched turned BuyStop(Close, Close)
                # into an uncapped stop that fills at any price the bar
                # reached, taking gap trades Profit Pro would not fill.
                if limit_price is not None and stop_price is not None:
                    fn = stop_limit_buy if side == "buy" else stop_limit_sell
                    order = fn(symbol=symbol, quantity=quantity, stop_price=stop_price, limit_price=limit_price, tags=order_tags)
                else:
                    fn = stop_buy if side == "buy" else stop_sell
                    order = fn(symbol=symbol, quantity=quantity, stop_price=stop_price or price, tags=order_tags)
            else:
                fn = market_buy if side == "buy" else market_sell
                order = fn(symbol=symbol, quantity=quantity, tags=order_tags)
            self.context.execution_engine.submit_order(order)
            # Deliberately NOT updating any local state here: position
            # queries (_get_position) read the real portfolio, which will
            # reflect this order only once/if the broker actually fills
            # it - a rejected order must not make the strategy believe
            # it holds a position it doesn't.
        else:
            # No execution context: queue on the local pending-order book
            # instead of filling on the spot - see PendingOrder /
            # _process_pending_orders(). Market orders used to fill
            # INSTANTLY here, within the same bar the script decided to
            # trade (using that bar's own Close) - a look-ahead bug: the
            # manual is explicit that an order can only reach the market
            # starting from the NEXT bar ("so sabemos que um candle foi
            # finalizado quando o proximo iniciar"), confirmed against a
            # real Profit Pro trade log (22/24 matched trades filled
            # ~60-62s - one M1 bar - later than South Krenak did). Limit/Stop
            # orders had the same "fills immediately regardless of price"
            # bug, fixed the same way, in an earlier round.
            self._pending_orders.append(PendingOrder(
                side=side, quantity=quantity, order_type=order_type,
                limit_price=limit_price, stop_price=stop_price,
            ))
            position_logger.info(f"Pending {order_type} order queued: {side} {quantity} (bar={self.bar_index})")

        if self.debugger and self.debugger.on_order:
            self.debugger.on_order(side, quantity)

        if self.config.enable_tracing:
            self.trace.append(TraceEntry(
                bar_index=self.bar_index,
                node_type="Order",
                details=f"{side} {quantity}@{price}",
            ))

    def _warn_once(self, mensagem: str) -> None:
        """Guarda um aviso nao-fatal, sem repetir. Entregue no resultado
        do backtest (ver NTSLBacktestAdapter e /api/ntsl/backtest)."""
        if mensagem not in self.warnings:
            self.warnings.append(mensagem)
            logger.warning("NTSL: %s", mensagem)

    def _cancel_pending_orders(self) -> int:
        """Cancel every resting order this strategy has working.

        One implementation shared by the CancelPendingOrders builtin
        (manual NTSL (Nelogica) 14.10) and by ClosePosition/ReversePosition,
        whose documented contract begins with exactly this step
        (14.11 / 14.21: "cancela todas ordens enviadas ate o momento de
        sua chamada, no fluxo atual de execucao, e as ordens abertas.
        Apos confirmacao do cancelamento das ordens, sera enviada uma
        ordem para fechar/reverter a posicao").

        Prefers the execution engine's cancel_pending_orders() (spares
        an open trade's contingent SL/TP bracket) and falls back to
        cancel_all_orders() for engines that predate it. The local
        context-less queue is cleared either way.
        """
        cancelled = 0
        ctx = self.context
        engine = getattr(ctx, "execution_engine", None) if ctx is not None else None
        if engine is not None:
            # Havia ordem de PROTECAO no livro antes de cancelar? Se sim,
            # e o script recolocar outra nesta mesma barra, o resultado
            # deste backtest nao vale no Profit - ver _cover_position().
            # `tag` (singular) e o atributo do wrapper em
            # the backtesting.py bridge (not in this repository); `tags` (lista) e o do Order
            # canonico em engine/execution/orders.py - sem checar os
            # dois, essa deteccao nunca disparava no pipeline canonico.
            try:
                if any(
                    getattr(o, "tag", None) == "cover" or "cover" in (getattr(o, "tags", None) or ())
                    for o in engine.pending_orders
                ):
                    self._cover_cancelled_this_bar = True
            except AttributeError:
                pass
            fn = getattr(engine, "cancel_pending_orders", None) or getattr(engine, "cancel_all_orders", None)
            if fn is not None:
                cancelled = fn() or 0
        cancelled += len(self._pending_orders)
        self._pending_orders.clear()
        # Every cover order this strategy had working just got cancelled
        # above (cancel_pending_orders/cancel_all_orders don't spare
        # them) - _resting_cover_orders must agree with the real book.
        self._resting_cover_orders = {}
        return cancelled

    def _close_position(self) -> None:
        """Close the current position by submitting an opposite order
        sized to the REAL current position (not a locally-remembered
        quantity), so it fully closes even after pyramiding.

        Cancels the strategy's resting orders first - ClosePosition is
        documented to do that before it sends anything (manual NTSL (Nelogica)
        14.11). Skipping it let a grid's still-working entry limits
        outlive the close and fill on a later bar, re-opening a position
        the script had already decided to be out of: a minimal repro
        (BuyAtMarket + BuyLimit far below, ClosePosition three bars
        later, no further decisions) produced a second, entirely
        unrequested position 13 bars after the close (see "Rodada 44" in
        the development history).
        """
        pos = self._get_position()

        if self._orders_suppressed:
            # See suppressed_orders(). Nothing is touched during the
            # warmup replay - not the book, not the position.
            position_logger.info(
                f"Close SUPPRESSED (suppressed_orders active): qty={pos.quantity} (bar={self.bar_index})"
            )
            return

        # Cancel BEFORE the flat check: a grid whose position was just
        # taken out by its own target still has entry orders working,
        # and an end-of-session ClosePosition has to clear them too or
        # they re-enter after the session is over.
        self._cancel_pending_orders()

        if pos.is_flat:
            return

        qty = pos.quantity
        side = "sell" if pos.is_long else "buy"
        label = "LONG" if pos.is_long else "SHORT"

        if not self._orders_allowed_by_window():
            # Same Intervalo de Execucao/Suspensao gate as
            # _place_order() - "nenhuma nova ordem sera enviada" (docs/
            # ntsl/manual NTSL (Nelogica) 10.5) applies to a script-initiated
            # ClosePosition too, not just entries. A strategy that
            # wants positions force-closed during a suspension window
            # regardless should enable RuntimeConfig.
            # suspension_window_flatten instead of relying on its own
            # ClosePosition() call.
            position_logger.info(
                f"Close REJECTED (outside execution window / inside suspension window): "
                f"{label} qty={qty} (bar={self.bar_index})"
            )
            return

        if self.context and hasattr(self.context, 'execution_engine') and self.context.execution_engine:
            from ..execution.orders import market_buy, market_sell

            symbol = self.context.data.symbols[0] if self.context.data.symbols else "WDO"
            order = (market_sell if side == "sell" else market_buy)(symbol=symbol, quantity=qty)
            logger.info(f"CLOSE {label}: qty={qty} @ {self._current_close}")
            position_logger.info(f"Closed {label} position: {qty} @ {self._current_close}")
            self.context.execution_engine.submit_order(order)
        else:
            # No execution context: queue like any other market order -
            # fills on the NEXT bar's Open, not this bar's Close (same
            # look-ahead fix as _place_order's local branch, see
            # PendingOrder/_process_pending_orders()). The quantity is
            # captured now, against the REAL position size at the moment
            # ClosePosition() was called - not re-derived when the order
            # actually fills next bar.
            logger.info(f"CLOSE {label} queued: qty={qty} (bar={self.bar_index})")
            position_logger.info(f"Pending market close queued: {side} {qty} (bar={self.bar_index})")
            self._pending_orders.append(PendingOrder(
                side=side, quantity=qty, order_type="market",
                limit_price=None, stop_price=None,
            ))

    def register_fill_callback(self, callback: Callable[["FillEvent"], None]) -> None:
        """Register a callback invoked on every order fill on the LOCAL
        (context-less) position path - see FillEvent. Used by the
        equivalence test harness (tests/equivalence/) to build a real
        trade log without reaching into internal state."""
        self._on_fill_callbacks.append(callback)

    def _emit_fill(self, side: str, quantity: Decimal, price: Decimal, realized_pnl: Decimal) -> None:
        """Notify every registered fill callback - see FillEvent /
        register_fill_callback()."""
        if not self._on_fill_callbacks:
            return
        cc = self._current_candle
        event = FillEvent(
            bar_index=self.bar_index,
            timestamp=getattr(cc, "timestamp", None),
            side=side,
            quantity=quantity,
            price=price,
            realized_pnl=realized_pnl,
        )
        for cb in self._on_fill_callbacks:
            cb(event)

    def _process_pending_orders(self) -> None:
        """Check every resting Limit/Stop order (local execution path -
        see PendingOrder) against the CURRENT bar's High/Low/Open,
        filling any the market actually reached. Runs once per bar,
        BEFORE that bar's script body executes - the same sequencing a
        real resting order follows (it fills as new price data arrives,
        and the strategy then reacts to the result on this same bar).

        Market orders always fill here, unconditionally, at this bar's
        Open - they were queued during the PREVIOUS bar's script
        execution (see _place_order/_close_position), so this is the
        first bar the market could possibly have known about them,
        matching the manual's own timing rule (manual NTSL (Nelogica)
        ~line 1368) and a real Profit Pro trade log (see PendingOrder).

        Limit/Stop fill price: the requested price, UNLESS the bar
        opened already through it (a gap), in which case the order
        couldn't have gotten a better fill than the open - standard
        backtesting convention (matches e.g. backtesting.py's own Limit
        order handling).

        At most one Limit/Stop order fills per bar (Rodada 29). A
        single 1-minute OHLC bar can't tell us the true order in which
        the market touched two different resting orders' levels - and
        this runtime tracks a single position per symbol, so a second
        conditional fill in the same bar would act on a position that
        may have just changed underneath it (e.g. a manual
        SellShortStop+SellShortLimit bracket both touched in one bar
        would otherwise fill BOTH, closing the position and then
        immediately opening a phantom one in the other direction).
        Deferring the second order to the next bar mirrors
        _process_local_stops()'s existing "only the first of
        stop/target fires per bar" rule, generalized here to any pair
        of resting Limit/Stop orders. Market orders are exempt - they
        fill unconditionally (queued the previous bar, not racing
        anything) and never trigger this deferral themselves."""
        if not self._pending_orders:
            return
        high, low, open_ = self._current_high, self._current_low, self._current_open
        still_pending: List[PendingOrder] = []
        conditional_filled_this_bar = False
        for order in self._pending_orders:
            fill_price = None
            if order.order_type == "market":
                fill_price = open_
            elif conditional_filled_this_bar:
                still_pending.append(order)
                continue
            elif order.order_type == "limit":
                if order.side == "buy" and low <= order.limit_price:
                    fill_price = min(open_, order.limit_price)
                elif order.side == "sell" and high >= order.limit_price:
                    fill_price = max(open_, order.limit_price)
            else:  # "stop"
                if order.side == "buy" and high >= order.stop_price:
                    fill_price = max(open_, order.stop_price)
                elif order.side == "sell" and low <= order.stop_price:
                    fill_price = min(open_, order.stop_price)

            if fill_price is None:
                still_pending.append(order)
                continue

            if order.order_type != "market":
                conditional_filled_this_bar = True

            realized = self._realized_pnl_for_fill(order.side, fill_price, order.quantity)
            self._local_position.apply_fill(order.quantity, fill_price, order.side, realized_pnl=realized)
            position_logger.info(
                f"Pending {order.order_type} order filled: {order.side} {order.quantity} @ {fill_price} "
                f"(bar={self.bar_index})"
            )
            self._emit_fill(order.side, order.quantity, fill_price, realized)
        self._pending_orders = still_pending

    def _process_local_stops(self) -> None:
        """Enforce a local SetStopLoss/SetProfitTarget/TrailingStop level
        (context-less path only) against the CURRENT bar's High/Low/
        Open, closing the position at the stop/target price if touched.
        Runs once per bar, right after _process_pending_orders() and
        before the script body executes - same sequencing, same "fills
        as new price data arrives, then the strategy reacts" logic.
        Stop-loss is checked before take-profit when both could trigger
        on the same bar (matches the SL-before-TP priority the vendor
        broker itself uses on the real execution-engine path - see
        _set_stop_loss's docstring)."""
        pos = self._local_position
        if pos.is_flat:
            self._local_stop_loss = None
            self._local_take_profit = None
            return

        high, low, open_ = self._current_high, self._current_low, self._current_open
        side = "sell" if pos.is_long else "buy"
        fill_price = None
        if pos.is_long:
            if self._local_stop_loss is not None and low <= self._local_stop_loss:
                fill_price = min(open_, self._local_stop_loss)
            elif self._local_take_profit is not None and high >= self._local_take_profit:
                fill_price = max(open_, self._local_take_profit)
        else:
            if self._local_stop_loss is not None and high >= self._local_stop_loss:
                fill_price = max(open_, self._local_stop_loss)
            elif self._local_take_profit is not None and low <= self._local_take_profit:
                fill_price = min(open_, self._local_take_profit)

        if fill_price is None:
            return

        qty = pos.quantity
        realized = self._realized_pnl_for_fill(side, fill_price, qty)
        self._local_position.apply_fill(qty, fill_price, side, realized_pnl=realized)
        position_logger.info(f"Local stop/target hit: {side} {qty} @ {fill_price} (bar={self.bar_index})")
        self._emit_fill(side, qty, fill_price, realized)
        self._local_stop_loss = None
        self._local_take_profit = None

    def _process_session_end_flatten(self) -> None:
        """Optional (RuntimeConfig.flatten_at_session_end) - forces any
        open position flat once a bar's clock time reaches
        session_end_time, mirroring Profit Pro's "Zerar Posicao"
        platform setting (manual NTSL (Nelogica) ~line 1446). Off by
        default - see RuntimeConfig.

        Runs AFTER the script body each bar (unlike
        _process_pending_orders/_process_local_stops, which run before
        it) - the script's own logic for this bar gets to run first;
        this is a platform-enforced liquidation layered on top, not
        something the strategy itself decided. Fills immediately, at
        this bar's Close (not deferred to the next bar's Open like an
        ordinary market order - a forced session-end closeout happens
        at the cutoff itself, not one bar later)."""
        if not self.config.flatten_at_session_end:
            return
        hhmm = self._current_bar_hhmm()
        if hhmm is None or hhmm < self.config.session_end_time:
            return
        self._force_flatten_at_close("Session-end flatten (Zerar Posicao)")

    def _current_bar_hhmm(self) -> Optional[int]:
        """Current bar's clock time as HHMM, or None if unavailable
        (e.g. daily/weekly bars with no intraday timestamp component)."""
        cc = self._current_candle
        if cc is None or not hasattr(cc, "timestamp"):
            return None
        return cc.timestamp.hour * 100 + cc.timestamp.minute

    def _force_flatten_at_close(self, reason: str) -> None:
        """Force any open position flat, shared by every "Zerar
        Posicao"-style platform-enforced liquidation (session-end,
        execution-window-end, suspension-window-start). No-op if
        already flat.

        Cancels resting orders first, same reasoning as _close_position
        (Rodada 44): a working entry/protective order left behind by
        this forced close could refill later and reopen a position the
        platform had just liquidated.

        Uses self._get_position() (real broker when a context is wired
        up, local bookkeeping otherwise) rather than always touching
        self._local_position directly - that field is a shadow of the
        real portfolio when an execution_engine is attached, and was
        never wired to it, so flattening it left the REAL position (the
        one backtesting.py's broker and every other order in this file
        actually reads/writes) untouched: this flag was a no-op through
        the backtesting.py bridge used by /api/ntsl/backtest until this
        fix (confirmed with real WIN data, a position that should have
        closed at session end instead carried across the day boundary).

        Skips entirely during suppressed_orders() (see _place_order/
        _close_position, which already do the same) - a multi-day real
        warm-up prefix crosses this same session-end clock time once per
        warmup day, and this used to submit a real order into the broker
        on every single one of those crossings from inside init(), before
        _Broker.next() has ever run (broker.trades stays empty the whole
        time - Rodada 22.2). Each such order queues without ever being
        seen as filled by position bookkeeping, so this fired again on
        every subsequent bar for the rest of the warmup, unboundedly
        growing the broker's pending-order queue - the backtest never
        appearing to finish was this, not a true infinite loop.
        """
        if self._orders_suppressed:
            position_logger.info(
                f"Flatten SUPPRESSED (suppressed_orders active): {reason} (bar={self.bar_index})"
            )
            return
        self._cancel_pending_orders()
        pos = self._get_position()
        if pos.is_flat:
            return
        side = "sell" if pos.is_long else "buy"
        qty = pos.quantity
        label = "LONG" if pos.is_long else "SHORT"

        if self.context and hasattr(self.context, 'execution_engine') and self.context.execution_engine:
            # Real broker attached (e.g. the backtesting.py bridge) - go
            # through its normal order pipeline, same as _close_position.
            # Fill timing then follows that engine's own rules (typically
            # the next bar's Open, like any other market order there) -
            # not literally "this bar's Close" the way the context-less
            # local path below can, but still strictly before the next
            # session/day starts, which is the actual guarantee this
            # option exists to provide.
            from ..execution.orders import market_buy, market_sell

            symbol = self.context.data.symbols[0] if self.context.data.symbols else "WDO"
            order = (market_sell if side == "sell" else market_buy)(symbol=symbol, quantity=qty)
            position_logger.info(f"{reason}: {label} qty={qty} (bar={self.bar_index})")
            self.context.execution_engine.submit_order(order)
        else:
            realized = self._realized_pnl_for_fill(side, self._current_close, qty)
            self._local_position.apply_fill(qty, self._current_close, side, realized_pnl=realized)
            position_logger.info(f"{reason}: {side} {qty} @ {self._current_close} (bar={self.bar_index})")
            self._emit_fill(side, qty, self._current_close, realized)

    def _within_execution_window(self, hhmm: int) -> bool:
        """True if `hhmm` is inside RuntimeConfig's configured
        Intervalo de Execucao (manual NTSL (Nelogica) 10.5) - always
        True when neither bound is configured (unbounded = always
        allowed, the default/unchanged behavior)."""
        start = self.config.execution_window_start
        end = self.config.execution_window_end
        if start is not None and hhmm < start:
            return False
        if end is not None and hhmm > end:
            return False
        return True

    def _within_suspension_window(self, hhmm: int) -> bool:
        """True if `hhmm` is inside RuntimeConfig's configured
        Intervalo de Suspensao (manual NTSL (Nelogica) 10.5) - always
        False (never suspended) when either bound is unconfigured."""
        start = self.config.suspension_window_start
        end = self.config.suspension_window_end
        if start is None or end is None:
            return False
        return start <= hhmm <= end

    def _orders_allowed_by_window(self) -> bool:
        """Gate for _place_order(): False if the current bar sits
        outside the configured execution window, or inside the
        configured suspension window. Both RuntimeConfig settings are
        optional and independent (see their docstrings) - either or
        both may apply on a given bar."""
        hhmm = self._current_bar_hhmm()
        if hhmm is None:
            return True
        if not self._within_execution_window(hhmm):
            return False
        if self._within_suspension_window(hhmm):
            return False
        return True

    def _process_execution_window_flatten(self) -> None:
        """Optional (RuntimeConfig.execution_window_flatten) - forces
        any open position flat once the bar's clock time passes the
        configured execution window's END, mirroring the real panel's
        "ao final do intervalo, todas as posicoes abertas sejam
        encerradas" option (manual NTSL (Nelogica) 10.5). No-op if
        the window has no configured end, or the flag is off."""
        if not self.config.execution_window_flatten:
            return
        end = self.config.execution_window_end
        if end is None:
            return
        hhmm = self._current_bar_hhmm()
        if hhmm is None or hhmm < end:
            return
        self._force_flatten_at_close("Execution-window-end flatten (Zerar Posicao)")

    def _process_suspension_window_flatten(self) -> None:
        """Optional (RuntimeConfig.suspension_window_flatten) - forces
        any open position flat once the bar's clock time enters the
        configured suspension window's START, mirroring the real
        panel's "Zerar Posicao para forcar o encerramento de posicoes
        abertas no INICIO do intervalo de suspensao" option (
        manual NTSL (Nelogica) 10.5) - deliberately the opposite boundary from
        _process_execution_window_flatten (start, not end). No-op if
        the window has no configured start, or the flag is off."""
        if not self.config.suspension_window_flatten:
            return
        start = self.config.suspension_window_start
        if start is None:
            return
        hhmm = self._current_bar_hhmm()
        if hhmm is None or hhmm < start:
            return
        self._force_flatten_at_close("Suspension-window-start flatten (Zerar Posicao)")

    def _realized_pnl_for_fill(self, side: str, price: Decimal, quantity: Decimal) -> Decimal:
        """Realized P&L a fill would produce against the CURRENT local
        position - only the portion of `quantity` that reduces an
        existing opposite-side position is realized (mirrors
        Position._reduce_or_flip_position's own closing_qty logic); a
        fill in the same direction as the current position, or opening
        from flat, realizes nothing. Local (context-less) fallback only -
        the real broker path attributes realized P&L itself."""
        pos = self._local_position
        if pos.is_flat:
            return Decimal("0")
        same_direction = (pos.is_long and side == "buy") or (pos.is_short and side == "sell")
        if same_direction:
            return Decimal("0")
        closing_qty = min(quantity, pos.quantity)
        if pos.is_long:
            return (price - pos.avg_entry_price) * closing_qty
        return (pos.avg_entry_price - price) * closing_qty

    def _check_same_bar_cover_completion(self) -> None:
        """Rodada 64: a position opened THIS bar can have its target or
        stop reachable within the REST of this same bar's own range -
        exactly like a position that's been open for days and is simply
        revisiting a level, except the ordinary per-bar pipeline never
        gets a chance to check it: pending-order fills are processed
        once, at the very TOP of on_bar() (_process_pending_orders() /
        the execution engine's process_candle(), the latter called
        before on_bar() even starts) - BEFORE the script body that runs
        moments later places this bar's cover order(s). That order is
        therefore never checked against the remainder of the bar it was
        placed in; it only becomes eligible starting the NEXT bar,
        indistinguishable from an order that could only physically have
        existed there.

        Confirmed for real (estrategia_A.ntsl,
        WINV26 15min, 2026-06-22 10:15): Profit Pro entered a long at
        176595 and hit its 130pt target at 176725 within that SAME
        15-min candle (duration "-" in the export - the candle's own
        high of 177195 comfortably covers it). South Krenak entered at the
        identical 176595 but, lacking this check, only closed at the
        NEXT candle's open (176965, 370pts later than the real fill) -
        and that single delayed exit cascaded into a completely
        different subsequent entry (flipped short where Profit stayed
        long the rest of the day). Across a real 488-trade Profit Pro
        export of this strategy, 60% of ALL trades are same-bar round
        trips like this one.

        Deliberately does nothing beyond re-running the ordinary
        pending-order fill check one extra time, right after the
        script body that might have just placed a fresh cover order -
        no new fill logic, no new stop/target priority rule. Whichever
        of a same-bar target/stop is actually reachable gets resolved
        by the exact same machinery (and exact same "whichever order
        the strategy placed first this bar wins the bar's one
        conditional-fill slot" rule - see OrderBook.get_all_orders's
        Rodada 58 docstring) that already resolves it correctly one bar
        later for a position that isn't brand new. Gated on
        _entered_position_this_bar so a position resting from an
        earlier bar - already correctly handled by that ordinary next-
        bar check - is never re-processed here.

        A same-bar close also means the script's OWN "if not HasPosition
        then ..." entry check, evaluated moments ago while the position
        was still open, never got a real look at this now-flat state -
        see _replay_script_after_same_bar_close() for that half."""
        if not self._entered_position_this_bar:
            return
        if self._get_position().is_flat:
            return
        engine = getattr(self.context, "execution_engine", None) if self.context else None
        if engine is not None and hasattr(engine, "recheck_same_bar_fills"):
            engine.recheck_same_bar_fills(self._current_candle)
            if self._get_position().is_flat:
                # The recheck just closed the position via one cover
                # leg - its sibling (target or stop, whichever did NOT
                # win) is still resting. The ordinary flat-cleanup for
                # THIS bar (top of on_bar(), before the script body)
                # already ran and had nothing to clean up yet - this is
                # a SECOND flat transition, later in the same bar, that
                # cleanup pass never gets to see. Left alone, the
                # leftover survives into the NEXT bar's own regular
                # order-processing (which always runs before that next
                # bar's on_bar()/flat-cleanup), where it has no opposite
                # trade left to close against and opens a phantom
                # position instead - reproduced directly
                # (test_leftover_sibling_cover_order_does_not_open_a_
                # phantom_on_a_later_bar). Same cleanup the top-of-bar
                # check already does elsewhere, just triggered now
                # instead of waiting a bar too late.
                if hasattr(engine, "cancel_cover_orders"):
                    engine.cancel_cover_orders()
                self._resting_cover_orders = {}
                self._replay_script_after_same_bar_close()
            return
        # Context-less local path: _process_pending_orders() already ran
        # at the top of THIS on_bar() call, before the script body that
        # just placed this bar's cover order(s) via _place_order()'s
        # local-queue branch - re-run it now that they exist.
        self._process_pending_orders()
        if self._get_position().is_flat:
            self._replay_script_after_same_bar_close()

    def _replay_script_after_same_bar_close(self) -> None:
        """Rodada 64: give the script body a second, bar-scoped pass
        (see _exec_statement_bar_scoped) right after a same-bar close
        left the position flat - the ONLY point _check_same_bar_cover_
        completion() calls this from, always after the position has
        just gone flat. Safe to call unconditionally from there: an
        IfStatement branch that already ran this bar (e.g. "if
        HasPosition then ..." - now false again) simply won't be
        entered a second time; only a branch whose condition genuinely
        flipped (like "if not HasPosition then ...") gets to run
        anything for the first time this bar."""
        if self.program.body is not None:
            self._exec_block_bar_scoped(self.program.body)

    def _cover_position(
        self,
        side: str,
        quantity: Decimal,
        price: Decimal,
        *,
        order_type: str = "market",
        limit_price: Optional[Decimal] = None,
        stop_price: Optional[Decimal] = None,
    ) -> None:
        """BuyToCover*/SellToCover* (manual NTSL (Nelogica) 14.7-14.9,
        14.28-14.30): submit a SINGLE order in the covering direction,
        sized to at most the real opposite position, only if that
        position actually exists ("envia ordem ... SE houver posicao").

        NOT _close_position() followed by a separate _place_order() for
        `quantity` - that double-covers: _close_position() correctly
        closes the real position, but the extra _place_order() then
        immediately reopens a fresh position of `quantity` in the same
        covering direction, so e.g. SellToCoverAtMarket(3) on a short of
        3 ends up short 3 again instead of flat. Reproduced and confirmed
        before this fix.

        Also guards against a SECOND way to over-cover: a script that
        calls a ToCover function more than once in the same bar (e.g. a
        grid/pyramiding strategy issuing SellToCoverLimit once per grid
        level, all covering the same single real position). _get_position()
        only reflects FILLED orders, so within one bar's script execution
        every such call sees the same still-unchanged pos.quantity - each
        would independently submit its own qty-capped cover order, and
        once the first one fills and the real long/short is gone, the
        rest have no position left to close against and instead open a
        fresh opposite position that nothing ever covers again (confirmed
        with a minimal repro: 6x SellToCoverLimit(sameprice, 1) on a 1-lot
        long produced 1 real closing trade plus 5 identical phantom
        short trades that rode to the end of the backtest - see "Rodada
        40" in the development history, found via a real user
        grid strategy that reported ~5x too many trades). Fixed by
        tracking how much of the position THIS bar's earlier cover calls
        already claimed (_cover_claimed_this_bar, reset once per bar in
        on_bar()) and subtracting it from what's still available - once
        fully claimed, a further call in the same bar submits nothing.

        That claim is tracked PER PRICE LEVEL, not once for the whole
        bar. The repro above is six cover orders at the SAME price -
        genuine duplicates, and the 2nd through 6th are still dropped.
        A stop and a target are the opposite case: two cover orders at
        DIFFERENT prices, on the same position, of which only one will
        ever fill. Claiming the position globally silently discarded
        whichever came second, so a script asking for both got only the
        first - measured on a real strategy, where every target order
        vanished and positions rode to the end-of-day close instead of
        taking profit (Rodada 47). Each level may claim up to the full
        position; the leftovers are cancelled by cancel_cover_orders()
        the moment the position goes flat, which is what makes the pair
        behave as OCO.

        A THIRD way to over-cover survives the two fixes above: a
        script that re-issues a ToCover order on EVERY bar the position
        stays open (this grid strategy does, since its target hasn't
        been hit yet) queues one fresh resting cover order per bar,
        each at that bar's own target price, none of them cancelling
        the previous bar's still-resting one (the script never calls
        CancelPendingOrders between them). Once ANY of those fills and
        the real position goes flat, the OTHER still-resting ones from
        earlier bars are still sitting in the broker's order book and
        can independently fill later if price revisits their price -
        opening the same kind of uncovered phantom position. Worse: two
        such stale orders from different bars can both cross their
        price within the SAME later bar's range and both fill in one
        broker pass, before any flat-position check here would get a
        chance to react.

        Fixed by treating a fresh cover submission as a REPLACE, not an
        add: the first _cover_position() call of a bar cancels any
        "cover"-tagged order still resting from an earlier bar before
        submitting its own (a script that submits once and lets it rest
        for many bars - the normal stop/target pattern - never triggers
        this, since it never calls _cover_position() again to trigger a
        replace). See cancel_cover_orders() in the backtesting.py bridge (not in this repository).

        Rodada 63: that replace fired even when the level being
        resubmitted on the first call of a bar was byte-identical to
        what was already resting - which is the ORDINARY case (a
        script re-declaring a FIXED target/stop every bar it holds a
        position, never changing either). Cancelling-then-replacing an
        identical order makes the fresh one permanently one bar behind
        eligibility: it gets checked for fills starting the NEXT bar,
        but that next bar's own script execution cancels-and-replaces
        it again before that check ever runs - so it can NEVER fill as
        long as the script keeps re-declaring it, which for this
        pattern is every single bar the position stays open. Confirmed
        against a real 543-trade Profit Pro export of
        estrategia_A.ntsl: 39% of South Krenak's trades blew
        through their fixed -400pt stop by up to -4360pts (one held
        over a weekend) instead of stopping out, in BOTH execution
        paths. The five tests this fix's predecessor (Rodada 49) added
        to prove "protection still works" never actually exercised this
        - their cancel-and-replace fires exactly ONCE, with 15+ bars of
        runway before price ever moves, so the replaced order gets
        plenty of untouched time to fill normally (the same test-blind-
        spot shape Rodada 49 itself found in Rodada 47's test).

        Fixed by tracking what's believed resting per level
        (_resting_cover_orders, persists across bars unlike
        _cover_claimed_this_bar) and skipping the whole cancel-and-
        replace on the FIRST call of a bar when that call's own level
        and quantity are unchanged from what's already resting - the
        original order just keeps sitting in the book, eligible for
        every subsequent bar's fill check exactly as if the script had
        "submitted once and let it rest." Once the first call of a bar
        DOES represent a genuine change (a trailing/breakeven stop
        moving to a new price, or simply a different level), the
        blanket replace-everything-resting behavior is unchanged from
        before this fix - deliberately: a script whose price genuinely
        moves every bar (e.g. `vAlvo := Close + 100`) must still have
        each earlier bar's now-stale order replaced, not accumulate one
        per bar (Rodada 40). This fix only removes the touch when
        NOTHING about the order actually changed.
        """
        pos = self._get_position()
        is_match = pos.is_short if side == "buy" else pos.is_long
        if not is_match:
            return
        # Cover orders are alternatives, not cumulative coverage: a
        # stop and a target both size themselves to the whole position
        # and only one of them can ever fill. So the claim is keyed by
        # the price level the order rests at - a second call at the SAME
        # level is a duplicate and is dropped, a call at a DIFFERENT
        # level is the other leg of a bracket and goes through.
        level = (side, order_type, limit_price, stop_price)
        claimed = self._cover_claimed_this_bar.get(level, Decimal("0"))
        available = pos.quantity - claimed
        if available <= 0:
            return
        cover_qty = min(quantity, available) if quantity > 0 else available

        if not self._cover_claimed_this_bar:
            # First cover submission this bar - decide whether anything
            # actually needs replacing before touching the book at all.
            if (self._resting_cover_orders.get(level) == cover_qty
                    and self._cover_order_still_resting()):
                # Identical re-declaration of an order already resting
                # from an earlier bar - leave it exactly as is. Touching
                # it here is the Rodada 63 bug: see docstring.
                self._cover_claimed_this_bar[level] = claimed + cover_qty
                return
            engine = getattr(self.context, "execution_engine", None) if self.context else None
            cancelled = 0
            if engine is not None and hasattr(engine, "cancel_cover_orders"):
                cancelled = engine.cancel_cover_orders() or 0
            self._resting_cover_orders = {}
            if cancelled or self._cover_cancelled_this_bar:
                # Something was genuinely resting (this level or another
                # one) and just got replaced - the real Rodada 49 defect:
                # Profit does not honor the replacement, so warn.
                self._warn_once(_AVISO_CANCELA_RECOLOCA)

        self._cover_claimed_this_bar[level] = claimed + cover_qty
        self._resting_cover_orders[level] = cover_qty
        self._place_order(
            side, cover_qty, price, tags=["cover"],
            order_type=order_type, limit_price=limit_price, stop_price=stop_price,
        )

    def _cover_order_still_resting(self) -> bool:
        """Is any cover order actually still pending in the book?

        _resting_cover_orders is only cleared when the position goes flat
        or on CancelPendingOrders. A PARTIAL cover leaves the position
        open, so the entry for an order that already FILLED survives into
        later bars - and the Rodada 63 shortcut then mistook the next
        identical call (SellToCoverAtMarket(1) again, one lot at a time
        out of a 2-lot long) for a re-declaration of an order "still
        resting" and silently dropped it. A market order never rests, so
        every second partial market cover was lost: position-target
        scripts (hedge by delta, rebalancing, sliced exits) kept the lot
        they were told to cover until 17:50 or the end of the data.
        Confirmed with a minimal repro (buy 2, SellToCoverAtMarket(1)
        twice, two bars apart: the second fill only appeared at the end
        of the data; on a 2-lot short the second BuyToCoverAtMarket(1)
        never filled and the end-of-run close was a SELL).

        Without a book to look at (context-less path) keep the Rodada 63
        behaviour."""
        engine = getattr(self.context, "execution_engine", None) if self.context else None
        pending = getattr(engine, "pending_orders", None) if engine is not None else None
        if pending is None:
            return True
        return any("cover" in (getattr(o, "tags", None) or ()) for o in pending)

    # -----------------------------------------------------------------
    # Public API (for Strategy interface)
    # -----------------------------------------------------------------

    def buy(self, quantity: Decimal, price: Optional[Decimal] = None) -> None:
        """Place a buy order (market by default)."""
        self._place_order("buy", quantity, price or self._current_close)

    def sell(self, quantity: Decimal, price: Optional[Decimal] = None) -> None:
        """Place a sell order (market by default)."""
        self._place_order("sell", quantity, price or self._current_close)

    def get_position(self, symbol: Optional[str] = None) -> Dict[str, Any]:
        """Get current position info."""
        return {
            "symbol": symbol or "WDO",
            "side": self._position_side,
            "quantity": self._position_size,
            "entry_price": self._entry_price,
        }

    def get_equity(self) -> Decimal:
        """Get current equity."""
        if self.context and hasattr(self.context, 'portfolio'):
            return self.context.portfolio.get_equity()
        return self.config.initial_capital

    # -----------------------------------------------------------------
    # Utility helpers
    # -----------------------------------------------------------------

    def _to_decimal(self, value: RuntimeValue) -> Decimal:
        """Convert a runtime value to Decimal."""
        if isinstance(value, Decimal):
            return value
        if isinstance(value, bool):
            return Decimal("1") if value else Decimal("0")
        if isinstance(value, (int, float)):
            return Decimal(str(value))
        if isinstance(value, str):
            try:
                return Decimal(value)
            except Exception:
                return Decimal("0")
        # Handle SeriesBuffer - return current value
        # Check class name to avoid circular import
        if hasattr(value, '__class__') and value.__class__.__name__ == 'SeriesBuffer':
            return value.current
        # Debug: log the problematic value
        logger.debug(f"_to_decimal received unknown type: {type(value)}, value={value}")
        # Handle any other object - return 0
        return Decimal("0")

    def _to_int(self, value: RuntimeValue) -> int:
        return int(self._to_decimal(value))

    def _to_bool(self, value: RuntimeValue) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float, Decimal)):
            return value != 0
        if isinstance(value, str):
            return value.lower() in ("true", "verdadeiro", "1", "yes", "sim")
        return False