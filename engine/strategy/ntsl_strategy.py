"""
NTSL Strategy Adapter - Bridges NTSL Runtime to South Krenak Strategy System

Allows NTSL strategies to run within the South Krenak backtesting engine
by implementing the Strategy interface and delegating to NTSLRuntime.
"""
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Optional, Dict, Any, List
import logging

from .strategy_base import Strategy, StrategyMetadata
from ..execution.orders import Order, OrderType, OrderSide
from ..execution.models import Candle, Position
from engine.ntsl.ast_nodes import ProgramNode
from engine.ntsl.runtime import NTSLRuntime, RuntimeConfig
from engine.ntsl.types import NTSLExecutionMode


@dataclass
class NTSLStrategyConfig:
    """Configuration for NTSL strategies"""
    execution_mode: NTSLExecutionMode = NTSLExecutionMode.BACKTEST
    warmup_bars: int = 100
    enable_trading: bool = True
    log_level: str = "INFO"
    # Painel do Profit ("Intervalo de Execucao" com "Zerar Posicao"): ordens
    # novas so ate a barra cujo HHMM <= janela_fim_hhmm; com zerar_fim_janela,
    # toda barra a partir dai cancela as pendentes e zera a posicao. None/False
    # = comportamento de sempre.
    janela_fim_hhmm: Optional[int] = None
    zerar_fim_janela: bool = False


class NTSLStrategy(Strategy):
    """
    Strategy adapter for NTSL strategies.
    
    This class implements the South Krenak Strategy interface and delegates
    bar processing, order execution, and position management to the
    underlying NTSLRuntime.
    
    Usage:
        # Load NTSL strategy from file
        with open("strategy.ntsl", "r", encoding="utf-8") as f:
            ntsl_source = f.read()
        
        # Create strategy adapter
        strategy = NTSLStrategy(
            ntsl_source=ntsl_source,
            metadata=StrategyMetadata(name="RSI_Crossover", version="1.0")
        )
        
        # Run in backtest
        engine = BacktestEngine(strategy=strategy)
        engine.run(historical_data)
    """

    def __init__(
        self,
        ntsl_source: str = "",
        metadata: Optional[StrategyMetadata] = None,
        config: Optional[NTSLStrategyConfig] = None,
        *,
        program: Optional["ProgramNode"] = None,
        **params: Any,
    ) -> None:
        """Initialize NTSL strategy adapter.

        Args:
            ntsl_source: NTSL strategy source code.
            metadata: Strategy metadata (name, version, etc.).
            config: NTSL strategy configuration.
            program: AST ja pronta (gerada por outro programa),
                usada no lugar de compilar `ntsl_source`. Exatamente uma das
                duas - `ntsl_source` ou `program` - deve ser informada; as
                duas juntas, ou nenhuma, levantam `ValueError`. `NTSLRuntime`
                ja aceita `program=` desde sempre - este parametro so repassa
                a AST pronta para ele, em vez de exigir um emissor de NTSL
                para quem ja tem a arvore montada.
            **params: Parameter overrides passed as NTSL Input values.
                When the Optimization Engine calls
                ``strategy_factory(Periodo=21, Stop=3.5)``, these keyword
                arguments override the corresponding ``input Name(value)``
                declarations in the NTSL source at runtime.

                Names are matched case-insensitively against NTSL Input
                declarations.  Parameters not declared as inputs are
                silently ignored (they have no effect on NTSL execution).

        Example (direct)::

            strategy = NTSLStrategy(
                ntsl_source=source,
                Periodo=21,
                StopLoss=Decimal("1.5"),
            )

        Example (via Optimization Engine)::

            engine = OptimizationEngine(
                strategy_factory=NTSLStrategyFactory(source),
                candles=candles,
                config=config,
            )

            (Use NTSLStrategyFactory, not a `lambda **kw: NTSLStrategy(...)`
            closure - OptimizationEngine parallelizes across worker
            processes via ProcessPoolExecutor, which pickles
            strategy_factory to send it to each worker, and a lambda
            closure cannot be pickled.)
        """
        metadata = metadata or StrategyMetadata(
            name="NTSL_Strategy",
            version="1.0",
            description="NTSL Strategy via Strategy Adapter"
        )
        super().__init__()
        # Exatamente uma das duas entradas. NTSLRuntime ja suporta as duas;
        # este adaptador so nao repassava a AST, e sem isso quem gera a AST
        # precisaria de um emissor de NTSL para rodar um backtest.
        if bool(ntsl_source) == bool(program is not None):
            raise ValueError("informe ntsl_source ou program, exatamente um")
        self._program = program
        self.metadata = metadata
        self._ntsl_source = ntsl_source
        self._config = config or NTSLStrategyConfig()
        self._ntsl_runtime: Optional[NTSLRuntime] = None
        self._initialized = False
        self._input_overrides: Dict[str, Any] = params
        
        # Setup logging
        self._logger = logging.getLogger(__name__)
        log_level = getattr(logging, self._config.log_level.upper())
        self._logger.setLevel(log_level)

    def initialize(self) -> None:
        """Initialize NTSL runtime"""
        if self._initialized:
            return
        
        self._logger.info("Initializing NTSL runtime")

        # Compile NTSL source → AST
        from engine.ntsl.lexer import Lexer
        from engine.ntsl.parser import Parser
        from engine.ntsl.semantic import SemanticAnalyzer
        from engine.ntsl.diagnostics_engine import DiagnosticReport

        if self._program is not None:
            # AST ja pronta (gerada por outro
            # programa) - pula lexer e parser, mas o
            # SemanticAnalyzer roda igual abaixo: uma AST gerada
            # por programa ainda pode violar regra semantica, e
            # descobrir isso aqui e mais barato que no meio do backtest.
            program = self._program
            diagnostics = None
        else:
            lexer = Lexer(self._ntsl_source)
            tokens = lexer.tokenize()
            parser = Parser(tokens, lexer.diagnostics)
            program = parser.parse_program()
            diagnostics = lexer.diagnostics

        # Semantic analysis
        analyzer = SemanticAnalyzer(diagnostics)
        analyzer.analyze(program)

        # Check for errors
        report = DiagnosticReport(analyzer.diagnostics)
        if report.has_errors:
            self._logger.error("NTSL compilation failed:")
            for diagnostic in report.errors():
                self._logger.error(f"  {diagnostic}")
            raise ValueError("NTSL compilation failed (see logs)")
        
        # Get initial capital from context or use default
        initial_capital = Decimal("100000")
        if self.context and hasattr(self.context, 'initial_capital'):
            initial_capital = self.context.initial_capital
        
        # Create runtime config
        runtime_config = RuntimeConfig(
            initial_capital=initial_capital,
            max_bars_back=max(self._config.warmup_bars, 1000),
            enable_tracing=False,
            enable_debugger=False,
            execution_window_end=self._config.janela_fim_hhmm,
            execution_window_flatten=self._config.zerar_fim_janela,
        )
        
        # Create NTSLRuntime
        self._ntsl_runtime = NTSLRuntime(
            program=program,
            config=runtime_config,
            context=self.context,  # Forward strategy context
            input_overrides=self._input_overrides,  # Optimization params
        )
        
        self._initialized = True

    def on_start(self) -> None:
        """Called at trading session start"""
        if self._ntsl_runtime:
            self._ntsl_runtime.on_start()

    def on_bar(self, bar: Candle) -> None:
        """
        Process bar through NTSL runtime.
        
        Args:
            bar: OHLCV candle
        """
        if not self._ntsl_runtime:
            raise RuntimeError("NTSL runtime not initialized")
        
        # Delegate bar processing to NTSL runtime
        self._ntsl_runtime.on_bar(bar)

    def on_warmup_bar(self, bar: Candle) -> None:
        """Feed a warmup bar to the script with order submission off.

        Everything an NTSL script knows - indicator series, Vars, the
        [N] history buffers - lives inside NTSLRuntime, invisible to
        StrategyRuntime's own indicator registry. Without this the
        engine consumed warmup_bars candles, warmed nothing with them,
        and then started the script stone cold that many bars into the
        series. Orders are suppressed for the replay exactly as the
        backtesting.py adapter does it, so signals during warmup update
        state without reaching a broker that is not running yet.
        """
        if not self._ntsl_runtime:
            return
        with self._ntsl_runtime.suppressed_orders():
            self._ntsl_runtime.on_bar(bar)

    def on_stop(self) -> None:
        """Called at trading session end"""
        if self._ntsl_runtime:
            self._ntsl_runtime.on_stop()

    def shutdown(self) -> None:
        """Cleanup NTSL runtime"""
        if self._ntsl_runtime:
            self._ntsl_runtime.shutdown()

    # ========================================================================
    # Order Management (Delegate to NTSL runtime)
    # ========================================================================

    def buy(
        self,
        symbol: str,
        quantity: Decimal,
        order_type: OrderType = OrderType.MARKET,
        price: Optional[Decimal] = None,
        stop_price: Optional[Decimal] = None,
        **kwargs
    ) -> Order:
        """Submit buy order"""
        if not self._ntsl_runtime:
            raise RuntimeError("NTSL runtime not initialized")
        
        return self._ntsl_runtime.buy(
            symbol=symbol,
            quantity=quantity,
            order_type=order_type,
            price=price,
            stop_price=stop_price,
            **kwargs
        )

    def sell(
        self,
        symbol: str,
        quantity: Decimal,
        order_type: OrderType = OrderType.MARKET,
        price: Optional[Decimal] = None,
        stop_price: Optional[Decimal] = None,
        **kwargs
    ) -> Order:
        """Submit sell order"""
        if not self._ntsl_runtime:
            raise RuntimeError("NTSL runtime not initialized")
        
        return self._ntsl_runtime.sell(
            symbol=symbol,
            quantity=quantity,
            order_type=order_type,
            price=price,
            stop_price=stop_price,
            **kwargs
        )

    def get_position(self, symbol: str) -> Optional[Position]:
        """Get position for symbol"""
        if not self._ntsl_runtime:
            raise RuntimeError("NTSL runtime not initialized")
        return self._ntsl_runtime.get_position(symbol)

    def get_equity(self) -> Decimal:
        """Get current account equity"""
        if not self._ntsl_runtime:
            raise RuntimeError("NTSL runtime not initialized")
        return self._ntsl_runtime.get_equity()


class NTSLStrategyFactory:
    """Picklable ``strategy_factory`` for an NTSL source string.

    OptimizationEngine.run() parallelizes grid search across worker
    processes (ProcessPoolExecutor), which requires pickling
    strategy_factory to hand it to each worker - a `lambda **kw:
    NTSLStrategy(ntsl_source=source, **kw)` closure cannot be pickled,
    so this plain callable class (only `ntsl_source`, a string, as
    state) replaces it wherever an NTSL script drives an optimization
    run (see engine/api/routes.py's /optimize endpoint).
    """

    def __init__(self, ntsl_source: str) -> None:
        self.ntsl_source = ntsl_source

    def __call__(self, **params: Any) -> "NTSLStrategy":
        return NTSLStrategy(ntsl_source=self.ntsl_source, **params)