"""
South Krenak Backtest Engine - Unified Execution Core

The Strategy Runtime is now the execution core, integrating:
- Strategy lifecycle management
- Event-driven bar/tick processing
- Order execution via Execution Engine
- Portfolio tracking
- Statistics generation
- Risk validation

Architecture:
    Strategy Runtime (Core)
        ↓
    Event Bus (Bar/Tick/Hourly/Daily/Open/Close)
        ↓
    Strategy (on_bar, on_tick, signals)
        ↓
    Execution Engine (orders, fills, broker)
        ↓
    Portfolio (positions, cash, P&L)
        ↓
    Statistics Engine (metrics, reports)
        ↓
    Risk Engine (validation, limits)

Usage:
    from engine.backtest import BacktestEngine
    
    engine = BacktestEngine(
        strategy=MyStrategy(),
        initial_cash=Decimal("100000"),
        symbols=["WDO"],
        timeframe="5m"
    )
    engine.run(historical_data)
    report = engine.generate_report()
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Optional, Dict, List, Any, Type
from pathlib import Path
import logging
import json
import time
from datetime import timezone

from .strategy.runtime import StrategyRuntime, RuntimeConfig, RuntimePhase
from .strategy.strategy_base import Strategy
from .strategy.bar_state import BarState
from .strategy.context import StrategyContext
from .strategy.execution_context import ExecutionContext
from .strategy.registry import StrategyRegistry

from .execution.execution_engine import ExecutionEngine, ExecutionConfig
from .execution.orders import Order, OrderType, OrderSide
from .execution.portfolio import Portfolio
from .execution.models import Candle
from .execution.fills import Fill
from .execution.slippage import SlippageModelType
from .execution.commission import CommissionModelType

from .statistics.engine import StatisticsEngine, TradeType
from .statistics import StatisticsEngine as StatsEngine
from .statistics import StatisticsInput, StatisticsResult, TradeResult, EquityCurve, build_equity_curve
from .statistics.adapters.from_execution_engine import from_fills
from .instruments import InstrumentSpec, PnLCalculator

# Enhanced logger with structured logging support
logger = logging.getLogger(__name__)

# Backtest-specific logger
backtest_logger = logging.getLogger("south_krenak.backtest")
ntsl_logger = logging.getLogger("south_krenak.ntsl")
execution_logger = logging.getLogger("south_krenak.execution")
portfolio_logger = logging.getLogger("south_krenak.portfolio")
risk_logger = logging.getLogger("south_krenak.risk")


@dataclass
class BacktestConfig:
    """
    Backtest engine configuration.
    
    Attributes:
        initial_cash: Starting cash balance
        symbols: List of symbols to trade
        timeframe: Bar timeframe (e.g., "5m", "15m", "1h")
        commission_rate: Commission per contract (default: 0.50)
        slippage_ticks: Fixed, always-adverse slippage in ticks applied
            to every fill (default: 0, i.e. off). Off by default -
            real execution noise measured against a Profit Pro export
            (the development history, Rodada 27) is symmetric
            (mean signed ~-0.79 pts, not systematically adverse), so a
            nonzero default here would silently bias every backtest
            pessimistic without evidence. Set explicitly (e.g. to 1) for
            a deliberately conservative estimate, or use Monte Carlo's
            SymmetricSlippage shock (engine/monte_carlo/shocks.py) for
            an evidence-calibrated two-sided uncertainty band instead
            of a single adverse-biased point estimate.
        margin_requirement: Margin requirement (default: 0.1 = 10%)
        warmup_bars: Number of bars for indicator warmup
        enable_risk_checks: Enable pre-trade risk validation
        enable_statistics: Enable performance tracking
        log_level: Logging level
        output_dir: Directory for reports
        instrument_spec: Optional per-asset financial metadata
            (engine/instruments/spec.py). None by default (unchanged
            behavior - margin_requirement alone, point_value implicit
            1). When provided, pre-trade margin validation (enable_
            risk_checks) scales required margin by the instrument's
            real point_value instead of treating 1 quoted point as R$1
            - without this, a point-quoted B3 future like WIN (~194000
            pts) needs ~R$19400 of "margin" for ONE contract under a
            10% margin_requirement, rejecting every order regardless of
            realistic initial_cash (confirmed via a real backtest that
            got 0 fills - see the development history,
            Rodada 35). Does not affect statistics/reporting, which
            already take their own instrument_spec via
            compute_canonical_result()/compute_canonical_statistics().
    """

    initial_cash: Decimal = Decimal("100000")
    symbols: List[str] = field(default_factory=lambda: ["WDO"])
    timeframe: str = "5m"
    commission_rate: Decimal = Decimal("0.50")
    slippage_ticks: int = 0
    margin_requirement: Decimal = Decimal("0.1")
    warmup_bars: int = 100
    enable_risk_checks: bool = True
    enable_statistics: bool = True
    log_level: str = "INFO"
    output_dir: str = "reports"
    instrument_spec: Optional[InstrumentSpec] = None
    # "Risco" do painel de automacao do Profit, em R$ (precisa de
    # instrument_spec): ao bater, zera e para ate o pregao seguinte. None =
    # sem limite. Ver ExecutionConfig.
    limite_ganho_diario: Optional[Decimal] = None
    limite_perda_diaria: Optional[Decimal] = None


@dataclass
class BacktestResult:
    """
    Backtest execution results.
    
    Attributes:
        total_trades: Total number of trades
        winning_trades: Number of winning trades
        losing_trades: Number of losing trades
        win_rate: Win rate percentage
        total_net_pnl: Total net P&L
        total_gross_pnl: Total gross P&L
        total_commission: Total commissions paid
        profit_factor: Gross wins / Gross losses
        max_drawdown: Maximum peak-to-trough drawdown
        max_drawdown_pct: Maximum drawdown as percentage
        final_equity: Final account equity
        return_pct: Return as percentage
        sharpe_ratio: Risk-adjusted return metric
        start_date: Backtest start date
        end_date: Backtest end date
        total_bars: Number of bars processed
        equity_curve: Equity curve time series (time, equity)
        trades: List of executed trades
        elapsed_seconds: Wall-clock time elapsed during backtest
    """
    
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: Decimal = Decimal("0")
    total_net_pnl: Decimal = Decimal("0")
    total_gross_pnl: Decimal = Decimal("0")
    total_commission: Decimal = Decimal("0")
    profit_factor: Decimal = Decimal("0")
    max_drawdown: Decimal = Decimal("0")
    max_drawdown_pct: Decimal = Decimal("0")
    final_equity: Decimal = Decimal("0")
    return_pct: Decimal = Decimal("0")
    sharpe_ratio: Decimal = Decimal("0")
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    total_bars: int = 0
    equity_curve: List[Dict[str, Any]] = field(default_factory=list)
    trades: List[Dict[str, Any]] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    
    def to_dict(self) -> dict:
        """Convert to dictionary"""
        return {
            'total_trades': self.total_trades,
            'winning_trades': self.winning_trades,
            'losing_trades': self.losing_trades,
            'win_rate': str(self.win_rate),
            'total_net_pnl': str(self.total_net_pnl),
            'total_gross_pnl': str(self.total_gross_pnl),
            'total_commission': str(self.total_commission),
            'profit_factor': str(self.profit_factor),
            'max_drawdown': str(self.max_drawdown),
            'max_drawdown_pct': str(self.max_drawdown_pct),
            'final_equity': str(self.final_equity),
            'return_pct': str(self.return_pct),
            'sharpe_ratio': str(self.sharpe_ratio),
            'start_date': self.start_date.isoformat() if self.start_date else None,
            'end_date': self.end_date.isoformat() if self.end_date else None,
            'total_bars': self.total_bars,
            'equity_curve': self.equity_curve,
            'trades': self.trades,
            'elapsed_seconds': self.elapsed_seconds,
        }


class BacktestEngine:
    """
    Unified backtest engine with Strategy Runtime as execution core.
    
    Integrates:
    - Strategy lifecycle (initialize, warmup, run, shutdown)
    - Event-driven bar/tick processing
    - Order execution with realistic broker simulation
    - Portfolio tracking and P&L calculation
    - Performance statistics and reporting
    - Risk validation and limits
    
    Usage:
        # Create strategy
        strategy = EMACrossStrategy()
        
        # Create engine
        engine = BacktestEngine(
            strategy=strategy,
            initial_cash=Decimal("100000"),
            symbols=["WDO"],
            timeframe="5m",
            commission_rate=Decimal("0.50"),
        )
        
        # Load data
        candles = load_historical_data("WDO", "5m", start, end)
        
        # Run backtest
        result = engine.run(candles)
        
        # Generate report
        report = engine.generate_report()
        engine.save_report("reports/backtest_result.md")
        
        # Access results
        print(f"Total Trades: {result.total_trades}")
        print(f"Win Rate: {result.win_rate}%")
        print(f"Net P&L: ${result.total_net_pnl}")
        print(f"Profit Factor: {result.profit_factor}")
    """
    
    def __init__(
        self,
        strategy: Optional[Strategy] = None,
        strategy_class: Optional[Type[Strategy]] = None,
        ntsl_source: Optional[str] = None,
        config: Optional[BacktestConfig] = None,
        **kwargs
    ):
        """
        Initialize backtest engine.
        
        Args:
        strategy: Strategy instance (or strategy_class to instantiate)
        strategy_class: Strategy class to instantiate
        ntsl_source: NTSL strategy source code (creates NTSLStrategy if provided)
        config: Backtest configuration
        **kwargs: Override config parameters
        """
        # Create or use strategy
        if strategy is None:
            if strategy_class:
                strategy = strategy_class()
            elif ntsl_source:
                from .strategy.ntsl_strategy import NTSLStrategy, NTSLStrategyConfig
                strategy_config = NTSLStrategyConfig()
                # kwargs matching an NTSLStrategyConfig field (warmup_bars,
                # log_level, ...) configure the adapter itself; everything
                # else is an NTSL Input override (e.g. a PipelineEngine
                # OPTIMIZE stage's best_parameters, keyed by NTSL Input
                # name like "pPeriodo") and must reach NTSLStrategy's own
                # **params - silently dropping it here used to mean an
                # OPTIMIZE-then-BACKTEST pipeline chain validated the
                # NTSL script's hardcoded Input defaults instead of the
                # parameters optimization actually found.
                input_overrides = {}
                for key, value in kwargs.items():
                    if hasattr(strategy_config, key):
                        setattr(strategy_config, key, value)
                    else:
                        input_overrides[key] = value
                strategy = NTSLStrategy(
                    ntsl_source=ntsl_source,
                    config=strategy_config,
                    **input_overrides,
                )
            else:
                raise ValueError("Must provide either strategy, strategy_class, or ntsl_source")
        
        self._strategy = strategy
        
        # Create config
        self._config = config or BacktestConfig()
        
        # Apply kwargs overrides
        for key, value in kwargs.items():
            if hasattr(self._config, key):
                setattr(self._config, key, value)
        
        # Setup logging
        logging.basicConfig(
            level=getattr(logging, self._config.log_level),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # Initialize Execution Engine
        exec_config = ExecutionConfig(
            initial_cash=self._config.initial_cash,
            margin_requirement=self._config.margin_requirement,
            commission_model_type=CommissionModelType.FIXED,
            commission_params={'per_trade': self._config.commission_rate},
            slippage_model_type=SlippageModelType.FIXED,
            slippage_params={'ticks': Decimal(str(self._config.slippage_ticks))},
            enable_validation=self._config.enable_risk_checks,
            instrument_spec=self._config.instrument_spec,
            limite_ganho_diario=self._config.limite_ganho_diario,
            limite_perda_diaria=self._config.limite_perda_diaria,
        )
        
        self._execution_engine = ExecutionEngine(config=exec_config)
        
        # Initialize Statistics Engine
        self._statistics_engine = StatisticsEngine()
        
        # Connect ExecutionEngine fills to StatisticsEngine
        self._position_tracker: Dict[str, Dict[str, Any]] = {}

        def _track_trades_from_fill(fill: Fill):
            """Convert fills into trades for the StatisticsEngine.

            Same-side fills while already positioned are merged into the
            open position via weighted-average entry price (scale-in /
            pyramiding), instead of being dropped. An opposite-side fill
            closes FIFO-proportionally (partial close if its quantity is
            less than the open position, full close + flip into a new
            position in the other direction if its quantity exceeds it).
            Ported from engine/backtest_v2.py's identical, already-correct
            implementation (Rodada 28) - this closure previously silently
            discarded scale-in fills and mis-recorded partial closes/flips
            as an unconditional full close (see git history / Rodada 23's
            adapter docstring for the prior, deliberately-reproduced bug).
            """
            symbol = fill.symbol
            side = fill.side  # 'buy' or 'sell'
            price = fill.price
            quantity = fill.quantity
            timestamp = fill.timestamp
            commission = fill.commission

            fill_side = TradeType.LONG if side == 'buy' else TradeType.SHORT
            pos = self._position_tracker.get(symbol)

            if pos is None:
                self._position_tracker[symbol] = {
                    'side': fill_side,
                    'entry_price': price,
                    'entry_time': timestamp,
                    'quantity': quantity,
                    'commission': commission,
                }
                return

            if fill_side == pos['side']:
                new_quantity = pos['quantity'] + quantity
                pos['entry_price'] = (
                    (pos['entry_price'] * pos['quantity']) + (price * quantity)
                ) / new_quantity
                pos['quantity'] = new_quantity
                pos['commission'] += commission
                return

            close_qty = min(quantity, pos['quantity'])
            entry_commission_slice = pos['commission'] * (close_qty / pos['quantity'])
            exit_commission_slice = commission * (close_qty / quantity)

            if pos['side'] == TradeType.LONG:
                gross_pnl = (price - pos['entry_price']) * close_qty
            else:
                gross_pnl = (pos['entry_price'] - price) * close_qty

            total_commission = entry_commission_slice + exit_commission_slice

            self._statistics_engine.record_trade(
                symbol=symbol,
                side=pos['side'],
                entry_price=pos['entry_price'],
                exit_price=price,
                quantity=close_qty,
                entry_time=pos['entry_time'],
                exit_time=timestamp,
                gross_pnl=gross_pnl,
                commission=total_commission,
            )

            remaining_open = pos['quantity'] - close_qty
            remaining_fill = quantity - close_qty

            if remaining_open > 0:
                pos['quantity'] = remaining_open
                pos['commission'] -= entry_commission_slice
            else:
                del self._position_tracker[symbol]
                if remaining_fill > 0:
                    self._position_tracker[symbol] = {
                        'side': fill_side,
                        'entry_price': price,
                        'entry_time': timestamp,
                        'quantity': remaining_fill,
                        'commission': commission - exit_commission_slice,
                    }

        self._execution_engine.on_fill(_track_trades_from_fill)

        # Raw fills, captured independently of the legacy stats path
        # above - the only thing the new canonical pipeline
        # (compute_canonical_statistics()) reads. Never mutated or
        # interpreted here; that's the adapter's job (see
        # engine/statistics/adapters/from_execution_engine.py).
        self._fills: List[Fill] = []
        self._execution_engine.on_fill(self._fills.append)
        
        # Build Strategy Context
        from .strategy.context import StrategyContext
        strategy_context = StrategyContext.create(
            symbols=self._config.symbols,
            initial_capital=self._config.initial_cash,
            timeframe=self._config.timeframe,
            warmup_bars=self._config.warmup_bars,
        )
        strategy_context.execution_engine = self._execution_engine
        strategy_context.portfolio = self._execution_engine.portfolio
        self._exec_context = strategy_context
        
        # Create runtime config
        runtime_config = RuntimeConfig(
            warmup_bars=self._config.warmup_bars,
            log_level=self._config.log_level,
            enable_risk_engine=self._config.enable_risk_checks,
        )
        
        # Create Strategy Runtime
        self._runtime = StrategyRuntime(
            strategy=self._strategy,
            context=strategy_context,
            config=runtime_config,
        )
        
        # State
        self._bars_processed = 0
        self._start_date: Optional[datetime] = None
        self._end_date: Optional[datetime] = None
        self._initial_equity = self._config.initial_cash
        self._peak_equity = self._config.initial_cash
        self._max_drawdown = Decimal("0")
        
        # Event callbacks
        self._on_bar_callbacks: List[callable] = []
        self._on_trade_callbacks: List[callable] = []
        
        logger.info(f"BacktestEngine initialized with {self._config.symbols}")
    
    @property
    def strategy(self) -> Strategy:
        """Get strategy instance"""
        return self._strategy
    
    @property
    def execution_engine(self) -> ExecutionEngine:
        """Get execution engine"""
        return self._execution_engine
    
    @property
    def statistics_engine(self) -> StatisticsEngine:
        """Get statistics engine"""
        return self._statistics_engine
    
    @property
    def portfolio(self) -> Portfolio:
        """Get portfolio"""
        return self._execution_engine.portfolio
    
    @property
    def current_equity(self) -> Decimal:
        """Get current equity"""
        return self.portfolio.get_equity()

    def on_bar(self, callback: callable) -> None:
        """Registra callback(candle, bar_count) chamado depois de cada barra.

        `run()` sempre percorreu `_on_bar_callbacks`; o registro tinha sumido
        no checkpoint 4a8b795 e a lista ficava vazia para sempre.
        """
        self._on_bar_callbacks.append(callback)

    def get_current_position(self, symbol: str):
        """Posicao atual do simbolo (uma Position zerada se nao houver)."""
        pos = self.portfolio.get_position(symbol)
        if pos is None:
            from .execution.position import Position
            pos = Position(symbol=symbol)
        return pos

    def get_open_orders(self) -> List[Order]:
        """Ordens ainda pendentes no broker."""
        return self._execution_engine.broker.pending_orders

    def run(self, candles: List[Candle], warmup_bars: Optional[int] = None) -> BacktestResult:
        """
        Run backtest on historical data.
        
        Args:
            candles: List of historical candles
            
        Returns:
            BacktestResult with performance metrics
        """
        if not candles:
            raise ValueError("No candles provided")

        # The first `warmup_bars` candles warm the strategy and are not
        # traded; the rest are. `warmup_bars` overrides
        # BacktestConfig.warmup_bars for this run only. Walk-forward
        # needs that: a window must be traded IN FULL, warmed by the
        # bars that PRECEDE it, so it passes
        # candles[start - warmup : end] together with however many
        # preceding bars actually existed (fewer than warmup_bars near
        # the start of the series). Without the override the engine
        # would eat the window's own opening bars instead.
        self._effective_warmup = (
            self._config.warmup_bars if warmup_bars is None else max(0, int(warmup_bars))
        )
        
        # Start timing
        start_time = time.perf_counter()
        
        logger.info(f"Starting backtest with {len(candles)} candles")
        
        # Initialize runtime
        self._runtime.initialize()
        
        # Warmup phase
        self._warmup(candles)
        
        # Set date range
        self._start_date = candles[0].timestamp
        self._end_date = candles[-1].timestamp
        
        # Main backtest loop
        self._run_backtest(candles)
        
        # Shutdown
        self._runtime.shutdown()
        
        # End timing
        elapsed = time.perf_counter() - start_time
        
        # Generate result
        result = self._generate_result(elapsed)
        
        logger.info(f"Backtest complete: {result.total_trades} trades, "
                   f"Net P&L: ${result.total_net_pnl}, Win Rate: {result.win_rate}%")
        
        return result
    
    def _warmup(self, candles: List[Candle]) -> None:
        """Warmup indicators with historical data"""
        warmup_count = min(self._effective_warmup, len(candles))

        logger.info(f"Warming up indicators with {warmup_count} bars")

        self._runtime.warmup(candles[:warmup_count])
        self._bars_processed += warmup_count

        logger.info("Warmup complete")
    
    def _run_backtest(self, candles: List[Candle]) -> None:
        """Run main backtest loop"""
        self._candles = candles
        # Skip warmup bars
        start_idx = min(self._effective_warmup, len(candles))
        
        logger.info(f"Running backtest from bar {start_idx} to {len(candles)}")
        
        for i in range(start_idx, len(candles)):
            candle = candles[i]
            
            # Update current time
            self._execution_engine._current_time = candle.timestamp
            
            # Log bar info
            logger.debug(f"Bar {i}: {candle.timestamp} | O:{candle.open} H:{candle.high} L:{candle.low} C:{candle.close} V:{candle.volume}")
            
            # Process bar through runtime
            self._runtime.on_bar(candle)
            
            # Update peak equity and drawdown
            equity = self.portfolio.get_equity()
            if equity > self._peak_equity:
                self._peak_equity = equity
                logger.debug(f"Bar {i}: New peak equity: {equity}")
            
            drawdown = self._peak_equity - equity
            if drawdown > self._max_drawdown:
                self._max_drawdown = drawdown
                logger.debug(f"Bar {i}: New max drawdown: {drawdown} ({drawdown/self._peak_equity*100:.2f}%)")
            
            # Log position changes
            for symbol, position in self.portfolio.position_manager.get_all_positions().items():
                if position.quantity != Decimal("0"):
                    logger.debug(f"Bar {i}: Position {symbol}: qty={position.quantity}, avg_entry={position.avg_entry_price}, unrealized_pnl={position.unrealized_pnl}")
            
            # Log cash and equity
            cash = self.portfolio.cash
            logger.debug(f"Bar {i}: Equity={equity}, Cash={cash}, Drawdown={drawdown}")
            
            # Track equity for curve
            if not hasattr(self, '_equity_history'):
                self._equity_history = []
            self._equity_history.append({
                'time': candle.timestamp,
                'equity': equity
            })
            
            self._bars_processed += 1
            
            # Call bar callbacks
            for callback in self._on_bar_callbacks:
                callback(candle, self._bars_processed)
        
        # Close any open positions at end
        self._close_all_positions()
    
    def _close_all_positions(self) -> None:
        """Close all open positions at end of backtest"""
        logger.info("Closing all positions at end of backtest")

        from .execution.orders import market_buy, market_sell

        # Cancel ALL pending orders first to avoid conflicts with strategy orders
        self._execution_engine.cancel_all_orders()

        has_open_positions = False
        last_candle = self._candles[-1] if hasattr(self, '_candles') and self._candles else None

        for symbol, position in self.portfolio.position_manager.get_all_positions().items():
            if position.quantity != Decimal("0"):
                has_open_positions = True
                # Market order to close
                if position.quantity > Decimal("0"):
                    order = market_sell(
                        symbol=symbol,
                        quantity=abs(position.quantity),
                    )
                else:
                    order = market_buy(
                        symbol=symbol,
                        quantity=abs(position.quantity),
                    )
                
                logger.info(f"Submitting close order: {order}")
                result = self._execution_engine.submit_order(order)
                logger.info(f"Close order submitted: {result}")
                
                # Process the close order immediately using broker
                if last_candle:
                    from .execution.events import MarketEvent
                    mev = MarketEvent(
                        symbol=symbol,
                        timestamp=last_candle.timestamp,
                        open=last_candle.open,
                        high=last_candle.high,
                        low=last_candle.low,
                        close=last_candle.close,
                        volume=last_candle.volume,
                    )
                    fills = self._execution_engine._broker.process_market_event(mev)
                    for fill in fills:
                        self._execution_engine._apply_fill(fill, last_candle.close)
                    
                    # Process again for any remaining orders
                    fills2 = self._execution_engine._broker.process_market_event(mev)
                    for fill in fills2:
                        self._execution_engine._apply_fill(fill, last_candle.close)

        if not has_open_positions:
            logger.info("No open positions to close")
        else:
            logger.info("Close all positions completed")
    
    def _generate_result(self, elapsed_seconds: float = 0.0) -> BacktestResult:
        """Generate backtest result from statistics"""
        stats = self._statistics_engine.get_trade_stats()
        
        final_equity = self.portfolio.get_equity()
        total_return = final_equity - self._initial_equity
        return_pct = (total_return / self._initial_equity) * Decimal("100")
        
        # Calculate max drawdown percentage
        max_dd_pct = Decimal("0")
        if self._peak_equity > Decimal("0"):
            max_dd_pct = (self._max_drawdown / self._peak_equity) * Decimal("100")
        
        # Build equity curve and trades
        equity_curve = self._build_equity_curve()
        trades = self._build_trades_list()
        
        result = BacktestResult(
            total_trades=stats.total_trades,
            winning_trades=stats.winning_trades,
            losing_trades=stats.losing_trades,
            win_rate=stats.win_rate,
            total_net_pnl=stats.total_net_pnl,
            total_gross_pnl=stats.total_gross_pnl,
            total_commission=stats.total_commission,
            profit_factor=stats.profit_factor,
            max_drawdown=self._max_drawdown,
            max_drawdown_pct=max_dd_pct,
            final_equity=final_equity,
            return_pct=return_pct,
            sharpe_ratio=self._calculate_sharpe(),
            start_date=self._start_date,
            end_date=self._end_date,
            total_bars=self._bars_processed,
            equity_curve=equity_curve,
            trades=trades,
            elapsed_seconds=elapsed_seconds,
        )
        
        return result
    
    def _build_equity_curve(self) -> List[Dict[str, Any]]:
        """Build equity curve from portfolio equity tracking during backtest"""
        equity_curve = []
        if hasattr(self, '_equity_history') and self._equity_history:
            for entry in self._equity_history:
                ts = entry['time']
                if hasattr(ts, 'isoformat'):
                    ts_str = ts.isoformat()
                else:
                    ts_str = str(ts)
                equity_curve.append({
                    'time': ts_str,
                    'value': float(entry['equity'])
                })
        return equity_curve
    
    def _build_trades_list(self) -> List[Dict[str, Any]]:
        """Build trades list from statistics engine"""
        trades_list = []
        trades = self._statistics_engine.get_trades()
        for trade in trades:
            trades_list.append({
                'entry_datetime': trade.entry_time.isoformat() if trade.entry_time else None,
                'exit_datetime': trade.exit_time.isoformat() if trade.exit_time else None,
                'side': str(trade.side.value) if hasattr(trade.side, 'value') else str(trade.side),
                'quantity': float(trade.quantity),
                'entry_price': float(trade.entry_price),
                'exit_price': float(trade.exit_price),
                'gross_pnl': float(trade.gross_pnl),
                'commission': float(trade.commission),
                'net_pnl': float(trade.net_pnl),
                'symbol': trade.symbol,
                'trade_id': trade.trade_id,
            })
        return trades_list
    
    def _calculate_sharpe(self) -> Decimal:
        """Calculate Sharpe ratio (simplified)"""
        # Get daily returns if available
        trades = self._statistics_engine.get_trades()
        
        if len(trades) < 2:
            return Decimal("0")
        
        # Simplified: use trade P&Ls as returns
        pnl_values = [float(t.net_pnl) for t in trades]
        avg_pnl = sum(pnl_values) / len(pnl_values)
        
        if avg_pnl == 0:
            return Decimal("0")
        
        # Calculate standard deviation
        variance = sum((x - avg_pnl) ** 2 for x in pnl_values) / len(pnl_values)
        std_dev = variance ** 0.5
        
        if std_dev == 0:
            return Decimal("0")
        
        # Annualized Sharpe (assuming 252 trading days)
        sharpe = (avg_pnl / std_dev) * (252 ** 0.5)
        
        return Decimal(str(sharpe)).quantize(Decimal("0.01"))
    
    def _compute_canonical_pipeline(
        self, instrument_spec: InstrumentSpec,
    ) -> "tuple[List[TradeResult], EquityCurve, StatisticsResult]":
        """Shared implementation behind compute_canonical_statistics()
        and compute_canonical_result() - runs the same canonical
        pipeline `/api/ntsl/backtest` already uses (TradeResult ->
        build_equity_curve() -> StatisticsEngine.compute()) on top of
        this engine's own raw Fill stream, independent of every legacy
        calculation in this file (_track_trades_from_fill's unconverted
        PnL math, _calculate_sharpe()'s per-trade sqrt(252) Sharpe,
        _run_backtest()'s drawdown tracking, etc.) - none of that is
        touched or removed here; it coexists alongside it (see
        the development history's "Rodada 23"/"Rodada 24" for
        the pre-implementation reviews this was built under).

        Must be called after run() (needs self._candles/self._fills
        populated). Assumes a single traded symbol - config.symbols[0]
        - the same single-open-position assumption build_equity_curve()
        already enforces, and already true of every real caller of this
        engine today.
        """
        if not getattr(self, "_candles", None):
            raise ValueError("compute_canonical_statistics() must be called after run()")

        symbol = self._config.symbols[0]
        pnl_calculator = PnLCalculator(instrument_spec)

        trade_results = from_fills(self._fills, symbol, pnl_calculator)
        equity_curve = build_equity_curve(
            trade_results, self._candles, self._config.initial_cash, pnl_calculator,
        )
        stats_result = StatsEngine.compute(StatisticsInput(
            trades=tuple(trade_results),
            equity_curve=equity_curve,
            initial_cash=self._config.initial_cash,
        ))
        return trade_results, equity_curve, stats_result

    def compute_canonical_statistics(self, instrument_spec: InstrumentSpec) -> StatisticsResult:
        """See _compute_canonical_pipeline() - returns only the final
        StatisticsResult. Unchanged signature/behavior from when this
        was first introduced (Rodada 23) - existing callers/tests keep
        working exactly as before."""
        _, _, stats_result = self._compute_canonical_pipeline(instrument_spec)
        return stats_result

    def compute_canonical_result(
        self, instrument_spec: InstrumentSpec,
    ) -> "tuple[List[TradeResult], EquityCurve, StatisticsResult]":
        """See _compute_canonical_pipeline() - returns the full
        (trades, equity_curve, stats) tuple, for callers (e.g. the
        /api/backtest route) that need to serialize the trade list and
        equity curve, not just the aggregate statistics."""
        return self._compute_canonical_pipeline(instrument_spec)

    def generate_report(self, format: str = 'markdown') -> str:
        """
        Generate backtest report.
        
        Args:
            format: 'markdown' or 'json'
            
        Returns:
            Report as string
        """
        return self._statistics_engine.generate_report(format)
    
    def save_report(self, filepath: str, format: str = 'markdown') -> None:
        """
        Save report to file.
        
        Args:
            filepath: Output file path
            format: 'markdown' or 'json'
        """
        report = self.generate_report(format)
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        Path(filepath).write_text(report)
        logger.info(f"Report saved to {filepath}")


def canonical_result_dict(
    engine: "BacktestEngine",
    legacy_result: BacktestResult,
    instrument_spec: InstrumentSpec,
    *,
    include_curves: bool = False,
) -> Dict[str, Any]:
    """Builds a dict shaped exactly like BacktestResult.to_dict() (same
    keys, same value types - every numeric/decimal field as a string,
    matching what json consumers of that method already expect), but
    every STATISTIC sourced from the canonical pipeline (via
    engine.compute_canonical_result()) instead of the legacy
    calculations - the same swap /api/backtest's route does directly
    (Rodada 24), factored out here so OptimizationEngine/
    WalkForwardEngine/PipelineEngine - anything that reads a
    BacktestResult.to_dict()-shaped mapping to rank/aggregate/report -
    gets correct currency conversion too, without duplicating the
    field mapping three times (see the development history's
    "Rodada 25").

    total_bars/elapsed_seconds/start_date/end_date aren't statistics -
    sourced from legacy_result (still fully computed by engine.run(),
    nothing skipped or removed) exactly as BacktestResult already had
    them.

    include_curves=False (default) leaves equity_curve/trades as empty
    lists - callers that never read them (optimization/walk-forward
    loops that can run a backtest hundreds of times) skip the
    serialization cost. /api/backtest's own route builds its own
    equity_curve/trades directly and does not use this helper.
    """
    trade_results, equity_curve_model, stats_result = engine.compute_canonical_result(instrument_spec)

    if include_curves:
        equity_curve = [
            {'time': p.timestamp.isoformat(), 'value': float(p.equity_currency)}
            for p in equity_curve_model.points
        ]
        trades = [
            {
                'entry_datetime': t.entry_time.isoformat() if t.entry_time else None,
                'exit_datetime': t.exit_time.isoformat() if t.exit_time else None,
                'side': t.side.value,
                'quantity': float(t.quantity),
                'entry_price': float(t.entry_price),
                'exit_price': float(t.exit_price) if t.exit_price is not None else None,
                'gross_pnl': float(t.pnl_currency),
                'commission': float(t.commission_currency),
                'net_pnl': float(t.pnl_currency - t.commission_currency),
                'symbol': t.symbol,
                'trade_id': f"T{i + 1:06d}",
            }
            for i, t in enumerate(trade_results)
        ]
    else:
        equity_curve = []
        trades = []

    return {
        'total_trades': stats_result.total_trades,
        'winning_trades': stats_result.winning_trades,
        'losing_trades': stats_result.losing_trades,
        'win_rate': str(stats_result.win_rate_pct),
        'total_net_pnl': str(stats_result.total_net_pnl_currency),
        'total_gross_pnl': str(stats_result.total_net_pnl_currency + stats_result.total_commission_currency),
        'total_commission': str(stats_result.total_commission_currency),
        # avg_win/avg_loss: necessarios para o PROM do Pardo
        # (engine/walk_forward/pardo.py), que ajusta lucro e perda brutos
        # pelo erro padrao da CONTAGEM de trades e por isso precisa da
        # media de cada lado, nao so do total. avg_loss sai com sinal
        # negativo, como o pipeline de estatistica o calcula.
        'avg_win': str(stats_result.avg_win_currency),
        'avg_loss': str(stats_result.avg_loss_currency),
        'profit_factor': str(stats_result.profit_factor),
        'max_drawdown': str(stats_result.max_drawdown_currency),
        'max_drawdown_pct': str(stats_result.max_drawdown_pct),
        'final_equity': str(stats_result.final_equity_currency),
        'return_pct': str(stats_result.total_return_pct),
        # None when the curve is too short to measure volatility - see
        # StatisticsResult.sharpe_ratio. Rendered as an empty string
        # rather than "0", which would read as a real measurement.
        'sharpe_ratio': str(stats_result.sharpe_ratio) if stats_result.sharpe_ratio is not None else "",
        'start_date': legacy_result.start_date.isoformat() if legacy_result.start_date else None,
        'end_date': legacy_result.end_date.isoformat() if legacy_result.end_date else None,
        'total_bars': legacy_result.total_bars,
        'equity_curve': equity_curve,
        'trades': trades,
        'elapsed_seconds': legacy_result.elapsed_seconds,
    }