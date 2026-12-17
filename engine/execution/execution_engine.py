"""
Execution Engine - Main Orchestrator

Coordinates all execution components:
- Receives market data (candle-by-candle)
- Processes orders through broker
- Tracks positions and portfolio
- Emits events
- Generates execution reports

This is the main interface for strategies to interact with the execution system.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Optional, List, Dict, Callable, Any
from collections import deque
import logging

from engine.instruments import InstrumentSpec, PnLCalculator

from .orders import Order, OrderType, OrderSide, OrderStatus
from .fills import Fill
from .position import Position
from .portfolio import Portfolio
from .broker import Broker
from .events import (
    MarketEvent, OrderEvent, FillEvent,
    PositionEvent, PortfolioEvent, ErrorEvent, EventType
)
from .models import Candle, CandleTimeframe, ExecutionReport, TradeStats, RiskMetrics
from .slippage import SlippageModel, create_slippage_model, SlippageModelType
from .commission import CommissionModel, create_commission_model, CommissionModelType

logger = logging.getLogger(__name__)


def _dados_do_evento(candle: Candle) -> Dict[str, Any]:
    """Box Renko vira ``{"renko": True}`` no evento: o Broker precisa saber
    que a abertura do box nao e o preco do momento (engine/renko/construtor.py)."""
    return {"renko": True} if candle.timeframe == CandleTimeframe.RENKO else {}


@dataclass
class ExecutionConfig:
    """
    Configuration for execution engine.
    
    Attributes:
        initial_cash: Starting cash balance
        margin_requirement: Margin requirement (0.1 = 10%)
        slippage_model_type: Type of slippage model
        slippage_params: Parameters for slippage model
        commission_model_type: Type of commission model
        commission_params: Parameters for commission model
        enable_validation: Validate orders before submission
        emit_events: Emit events (enable for live, disable for speed)
        log_level: Logging level
    """
    
    initial_cash: Decimal = Decimal("100000")
    margin_requirement: Decimal = Decimal("0.1")
    slippage_model_type: SlippageModelType = SlippageModelType.NONE
    slippage_params: Dict[str, Any] = field(default_factory=dict)
    commission_model_type: CommissionModelType = CommissionModelType.NONE
    commission_params: Dict[str, Any] = field(default_factory=dict)
    enable_validation: bool = True
    emit_events: bool = True
    log_level: str = "INFO"
    # Optional per-asset financial metadata (engine/instruments/spec.py).
    # Purely additive - see Portfolio.__init__'s instrument_spec
    # docstring for the exact contract: None changes nothing; when set,
    # only opt-in *_currency() methods become usable, never
    # margin/risk/execution logic.
    instrument_spec: Optional[InstrumentSpec] = None
    # Limite diario do painel de automacao do Profit ("Risco"), em R$, com
    # o resultado do dia = realizado no dia + aberto (bruto, sem custos).
    # Ao bater: zera no preco em que o limite e atingido e recusa ordens
    # novas ate a data mudar. Ganho e perda no mesmo candle: vale a perda.
    # Exige instrument_spec (R$ por ponto). None = sem limite.
    limite_ganho_diario: Optional[Decimal] = None
    limite_perda_diaria: Optional[Decimal] = None


class ExecutionEngine:
    """
    Main execution engine orchestrator.
    
    Provides the interface between strategies and the execution system.
    Processes market data candle-by-candle and executes orders.
    
    Usage:
        # Initialize
        engine = ExecutionEngine(
            initial_cash=Decimal("100000"),
            slippage_model_type=SlippageModelType.PERCENTAGE,
            slippage_params={"percentage": Decimal("0.001")},
        )
        
        # Run backtest
        for candle in candles:
            engine.process_candle(candle)
            
            # Submit orders based on strategy logic
            if strategy_signal == "buy":
                engine.submit_order(market_buy("WDO", 10))
        
        # Get results
        report = engine.generate_report()
    """
    
    def __init__(
        self,
        config: Optional[ExecutionConfig] = None,
        **kwargs
    ):
        """
        Initialize execution engine.
        
        Args:
            config: Execution configuration
            **kwargs: Override config parameters
        """
        self._config = config or ExecutionConfig()
        
        # Apply kwargs overrides
        for key, value in kwargs.items():
            if hasattr(self._config, key):
                setattr(self._config, key, value)
        
        # Setup logging
        logging.basicConfig(level=getattr(logging, self._config.log_level))
        
        # Initialize components
        self._slippage_model = create_slippage_model(
            self._config.slippage_model_type,
            **self._config.slippage_params
        )
        
        self._commission_model = create_commission_model(
            self._config.commission_model_type,
            **self._config.commission_params
        )
        
        self._broker = Broker(
            slippage_model=self._slippage_model,
            commission_model=self._commission_model,
            default_margin_requirement=self._config.margin_requirement,
            tick_size=(
                self._config.instrument_spec.tick_size
                if self._config.instrument_spec else None
            ),
        )
        
        self._pnl_calculator: Optional[PnLCalculator] = (
            PnLCalculator(self._config.instrument_spec) if self._config.instrument_spec else None
        )

        self._portfolio = Portfolio(
            initial_cash=self._config.initial_cash,
            margin_requirement=self._config.margin_requirement,
            instrument_spec=self._config.instrument_spec,
        )

        # State
        self._current_time: Optional[datetime] = None
        self._initial_cash = self._config.initial_cash
        self._peak_equity = self._config.initial_cash
        self._max_drawdown = Decimal("0")
        # Absolute (points) value of the equity drop at the bar where
        # _max_drawdown (the percentage) was last updated - tracked
        # purely so max_drawdown_currency() below has something to
        # convert. Doesn't change _max_drawdown's own value or timing.
        self._max_drawdown_absolute: Decimal = Decimal("0")
        
        # Event queues
        self._events: deque = deque()
        
        # Order tracking
        self._all_orders: Dict[str, Order] = {}
        
        # Fill tracking for stats
        self._fills_by_symbol: Dict[str, List[Fill]] = {}
        
        # Trade history per symbol
        self._trades_by_symbol: Dict[str, List[dict]] = {}
        
        # Callbacks
        self._on_fill_callbacks: List[Callable[[Fill], None]] = []
        self._on_order_callbacks: List[Callable[[Order], None]] = []

        # Limite diario (ver ExecutionConfig.limite_*): dia corrente, o
        # realizado (pontos) no inicio dele, e se o limite ja parou o dia.
        self._limite_dia = None
        self._limite_realizado_inicio = Decimal("0")
        self._limite_parado = False
        if ((self._config.limite_ganho_diario is not None
             or self._config.limite_perda_diaria is not None)
                and self._config.instrument_spec is None):
            raise ValueError("limite diario em R$ exige instrument_spec")

        logger.info(
            f"ExecutionEngine initialized: Cash={self._config.initial_cash}, "
            f"Slippage={self._config.slippage_model_type.value}, "
            f"Commission={self._config.commission_model_type.value}"
        )
    
    @property
    def portfolio(self) -> Portfolio:
        """Access portfolio"""
        return self._portfolio
    
    @property
    def broker(self) -> Broker:
        """Access broker"""
        return self._broker
    
    @property
    def current_time(self) -> Optional[datetime]:
        """Current simulation time"""
        return self._current_time
    
    @property
    def cash(self) -> Decimal:
        """Current cash balance"""
        return self._portfolio.cash
    
    @property
    def equity(self) -> Decimal:
        """Current equity"""
        return self._portfolio.equity

    # ------------------------------------------------------------------
    # Currency conversions - opt-in, presentation-layer only. None of
    # these are read anywhere by order/fill/margin/execution logic in
    # this class; they exist purely for a caller (report/API layer)
    # that explicitly wants a monetary figure after the fact. Return
    # None (never a guessed number) when no instrument_spec was
    # configured on this engine.
    # ------------------------------------------------------------------

    def equity_currency(self) -> Optional[Decimal]:
        """Current equity in currency, or None if no instrument_spec was configured."""
        return self._portfolio.equity_currency()

    def realized_pnl_currency(self) -> Optional[Decimal]:
        return self._portfolio.realized_pnl_currency()

    def unrealized_pnl_currency(self) -> Optional[Decimal]:
        return self._portfolio.unrealized_pnl_currency()

    def total_pnl_currency(self) -> Optional[Decimal]:
        return self._portfolio.total_pnl_currency()

    def max_drawdown_currency(self) -> Optional[Decimal]:
        """Absolute value (currency) of the worst peak-to-trough equity
        drop observed so far, or None if no instrument_spec was
        configured. max_drawdown (the percentage) is unaffected by
        this and always available regardless."""
        if self._pnl_calculator is None:
            return None
        return self._pnl_calculator.points_to_currency(self._max_drawdown_absolute)

    def expectancy_currency(self) -> Optional[Decimal]:
        """Average P&L per closed trade, in currency, or None if no
        instrument_spec was configured. Built from the same per-trade
        realized_pnl figures _track_trade() already records for
        reporting - reads existing state, computes nothing new about
        execution."""
        if self._pnl_calculator is None:
            return None
        trade_pnls_points = [
            Decimal(str(trade["realized_pnl"]))
            for trades in self._trades_by_symbol.values()
            for trade in trades
            if trade["realized_pnl"] != 0
        ]
        return self._pnl_calculator.expectancy_currency(trade_pnls_points)

    @property
    def positions(self) -> Dict[str, Position]:
        """Current positions"""
        return self._portfolio.position_manager.get_open_positions()

    @property
    def pending_orders(self) -> List[Order]:
        """Pending orders"""
        return self._broker.pending_orders

    @property
    def slippage_model(self):
        """Slippage model instance"""
        return self._slippage_model

    @property
    def commission_model(self):
        """Commission model instance"""
        return self._commission_model

    def submit_order(self, order: Order) -> bool:
        """
        Submit an order to the broker.
        
        Args:
            order: Order to submit
        
        Returns:
            True if submitted successfully, False if rejected
        """
        if self._limite_parado:
            # o limite diario parou a automacao ate o pregao seguinte
            order.reject("Limite diario atingido", timestamp=self._current_time)
            return False
        if self._config.enable_validation:
            # Check buying power
            if not self._check_buying_power(order):
                logger.warning(f"Insufficient buying power for order: {order}")
                order.reject("Insufficient buying power", timestamp=self._current_time)
                self._emit_error(
                    error_type="validation",
                    message="Insufficient buying power",
                    order_id=order.id
                )
                return False
        
        # Submit to broker
        event = self._broker.submit_order(order, self._current_time)
        
        # Track order
        self._all_orders[order.id] = order
        
        # Notify callbacks
        for callback in self._on_order_callbacks:
            callback(order)
        
        # Emit event
        if self._config.emit_events:
            self._events.append(event)
        
        return order.status != OrderStatus.REJECTED
    
    def cancel_order(self, order_id: str) -> bool:
        """
        Cancel an order.
        
        Args:
            order_id: Order to cancel
        
        Returns:
            True if cancelled, False if not found
        """
        order = self._broker.cancel_order(order_id, timestamp=self._current_time)
        
        if order:
            # Notify callbacks
            for callback in self._on_order_callbacks:
                callback(order)
            
            return True
        
        return False
    
    def cancel_all_orders(self, symbol: Optional[str] = None) -> int:
        """
        Cancel all orders (optionally for a specific symbol).
        
        Args:
            symbol: Symbol to cancel orders for (None = all)
        
        Returns:
            Number of orders cancelled
        """
        if symbol:
            orders = self._broker.cancel_orders_for_symbol(symbol, timestamp=self._current_time)
        else:
            # Cancel all
            orders = []
            for order in self._broker.pending_orders:
                if self._broker.cancel_order(order.id, timestamp=self._current_time):
                    orders.append(order)
        
        for order in orders:
            for callback in self._on_order_callbacks:
                callback(order)

        return len(orders)

    def cancel_cover_orders(self) -> int:
        """
        Cancel every still-pending order tagged "cover".

        Rodada 58: mirrors the backtesting.py bridge (not in this repository)'s cancel_cover_orders(),
        which the NTSL runtime's _cover_position() already calls (when the
        execution engine exposes the method) before placing a new
        SellToCoverStop/SellToCoverLimit/BuyToCoverStop/BuyToCoverLimit
        order on the first cover call of a new bar. Without this, stale
        cover orders from earlier bars keep resting alongside newly placed
        ones, and Broker.get_all_orders()'s one-fill-per-candle rule
        (Rodada 29) can let a stale, wrongly-priced stop fill instead of
        the current one - or let several stack up unfilled while the
        position runs naked. ExecutionEngine had no such method until now,
        so grid/martingale strategies that resubmit cover orders every bar
        (e.g. estrategia_D.ntsl*.ntsl) could accumulate stale
        protective orders and end up with an unprotected position riding
        to the end of the data.

        Returns:
            Number of cover orders cancelled
        """
        orders = [
            order for order in self._broker.pending_orders
            if "cover" in order.tags
        ]
        for order in orders:
            self._broker.cancel_order(order.id, timestamp=self._current_time)

        for order in orders:
            for callback in self._on_order_callbacks:
                callback(order)

        return len(orders)

    def cancel_entry_orders(self) -> int:
        """
        Cancel every still-pending order tagged "entry".

        Rodada 61: mirrors the backtesting.py bridge (not in this repository)'s cancel_entry_orders(),
        which the NTSL runtime's _place_order() now calls (when the
        execution engine exposes the method) before placing a new plain
        entry order (BuyStop/SellStop/SellShortStop/*Limit - NOT a Cover
        order, those use cancel_cover_orders() above) on the first entry
        submission of a new bar. manual NTSL (Nelogica) 10.4: "Ordens que
        aumentem a exposicao para o mercado e foram enviadas ao final de
        um candle e que nao forem executadas ate o final do candle
        seguinte serao canceladas ou editadas quando o proximo candle
        finalizar" - a script that recomputes and resubmits its entry
        order every bar it wants one live (the ordinary NTSL pattern for
        a retest/breakout entry whose trigger price tracks the market)
        used to queue a brand new resting order alongside every earlier
        bar's still-unfilled one instead of replacing it, inflating the
        pending book and reserving margin against orders that were never
        meant to coexist.

        Returns:
            Number of entry orders cancelled
        """
        orders = [
            order for order in self._broker.pending_orders
            if "entry" in order.tags
        ]
        for order in orders:
            self._broker.cancel_order(order.id, timestamp=self._current_time)

        for order in orders:
            for callback in self._on_order_callbacks:
                callback(order)

        return len(orders)

    def process_candle(self, candle: Candle):
        """
        Process a candle (OHLCV bar).
        
        This is the main entry point for backtesting.
        Called for each candle in chronological order.
        
        Steps:
        1. Update current time
        2. Update portfolio with new prices
        3. Process orders through broker
        4. Apply fills to portfolio
        5. Update P&L and drawdown
        6. Emit events
        
        Args:
            candle: Candle data
        """
        self._current_time = candle.timestamp
        self._virar_dia_do_limite(candle)

        logger.debug(
            f"Processing candle: {candle.symbol} @ {candle.timestamp} "
            f"O:{candle.open} H:{candle.high} L:{candle.low} C:{candle.close}"
        )
        
        # Update portfolio prices
        self._portfolio.update_price(candle.symbol, candle.close, timestamp=candle.timestamp)

        # Create market event
        market_event = MarketEvent(
            timestamp=candle.timestamp,
            symbol=candle.symbol,
            open=candle.open,
            high=candle.high,
            low=candle.low,
            close=candle.close,
            volume=candle.volume,
            data=_dados_do_evento(candle),
        )

        # Process orders through broker
        fills = self._broker.process_market_event(market_event)

        # Apply fills to portfolio
        for fill in fills:
            self._apply_fill(fill, candle.close)

        self._checar_limite_diario(candle)

        # Update drawdown
        self._update_drawdown()
        
        # Emit events
        if self._config.emit_events:
            self._events.append(market_event)
            
            for fill_event in self._broker.get_fill_events():
                self._events.append(fill_event)
            
            for order_event in self._broker.get_order_events():
                self._events.append(order_event)

    # -----------------------------------------------------------------
    # Limite diario (painel de automacao do Profit)
    # -----------------------------------------------------------------

    def _tem_limite_diario(self) -> bool:
        return (self._config.limite_ganho_diario is not None
                or self._config.limite_perda_diaria is not None)

    def _virar_dia_do_limite(self, candle: Candle) -> None:
        if not self._tem_limite_diario():
            return
        dia = candle.timestamp.date()
        if dia != self._limite_dia:
            self._limite_dia = dia
            self._limite_realizado_inicio = self._portfolio.realized_pnl
            self._limite_parado = False

    def _checar_limite_diario(self, candle: Candle) -> None:
        """Resultado do dia (realizado no dia + aberto) bateu o limite dentro
        deste candle? Zera no preco em que bate e para o dia."""
        if not self._tem_limite_diario() or self._limite_parado:
            return
        ganho = self._config.limite_ganho_diario
        perda = self._config.limite_perda_diaria
        spec = self._config.instrument_spec
        pv, tick = Decimal(str(spec.point_value)), Decimal(str(spec.tick_size))
        realizado = (self._portfolio.realized_pnl - self._limite_realizado_inicio) * pv
        pos = self._portfolio.position_manager.get_position(candle.symbol)
        if pos is None or pos.is_flat:
            if ((ganho is not None and realizado >= Decimal(str(ganho)))
                    or (perda is not None and realizado <= -Decimal(str(perda)))):
                self._parar_dia(candle.symbol)
            return

        q, pm, comprado = abs(pos.quantity), pos.avg_entry_price, pos.is_long
        sinal = Decimal(1) if comprado else Decimal(-1)

        def preco_para(resultado: Decimal) -> Decimal:
            return pm + sinal * (resultado - realizado) / (q * pv)

        def no_tick(p: Decimal, para_cima: bool) -> Decimal:
            n = p / tick
            n = n.to_integral_value(rounding="ROUND_CEILING" if para_cima else "ROUND_FLOOR")
            return n * tick

        favoravel = candle.high if comprado else candle.low
        adverso = candle.low if comprado else candle.high
        gap = candle.timeframe != CandleTimeframe.RENKO   # no Renko a abertura nao e preco
        preco = None
        if perda is not None:
            p = no_tick(preco_para(-Decimal(str(perda))), para_cima=not comprado)  # arredonda contra
            if (adverso - p) * sinal <= 0:
                preco = min(p, candle.open) if (gap and comprado) else (
                    max(p, candle.open) if gap else p)
        if preco is None and ganho is not None:
            p = no_tick(preco_para(Decimal(str(ganho))), para_cima=comprado)
            if (favoravel - p) * sinal >= 0:
                preco = max(p, candle.open) if (gap and comprado) else (
                    min(p, candle.open) if gap else p)
        if preco is None:
            return
        self._zerar_no_limite(candle, pos, preco)
        self._parar_dia(candle.symbol)

    def _zerar_no_limite(self, candle: Candle, pos, preco: Decimal) -> None:
        from .orders import market_buy, market_sell
        self.cancel_all_orders(candle.symbol)
        q = abs(pos.quantity)
        ordem = (market_sell if pos.is_long else market_buy)(symbol=candle.symbol, quantity=q)
        self._broker.submit_order(ordem, self._current_time)
        self._all_orders[ordem.id] = ordem
        evento = MarketEvent(timestamp=candle.timestamp, symbol=candle.symbol, open=preco,
                             high=candle.high, low=candle.low, close=candle.close,
                             volume=candle.volume)
        for fill in self._broker._process_market_order(ordem, evento, base_price=preco):
            self._apply_fill(fill, candle.close)
        logger.info(f"Limite diario: zerado {q} a {preco} em {candle.timestamp}")

    def _parar_dia(self, symbol: str) -> None:
        self.cancel_all_orders(symbol)
        self._limite_parado = True

    def recheck_same_bar_fills(self, candle: Candle) -> None:
        """Rodada 64: re-check the broker's resting orders against THIS
        SAME candle a second time, for a cover order NTSLRuntime just
        placed while running this very candle's script body - see
        NTSLRuntime._check_same_bar_cover_completion().

        process_candle() already ran once for this candle, before that
        script body executed (the strategy pipeline's own step
        ordering: exec_engine.process_candle() runs, then
        Strategy.on_bar()). Any order the script places THIS bar was
        placed too late to be seen by that first pass, and would
        otherwise only ever be checked starting the NEXT candle - one
        bar later than a resting order placed immediately after a real
        fill would actually experience.

        Deliberately skips process_candle()'s price-update and event-
        emission steps - those already ran once for this candle; only
        orders newly eligible since then (i.e. the one(s) just placed)
        need processing. Already-filled or already-inactive orders are
        untouched (Broker.process_market_event skips them), so calling
        this a second time for the same candle is safe even when
        nothing new was placed.

        Passes skip_market_orders=True: only CONDITIONAL (limit/stop)
        cover orders may fill on this second pass. A market order
        placed mid-bar must wait for the next candle's open, because
        market fills are priced at ``event.open`` - already in the past
        once the script body has run. See that parameter's docstring in
        Broker.process_market_event for the real-export evidence."""
        market_event = MarketEvent(
            timestamp=candle.timestamp,
            symbol=candle.symbol,
            open=candle.open,
            high=candle.high,
            low=candle.low,
            close=candle.close,
            volume=candle.volume,
            data=_dados_do_evento(candle),
        )
        fills = self._broker.process_market_event(market_event, skip_market_orders=True)
        for fill in fills:
            self._apply_fill(fill, candle.close)
        if fills:
            self._checar_limite_diario(candle)
        self._update_drawdown()

    def _apply_fill(self, fill: Fill, current_price: Decimal):
        """
        Apply a fill to the portfolio.
        
        Updates positions, cash, and tracks fill data.
        """
        # Calculate realized P&L for position changes
        realized_pnl = Decimal("0")
        
        position = self._portfolio.position_manager.get_position(fill.symbol)
        
        # Calculate realized P&L if reducing position
        if not position.is_flat:
            if fill.side == "sell" and position.is_long:
                # Closing long: realized = (fill_price - avg_entry) * quantity
                close_qty = min(fill.quantity, position.quantity)
                realized_pnl = (fill.price - position.avg_entry_price) * close_qty
            elif fill.side == "buy" and position.is_short:
                # Closing short: realized = (avg_entry - fill_price) * quantity
                close_qty = min(fill.quantity, position.quantity)
                realized_pnl = (position.avg_entry_price - fill.price) * close_qty
        
        # Apply to portfolio
        self._portfolio.apply_fill(
            symbol=fill.symbol,
            quantity=fill.quantity,
            price=fill.price,
            side=fill.side,
            realized_pnl=realized_pnl,
            commission=fill.commission,
            fill_id=fill.id,
            timestamp=fill.timestamp,
        )
        
        # Track fill
        if fill.symbol not in self._fills_by_symbol:
            self._fills_by_symbol[fill.symbol] = []
        self._fills_by_symbol[fill.symbol].append(fill)
        
        # Track trade for stats
        self._track_trade(fill, realized_pnl)
        
        # Notify callbacks
        for callback in self._on_fill_callbacks:
            callback(fill)
        
        logger.info(f"Fill applied: {fill}")
    
    def _track_trade(self, fill: Fill, realized_pnl: Decimal):
        """Track trade for statistics"""
        if fill.symbol not in self._trades_by_symbol:
            self._trades_by_symbol[fill.symbol] = []
        
        self._trades_by_symbol[fill.symbol].append({
            "timestamp": fill.timestamp,
            "side": fill.side,
            "quantity": float(fill.quantity),
            "price": float(fill.price),
            "commission": float(fill.commission),
            "slippage": float(fill.slippage),
            "realized_pnl": float(realized_pnl),
        })
    
    def _check_buying_power(self, order: Order) -> bool:
        """
        Check if there's sufficient buying power for an order.

        Considers the *net* impact of the order on position:
        - Opening a new position -> requires margin normally.
        - Increasing an existing position -> requires margin only for the
          additional quantity.
        - Reducing an existing position -> does NOT require additional
          margin; the reduction frees margin instead.
        - Fully closing an existing position -> does NOT require margin.
        - Reversing a position (e.g. LONG -> SELL larger than position) ->
          requires margin only for the *excess* quantity that opens a
          position in the opposite direction.

        Rodada 55: neither `current_qty` nor `available_margin` used to
        account for orders already resting in the broker's book - only
        the FILLED position. A script that queues a ladder of same-side
        LIMIT orders (e.g. a grid strategy's `for i := 1 to 20 do
        BuyLimit(...)`, re-armed every bar it holds a position) had
        every one of those orders validated independently against the
        same not-yet-updated filled position: each looked individually
        affordable in isolation, so all of them got accepted, then
        cascade-filled as price drifted through the grid over the
        following hours - margin was never actually reserved for any of
        them until the moment they filled, which is too late to reject
        anything. Reproduced on a real optimization run: position size
        grew to 1,036,490 contracts and equity went to -R$1.6 billion on
        a WIN grid strategy, entirely inside orders that had each
        individually "passed" this check (see
        the development history, Rodada 55).

        Fixed by treating every other pending order for this symbol as
        already-reserved exposure, the same way a real broker's buying
        power calculation does: its signed quantity folds into
        `current_qty` (so a resting protective exit still correctly
        frees margin instead of costing more, exactly as before), and
        its own notional separately reduces `available_margin` (so the
        Nth rung of a same-direction ladder is checked against what
        rungs 1..N-1 have already committed, not against the same
        untouched cash balance each of them saw). The two are meant to
        be read together, not each in isolation - see the inline check
        below for the "cash >= cumulative reserved" identity this
        reduces to.
        """
        if order.order_type in [OrderType.LIMIT, OrderType.STOP_LIMIT]:
            price = order.limit_price or order.stop_price
        else:
                    price = Decimal("0")
                    position = self._portfolio.position_manager.get_position(order.symbol)
                    if position and position.current_price > Decimal("0"):
                        price = position.current_price
                    if price == Decimal("0"):
                        # Fallback to _last_price from broker
                        if hasattr(self, '_broker') and hasattr(self._broker, '_last_price'):
                            last_price = self._broker._last_price.get(order.symbol, Decimal("0"))
                            if last_price > Decimal("0"):
                                price = last_price
                    if price == Decimal("0"):
                        logger.debug(f"Buying power check: no price available for {order}, allowing")
                        return True  # Can't validate without price

        order_qty = order.quantity
        if order.side == OrderSide.SELL:
            order_qty = -order_qty

        current_position = self._portfolio.position_manager.get_position(order.symbol)
        raw_qty = Decimal("0")
        if current_position and not current_position.is_flat:
            if current_position.is_long:
                raw_qty = current_position.quantity
            else:
                raw_qty = -current_position.quantity

        # Rodada 55/56: every other order still resting in the book for
        # this symbol folds into the classification baseline too - not
        # yet filled, but each could fill later exactly like this one,
        # so margin has to be reserved for it now, not at fill time
        # (fill time is too late to reject anything). That is correct
        # for a same-direction ladder (each rung really is an additional
        # commitment needing margin reserved against the others).
        #
        # Rodada 59: it is wrong once a bracket's two exit legs (e.g.
        # SellToCoverStop + SellToCoverLimit on the same long) can both
        # rest at once - they are mutually exclusive alternatives, not
        # stacked commitments, so together they can reduce at most the
        # position's own size, never more:
        #  - For THIS order, when it itself REDUCES the position (same
        #    side as an existing opposite-side exit), classifying it
        #    against the pending-netted baseline is simply wrong: two
        #    23-lot exit legs on a 23-lot long net the baseline to 0,
        #    which reads as "opening a new position" and gets the
        #    second leg (the stop-loss) rejected for insufficient
        #    margin - reproduced for real on estrategia_D.ntsl
        #    (WIN 15min): the stop was rejected every bar from
        #    2026-08-05 onward, and the position rode unprotected to a
        #    six-figure loss. So a reducing order is classified against
        #    the RAW filled position only, ignoring pending orders
        #    entirely - it needs no margin of its own regardless of
        #    what else is resting.
        #  - For an INCREASING order, once both exit legs from the point
        #    above are actually resting together, folding their combined
        #    (uncapped) pending quantity in pushes the baseline past
        #    zero into a phantom short - a first attempt at this fix
        #    left this branch unclamped and a subsequent grid BUY rung
        #    got misread as "reducing" that phantom short, needing zero
        #    new margin, letting the grid stack unchecked to 190
        #    contracts and -R$539k on the same dataset. So the
        #    opposite-direction (exit) contribution here is capped at
        #    the position's own size - it can free margin the exits
        #    already claim, but never more than that.
        is_reducing = raw_qty != Decimal("0") and (
            (raw_qty > 0 and order.side == OrderSide.SELL)
            or (raw_qty < 0 and order.side == OrderSide.BUY)
        )

        if is_reducing:
            current_qty = raw_qty
            pending_reserved_notional = Decimal("0")
        elif raw_qty > Decimal("0"):
            same_dir_qty = self._broker.pending_qty(order.symbol, OrderSide.BUY)
            opp_dir_qty = min(self._broker.pending_qty(order.symbol, OrderSide.SELL), raw_qty)
            current_qty = raw_qty + same_dir_qty - opp_dir_qty
            pending_reserved_notional = self._broker.reserved_notional(order.symbol, order.side)
        elif raw_qty < Decimal("0"):
            same_dir_qty = self._broker.pending_qty(order.symbol, OrderSide.SELL)
            opp_dir_qty = min(self._broker.pending_qty(order.symbol, OrderSide.BUY), -raw_qty)
            current_qty = raw_qty - same_dir_qty + opp_dir_qty
            pending_reserved_notional = self._broker.reserved_notional(order.symbol, order.side)
        else:
            # Flat, unchanged from before Rodada 59: fold in every
            # pending order regardless of direction.
            current_qty = self._broker.pending_signed_qty(order.symbol)
            pending_reserved_notional = self._broker.reserved_notional(order.symbol, order.side)

        net_qty = current_qty + order_qty
        new_exposure_qty = Decimal("0")

        if current_qty == Decimal("0"):
            # Opening a NEW position
            new_exposure_qty = abs(order_qty)
            classification = "OPEN"
        elif (current_qty > 0 and order_qty > 0) or (current_qty < 0 and order_qty < 0):
            # Increasing EXISTING position (same direction)
            new_exposure_qty = abs(order_qty)
            classification = "INCREASE"
        elif (current_qty > 0 and net_qty < 0) or (current_qty < 0 and net_qty > 0):
            # REVERSING position (e.g. LONG -> SELL larger than current position)
            new_exposure_qty = abs(net_qty)
            classification = "REVERSE"
        else:
            # REDUCING or CLOSING position (includes flat after close)
            new_exposure_qty = Decimal("0")
            classification = "REDUCE/CLOSE"

        # * point_value converts the points-denominated exposure
        # (qty * price, both in raw quoted points) into the same
        # currency initial_cash is already in - 1 (no-op) when the
        # portfolio has no instrument_spec configured, unchanged from
        # before. Without it, a point-quoted B3 future like WIN
        # (~194000 pts) requires ~R$19400 of "margin" for a single
        # contract under a 10% margin_requirement, when the real WIN
        # point_value is R$0.20/pt - confirmed via a real backtest that
        # got 0 fills, every signal rejected for "insufficient margin"
        # (the development history, Rodada 35).
        required_margin = new_exposure_qty * price * self._portfolio.margin_requirement * self._portfolio.point_value
        # Reserved-by-other-pending-orders margin, in the same currency
        # as required_margin above (see the Rodada 55 note on
        # pending_reserved_notional's construction).
        pending_reserved_margin = (
            pending_reserved_notional * self._portfolio.margin_requirement * self._portfolio.point_value
        )
        available_margin = self._portfolio.get_available_margin() - pending_reserved_margin

        result = available_margin >= required_margin
        logger.debug(
            f"Buying power check: order={order}, class={classification}, "
            f"current_qty={current_qty}, order_qty={order_qty}, net_qty={net_qty}, "
            f"new_exposure={new_exposure_qty}, price={price}, "
            f"pending_reserved_margin={pending_reserved_margin}, "
            f"required={required_margin}, available={available_margin}, result={result}"
        )
        return result
    def _update_drawdown(self):
        """Track drawdown metrics"""
        current_equity = self._portfolio.equity

        if current_equity > self._peak_equity:
            self._peak_equity = current_equity

        if self._peak_equity > Decimal("0"):
            drawdown = (self._peak_equity - current_equity) / self._peak_equity
            if drawdown > self._max_drawdown:
                self._max_drawdown = drawdown
                self._max_drawdown_absolute = self._peak_equity - current_equity
    
    def _emit_error(
        self,
        error_type: str,
        message: str,
        order_id: Optional[str] = None,
        symbol: Optional[str] = None
    ):
        """Emit error event"""
        event = ErrorEvent(
            error_type=error_type,
            message=message,
            order_id=order_id,
            symbol=symbol,
        )
        self._events.append(event)
    
    # Event callbacks
    def on_fill(self, callback: Callable[[Fill], None]):
        """Register fill callback"""
        self._on_fill_callbacks.append(callback)
    
    def on_order(self, callback: Callable[[Order], None]):
        """Register order callback"""
        self._on_order_callbacks.append(callback)
    
    # Report generation
    def generate_report(self) -> ExecutionReport:
        """
        Generate complete execution report.
        
        Aggregates all trades, fills, and performance metrics.
        """
        report = ExecutionReport(
            symbol=next(iter(self._fills_by_symbol.keys()), ""),
            total_orders=len(self._all_orders),
            filled_orders=len([
                o for o in self._all_orders.values()
                if o.status == OrderStatus.FILLED
            ]),
            cancelled_orders=len([
                o for o in self._all_orders.values()
                if o.status == OrderStatus.CANCELLED
            ]),
            rejected_orders=len([
                o for o in self._all_orders.values()
                if o.status == OrderStatus.REJECTED
            ]),
            pending_orders=len(self._broker.pending_orders),
            total_fills=len(sum(self._fills_by_symbol.values(), [])),
            total_commission=sum(
                f.commission for fills in self._fills_by_symbol.values()
                for f in fills
            ),
            total_slippage=sum(
                f.slippage for fills in self._fills_by_symbol.values()
                for f in fills
            ),
            total_pnl=self._portfolio.total_pnl,
            realized_pnl=self._portfolio.realized_pnl,
            unrealized_pnl=self._portfolio.unrealized_pnl,
        )
        
        # Calculate trade stats per symbol
        for symbol, trades in self._trades_by_symbol.items():
            stats = self._calculate_trade_stats(symbol, trades)
            report.trade_stats[symbol] = stats
        
        # Final positions
        for symbol, position in self._portfolio.position_manager.get_open_positions().items():
            report.final_positions[symbol] = position.to_dict()
        
        # ROE
        if self._initial_cash > Decimal("0"):
            report.roe = self._portfolio.total_pnl / self._initial_cash
        
        return report
    
    def _calculate_trade_stats(self, symbol: str, trades: List[dict]) -> TradeStats:
        """Calculate statistics for a symbol"""
        stats = TradeStats(symbol=symbol)
        
        if not trades:
            return stats
        
        wins = []
        losses = []
        
        for trade in trades:
            pnl = Decimal(str(trade["realized_pnl"]))
            
            if pnl > Decimal("0"):
                stats.winning_trades += 1
                wins.append(pnl)
            elif pnl < Decimal("0"):
                stats.losing_trades += 1
                losses.append(abs(pnl))
            else:
                stats.break_even_trades += 1
            
            stats.total_pnl += pnl
            stats.total_commission += Decimal(str(trade["commission"]))
            stats.total_slippage += Decimal(str(trade["slippage"]))
            
            if pnl > stats.largest_win:
                stats.largest_win = pnl
            if pnl < stats.largest_loss:
                stats.largest_loss = pnl
        
        stats.total_trades = len(trades)
        stats.gross_profit = sum(wins) if wins else Decimal("0")
        stats.gross_loss = sum(losses) if losses else Decimal("0")
        
        stats.avg_win = stats.gross_profit / Decimal(len(wins)) if wins else Decimal("0")
        stats.avg_loss = stats.gross_loss / Decimal(len(losses)) if losses else Decimal("0")
        
        return stats
    
    def get_events(self) -> List[Any]:
        """Get and clear event queue"""
        events = list(self._events)
        self._events.clear()
        return events
    
    def get_state(self) -> dict:
        """Get current engine state"""
        return {
            "current_time": self._current_time.isoformat() if self._current_time else None,
            "cash": float(self._portfolio.cash),
            "equity": float(self._portfolio.equity),
            "positions": {
                symbol: pos.to_dict()
                for symbol, pos in self.positions.items()
            },
            "pending_orders": len(self.pending_orders),
            "total_fills": len(sum(self._fills_by_symbol.values(), [])),
            "drawdown": {
                "current": float((self._peak_equity - self._portfolio.equity) / self._peak_equity) if self._peak_equity > 0 else 0,
                "max": float(self._max_drawdown),
            },
        }
    
    def __str__(self) -> str:
        return (
            f"ExecutionEngine(Cash: {self.cash}, Equity: {self.equity}, "
            f"Positions: {len(self.positions)}, "
            f"Pending Orders: {len(self.pending_orders)})"
        )