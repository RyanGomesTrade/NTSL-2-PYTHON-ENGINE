"""
Broker / Order Matching Engine

Simulates a real broker order book and matching engine.
Processes orders candle-by-candle with realistic fill logic.

Supports:
- Market orders (fill at current price)
- Limit orders (fill only at limit price or better)
- Stop orders (trigger at stop price, then market)
- Stop-limit orders (trigger at stop, then limit)
- Partial fills
- Order cancellation
- Time-in-force policies
"""

from dataclasses import dataclass, field, replace
from datetime import datetime
from decimal import Decimal
from typing import Optional, List, Dict, Tuple
from collections import deque
import logging

from .orders import Order, OrderType, OrderSide, OrderStatus, TimeInForce
from .fills import Fill
from .events import MarketEvent, OrderEvent, FillEvent
from .slippage import SlippageModel, NoSlippage
from .commission import CommissionModel, NoCommission

logger = logging.getLogger(__name__)


def _e_renko(event: MarketEvent) -> bool:
    """O evento e um box Renko (ExecutionEngine marca ``data["renko"]``)."""
    return bool((event.data or {}).get("renko"))


def _preco_no_caminho(caminho: List[Decimal], t: float) -> Decimal:
    """Preco no instante `t` do caminho (t inteiro = vertice k; fracao =
    linha reta entre o vertice k e o k+1)."""
    k = min(int(t), len(caminho) - 1)
    if k >= len(caminho) - 1:
        return caminho[-1]
    a, b = caminho[k], caminho[k + 1]
    return a + (b - a) * Decimal(str(t - k))


def _tempo_de_toque(caminho: List[Decimal], t0: float,
                    order: Order) -> Optional[Tuple[float, Decimal]]:
    """Primeiro instante >= t0 em que o caminho do box satisfaz a ordem, e o
    preco nesse instante (o ponto de partida, se ela ja estava satisfeita
    nele; senao o proprio preco da ordem). None se o box nunca a toca."""
    if order.order_type == OrderType.LIMIT:
        nivel, desce = order.limit_price, order.side == OrderSide.BUY
    elif order.order_type in (OrderType.STOP, OrderType.STOP_LIMIT):
        nivel, desce = order.stop_price, order.side == OrderSide.SELL
    else:
        return None
    if nivel is None:
        return None

    def satisfeita(p: Decimal) -> bool:
        return p <= nivel if desce else p >= nivel

    inicio = _preco_no_caminho(caminho, t0)
    if satisfeita(inicio):
        return t0, inicio
    k0 = int(t0)
    pontos = [(t0, inicio)] + [(float(k), caminho[k]) for k in range(k0 + 1, len(caminho))]
    for (ta, a), (tb, b) in zip(pontos, pontos[1:]):
        if satisfeita(b) and a != b:
            frac = float(abs(nivel - a) / abs(b - a))
            return ta + (tb - ta) * frac, nivel
    return None


@dataclass
class OrderBook:
    """
    Simple order book for tracking pending orders.

    Maintains separate queues for buy and sell orders.
    Orders are matched based on price-time priority.
    """

    buy_orders: Dict[str, Order] = field(default_factory=dict)
    sell_orders: Dict[str, Order] = field(default_factory=dict)

    # (symbol, side) -> sum of quantity*reference_price for every order
    # currently resting in the book on that side. Kept incrementally in
    # add_order()/remove_order() (this dataclass's only two mutation
    # points - every cancel/fill/expiry path in Broker routes through
    # remove_order()) specifically so ExecutionEngine._check_buying_power
    # can look this up in O(1) instead of scanning every pending order on
    # every single new order submitted (Rodada 56: a grid strategy
    # resting 50-200+ orders turned that per-order scan into ~2.8M
    # comparisons over just 3,000 bars, measured directly - the O(n)
    # scan the Rodada 55 margin fix added was correct but not cheap
    # enough to submit orders in a hot loop).
    _reserved_notional: Dict[Tuple[str, OrderSide], Decimal] = field(default_factory=dict)
    # symbol -> signed pending quantity (BUY positive, SELL negative),
    # net across both sides - lets _check_buying_power's classification
    # baseline (which folds in ALL resting orders, not just same-side)
    # also be an O(1) lookup instead of a scan.
    _pending_signed_qty: Dict[str, Decimal] = field(default_factory=dict)
    # (symbol, side) -> unsigned pending quantity resting on that side,
    # kept the same way as _reserved_notional above. Rodada 59:
    # _check_buying_power needs same-side and opposite-side pending
    # quantity separately (not just the net) to cap how much an
    # opposite-direction pending order can reduce the classification
    # baseline - see the note there.
    _pending_qty_by_side: Dict[Tuple[str, OrderSide], Decimal] = field(default_factory=dict)

    @staticmethod
    def _reference_price(order: Order) -> Decimal:
        """Price used to reserve margin for a resting order - its own
        limit/stop price, matching what it would actually fill at."""
        return order.limit_price or order.stop_price or Decimal("0")

    def reserved_notional(self, symbol: str, side: OrderSide) -> Decimal:
        """Sum of quantity*reference_price for orders resting on this
        side of this symbol - O(1), see _reserved_notional above."""
        return self._reserved_notional.get((symbol, side), Decimal("0"))

    def pending_signed_qty(self, symbol: str) -> Decimal:
        """Net signed quantity (BUY positive, SELL negative) resting for
        this symbol, both sides combined - O(1), see
        _pending_signed_qty above."""
        return self._pending_signed_qty.get(symbol, Decimal("0"))

    def pending_qty(self, symbol: str, side: OrderSide) -> Decimal:
        """Unsigned quantity resting on this side of this symbol - O(1),
        see _pending_qty_by_side above."""
        return self._pending_qty_by_side.get((symbol, side), Decimal("0"))

    def add_order(self, order: Order):
        """Add order to book"""
        if order.side == OrderSide.BUY:
            self.buy_orders[order.id] = order
        else:
            self.sell_orders[order.id] = order
        key = (order.symbol, order.side)
        self._reserved_notional[key] = (
            self._reserved_notional.get(key, Decimal("0"))
            + order.quantity * self._reference_price(order)
        )
        self._pending_qty_by_side[key] = self._pending_qty_by_side.get(key, Decimal("0")) + order.quantity
        signed_qty = order.quantity if order.side == OrderSide.BUY else -order.quantity
        self._pending_signed_qty[order.symbol] = self._pending_signed_qty.get(order.symbol, Decimal("0")) + signed_qty

    def remove_order(self, order_id: str) -> Optional[Order]:
        """Remove order from book"""
        order = self.buy_orders.pop(order_id, None) or self.sell_orders.pop(order_id, None)
        if order is not None:
            key = (order.symbol, order.side)
            remaining = self._reserved_notional.get(key, Decimal("0")) - order.quantity * self._reference_price(order)
            # Clamp at zero - guards against float/Decimal drift ever
            # taking this negative, which would silently under-reserve
            # margin for every order checked afterwards.
            self._reserved_notional[key] = remaining if remaining > 0 else Decimal("0")
            remaining_qty = self._pending_qty_by_side.get(key, Decimal("0")) - order.quantity
            self._pending_qty_by_side[key] = remaining_qty if remaining_qty > 0 else Decimal("0")
            signed_qty = order.quantity if order.side == OrderSide.BUY else -order.quantity
            self._pending_signed_qty[order.symbol] = self._pending_signed_qty.get(order.symbol, Decimal("0")) - signed_qty
        return order
    
    def get_order(self, order_id: str) -> Optional[Order]:
        """Get order by ID"""
        return self.buy_orders.get(order_id) or self.sell_orders.get(order_id)
    
    def get_all_orders(self) -> List[Order]:
        """Get all pending orders, oldest-submitted first.

        Rodada 58: used to return `list(buy_orders.values()) +
        list(sell_orders.values())` - every BUY order before every SELL
        order, regardless of which was actually submitted first that
        bar. Combined with process_market_event()'s "at most one
        conditional order fills per candle" rule (Rodada 29 - a
        deliberate, still-correct safety guard against one OHLC candle
        filling two different resting orders in an order the candle
        can't actually prove), this gave every BUY order an unconditional
        priority over every SELL order competing for that bar's single
        conditional-fill slot, no matter which one the strategy actually
        placed first or which one the market really touched first.

        For a grid/martingale strategy - which by design always has a
        ladder of resting same-side entry orders below the market - this
        silently starved the protective stop-loss it also keeps
        resting: on a bar where price is falling *and* both a grid BUY
        leg and the protective SELL stop are eligible to fill, the BUY
        leg (checked first, purely because it lives in a dict iterated
        before sell_orders) always wins the slot, so the stop is
        skipped and simply re-submitted next bar - only to lose the
        same race again. Reproduced for real (estrategia_D.ntsl
        on WIN, 15min): a stop-limit at 189616-189666 sat untouched
        while 10 more grid BUY fills dragged the position from 19 to 29
        contracts at prices from 189905 down to 188130 - every one of
        those bars' lows was already through the stop's trigger, but a
        grid BUY fill claimed the slot first every single time. The
        position was never protected again and rode the rest of the
        dataset unstopped.

        Sorting by Order.seq instead - a strictly-increasing counter
        assigned once per Order() construction, process-lifetime
        unique regardless of what created_at claims - restores
        whichever order the strategy's own code placed first that bar
        (here, the protective SellToCoverStop/SellToCoverLimit calls,
        which this strategy places before its grid-adding BuyLimit
        calls) as the one that gets first claim on the bar's single
        conditional-fill slot, instead of an accidental BUY-side bias
        with no connection to intent or actual timing.

        NOT sorted by created_at: a first attempt at this fix used
        created_at, and it passed every unit test built around it (each
        test's two Order()s get genuinely distinct wall-clock
        timestamps) while doing almost nothing for the real bug it was
        meant to fix. The reason is created_at's OTHER job: callers
        driving an actual backtest stamp it with the SIMULATED candle
        timestamp (see NTSLRuntime._place_order -> limit_buy/stop_sell/
        etc.'s created_at= argument), not datetime.now(), so the
        backtest stays reproducible and doesn't depend on how fast the
        machine runs it. That means every order a strategy places
        within the same on_bar() call - a grid's dozen BuyLimit legs
        alongside its SellToCoverStop, all in one bar - shares one
        identical created_at, so sorting by it is a no-op tie every
        time, and Python's stable sort silently falls back to... the
        original buy-orders-then-sell-orders order, the exact bug this
        was supposed to fix. Confirmed on the real repro (WIN grid
        strategy): 21 orders resting in the same bar shared a single
        created_at value. seq has no such collision - it's assigned at
        construction time regardless of what the caller says the
        simulated time is.
        """
        return sorted(
            list(self.buy_orders.values()) + list(self.sell_orders.values()),
            key=lambda o: o.seq,
        )
    
    def get_orders_for_symbol(self, symbol: str) -> List[Order]:
        """Get all pending orders for a symbol"""
        return [
            order for order in self.get_all_orders()
            if order.symbol == symbol
        ]
    
    def remove_orders_for_symbol(self, symbol: str) -> List[Order]:
        """Remove and return all orders for a symbol"""
        orders = self.get_orders_for_symbol(symbol)
        for order in orders:
            self.remove_order(order.id)
        return orders
    
    @property
    def order_count(self) -> int:
        """Total number of pending orders"""
        return len(self.buy_orders) + len(self.sell_orders)


class Broker:
    """
    Broker simulation with order matching and execution.
    
    Processes orders against candle data:
    - Market orders: fill at candle close (or OHLC extremes for better accuracy)
    - Limit orders: fill if candle trades at or through limit price
    - Stop orders: trigger if candle trades at or through stop price
    - Stop-limit: trigger like stop, then fill like limit
    
    Features:
    - Realistic fill logic (no future data)
    - Partial fills supported
    - Slippage modeling
    - Commission calculation
    - Time-in-force enforcement
    - Order validation
    """
    
    def __init__(
        self,
        slippage_model: Optional[SlippageModel] = None,
        commission_model: Optional[CommissionModel] = None,
        default_margin_requirement: Decimal = Decimal("0.1"),
        tick_size: Optional[Decimal] = None,
    ):
        """
        Initialize broker.
        
        Args:
            slippage_model: Model for calculating slippage
            commission_model: Model for calculating commission
            default_margin_requirement: Default margin requirement (10%)
            tick_size: Instrument minimum price increment, forwarded to
                the slippage model. Without it the tick-based models
                fall back to their own signature default of 0.05, which
                silently scales the configured slippage by the wrong
                factor on any instrument whose tick is not 0.05 - on WIN
                (tick 5) one configured tick becomes one hundredth of a
                tick, so a run looks like it priced execution cost when
                it did not. None keeps the model default, preserving old
                behavior for callers that never supplied a spec.
        """
        self._order_book = OrderBook()
        self._tick_size = tick_size
        self._slippage_model = slippage_model or NoSlippage()
        self._commission_model = commission_model or NoCommission()
        self._margin_requirement = default_margin_requirement
        
        # Fill history
        self._fills: List[Fill] = []
        
        # Last known price per symbol (updated on each market event).
        # Used to validate GTX (post-only) orders at submission time.
        self._last_price: Dict[str, Decimal] = {}
        # Renko: (data, fechamento) do ultimo box por simbolo - ponto de
        # partida do caminho do box seguinte (ver process_market_event) - e
        # o caminho do box em processamento, com o instante do ultimo fill
        # (a segunda passada do mesmo box so ve o caminho DEPOIS dele).
        self._ultimo_box: Dict[str, Tuple[object, Decimal]] = {}
        self._renko_box: Dict[str, object] = {"chave": None, "caminho": None, "t": 0.0}

        # Event queues
        self._order_events: deque[OrderEvent] = deque()
        self._fill_events: deque[FillEvent] = deque()
    
    def _slippage_tick_kwarg(self) -> dict:
        """tick_size for the slippage model, or nothing when unknown.

        Passing an explicit None would override the model's own default
        and trip its tick_size > 0 validation, so an unset tick simply
        omits the argument.
        """
        return {"tick_size": self._tick_size} if self._tick_size else {}

    @property
    def order_book(self) -> OrderBook:
        """Access order book"""
        return self._order_book
    
    @property
    def fills(self) -> List[Fill]:
        """Get all fills"""
        return self._fills.copy()
    
    @property
    def pending_orders(self) -> List[Order]:
        """Get all pending orders"""
        return self._order_book.get_all_orders()

    def reserved_notional(self, symbol: str, side: OrderSide) -> Decimal:
        """O(1) sum of quantity*reference_price for orders resting on
        this side of this symbol - see OrderBook.reserved_notional()."""
        return self._order_book.reserved_notional(symbol, side)

    def pending_signed_qty(self, symbol: str) -> Decimal:
        """O(1) net signed pending quantity for this symbol, both sides
        combined - see OrderBook.pending_signed_qty()."""
        return self._order_book.pending_signed_qty(symbol)

    def pending_qty(self, symbol: str, side: OrderSide) -> Decimal:
        """O(1) unsigned pending quantity resting on this side of this
        symbol - see OrderBook.pending_qty()."""
        return self._order_book.pending_qty(symbol, side)

    def submit_order(self, order: Order, current_time: Optional[datetime] = None) -> OrderEvent:
        """
        Submit an order to the broker.
        
        Args:
            order: Order to submit
            current_time: Timestamp (defaults to order created_at)
        
        Returns:
            OrderEvent confirming submission
        """
        # Validate order
        try:
            self._validate_order(order)
        except ValueError as e:
            order.reject(str(e), timestamp=current_time)
            return self._create_order_event(order, "rejected", str(e))
        
        # Stamp created_at with the simulated submission time rather than
        # leaving whatever wall-clock time was set when the Order object
        # was constructed (often well before/after the simulated "now").
        # This matters for DAY orders: their expiration is based on
        # comparing the candle date against created_at's date.
        if current_time is not None:
            order.created_at = current_time
        
        # Add to order book
        self._order_book.add_order(order)
        
        # Create event
        event = self._create_order_event(order, "submitted")
        logger.info(f"Order submitted: {order}")
        
        return event
    
    def cancel_order(self, order_id: str, timestamp: Optional[datetime] = None) -> Optional[Order]:
        """
        Cancel a pending order.
        
        Args:
            order_id: Order to cancel
            timestamp: Simulated time of the cancellation
        
        Returns:
            Cancelled order or None if not found
        """
        order = self._order_book.remove_order(order_id)
        
        if order:
            order.cancel(timestamp=timestamp)
            self._create_order_event(order, "cancelled")
            logger.info(f"Order cancelled: {order_id}")
        
        return order
    
    def cancel_orders_for_symbol(self, symbol: str, timestamp: Optional[datetime] = None) -> List[Order]:
        """Cancel all orders for a symbol"""
        orders = self._order_book.remove_orders_for_symbol(symbol)
        
        for order in orders:
            order.cancel(timestamp=timestamp)
            self._create_order_event(order, "cancelled")
        
        logger.info(f"Cancelled {len(orders)} orders for {symbol}")
        return orders
    
    def process_market_event(
        self,
        event: MarketEvent,
        skip_market_orders: bool = False,
    ) -> List[Fill]:
        """
        Process a market event (candle) and fill eligible orders.
        
        This is called candle-by-candle to process orders.

        Also enforces TimeInForce:
        - DAY orders that survive into a new simulated day (candle date >
          the order's created_at date) are expired before being checked
          for a fill, mirroring how a real broker cancels unfilled DAY
          orders at end of session rather than carrying them forward.
        - IOC/FOK orders get exactly one chance to fill (the candle in
          which they are checked); whatever remains unfilled afterwards is
          cancelled instead of resting in the book for a future candle.
          NOTE: since this engine doesn't yet support partial fills, IOC
          and FOK currently behave identically (all-or-nothing, this bar
          only). They will diverge once partial fills are implemented
          (FOK requires the *entire* quantity to fill immediately or be
          cancelled; IOC allows any quantity that can fill immediately to
          fill, cancelling only the remainder).
        - GTC orders are unaffected (never expire here).
        - GTX (post-only) is validated at submission time in
          ``_validate_order`` rather than here.
        - At most one LIMIT/STOP/STOP_LIMIT order fills per symbol per
          candle (Rodada 29): a single OHLC candle can't tell us the
          true order in which the market touched two different resting
          orders' levels, and this broker tracks a single net position
          per symbol, so a second conditional fill in the same candle
          would act on a position that may have just changed underneath
          it (e.g. a stop-loss + take-profit bracket both touched in
          one candle would otherwise fill BOTH, closing the position
          and then immediately opening a phantom one in the other
          direction). The remaining conditional order(s) are simply
          left resting and re-checked on the next candle. MARKET orders
          are exempt - they fill unconditionally and never trigger or
          are blocked by this guard.

        Args:
            event: MarketEvent with OHLCV data
            skip_market_orders: leave MARKET orders resting instead of
                filling them on this pass. Set only by
                ExecutionEngine.recheck_same_bar_fills(), which
                re-processes a candle that has ALREADY been processed
                once, to catch conditional cover orders the strategy
                placed mid-bar (see that method). A conditional order
                can legitimately trigger intrabar; a MARKET order
                cannot be filled here, because _process_market_order
                prices market fills at ``event.open`` - a price that is
                already in the past by the time the script body runs.
                Filling it on this second pass hands the order the
                bar's OPEN, so an entry and a mid-bar market exit both
                execute at the same open price and net exactly zero -
                a spurious "Operacao Zerada" that a real Profit Pro
                replay does not produce (confirmed against a real
                63-trade WINV26 15min export: 7 such same-bar zero
                trades in South Krenak vs 0 in the real report, and the real
                report's own exits filled at the NEXT bar's open).
                Leaving it resting makes it fill at the next candle's
                open, which is the documented NTSL contract ("so
                sabemos que um candle foi finalizado quando o proximo
                iniciar").

        Returns:
            List of fills generated
        """
        fills = []

        # Renko (engine/renko/construtor.py): o box tem um CAMINHO conhecido -
        # sai do fechamento do box anterior, vai a sombra e termina no
        # fechamento (alta: minima antes da maxima; baixa: o espelho). A
        # abertura do box NAO e o preco do momento (num box de reversao ela
        # fica um box inteiro longe). Toda ordem e avaliada nesse caminho:
        # mercado no ponto de partida, limite/stop no ponto em que o
        # caminho toca o preco, e a que e tocada PRIMEIRO enche primeiro.
        caminho_renko = None
        t_min = 0.0
        if _e_renko(event):
            caminho_renko, t_min = self._caminho_renko(event, skip_market_orders)

        # Track last known price for this symbol (used to validate GTX
        # orders at submission time).
        self._last_price[event.symbol] = event.close

        # Get relevant orders for this symbol
        orders = self._order_book.get_orders_for_symbol(event.symbol)

        if not orders:
            return fills

        toques: Dict[str, Optional[Tuple[float, Decimal]]] = {}
        if caminho_renko is not None:
            for order in orders:
                if order.order_type == OrderType.MARKET:
                    toques[order.id] = (t_min, _preco_no_caminho(caminho_renko, t_min))
                else:
                    toques[order.id] = _tempo_de_toque(caminho_renko, t_min, order)
            # estavel: empate mantem a ordem do livro (Rodada 58)
            orders = sorted(orders, key=lambda o: toques[o.id][0] if toques[o.id] else float("inf"))

        logger.debug(
            f"Processing {len(orders)} orders for {event.symbol} "
            f"(O: {event.open}, H: {event.high}, L: {event.low}, C: {event.close})"
        )

        conditional_filled_this_candle = False

        # Process each order
        for order in orders:
            if not order.is_active:
                continue

            # DAY orders don't carry over into a new simulated trading day
            # - but only once they've already had a genuine chance to
            # fill (evaluated_once). Comparing calendar dates conflates
            # "the next candle" with "a new trading session": for
            # D1/W1/MN bars every subsequent candle IS a new calendar
            # date by construction (one bar = one session), so without
            # the evaluated_once guard every DAY order - including a
            # plain market order, since DAY is time_in_force's default -
            # would expire here before ever reaching _check_order_fill,
            # producing zero trades on any daily-or-coarser backtest
            # regardless of what the strategy actually does.
            if (
                order.time_in_force == TimeInForce.DAY
                and order.evaluated_once
                and event.timestamp.date() > order.created_at.date()
            ):
                order.expire(timestamp=event.timestamp)
                self._order_book.remove_order(order.id)
                self._create_order_event(order, "expired", "DAY order expired at end of session")
                logger.info(f"Order expired (DAY, new session): {order.id}")
                continue

            is_conditional = order.order_type != OrderType.MARKET
            if is_conditional and conditional_filled_this_candle:
                continue
            if skip_market_orders and not is_conditional:
                continue

            # Check if order should be filled
            if caminho_renko is None:
                fill_results = self._check_order_fill(order, event)
            else:
                toque = toques.get(order.id)
                # o ponto do toque faz o papel da "abertura": a ordem que ja
                # estava alem do preco enche nele; a tocada no meio, no preco dela
                fill_results = (self._check_order_fill(order, replace(event, open=toque[1]))
                                if toque is not None else [])
                if fill_results:
                    self._renko_box["t"] = max(self._renko_box["t"], toque[0])
            order.evaluated_once = True

            if fill_results:
                fills.extend(fill_results)
                if is_conditional:
                    conditional_filled_this_candle = True

            # IOC/FOK only get this one candle to fill; cancel the rest.
            if order.is_active and order.time_in_force in (TimeInForce.IOC, TimeInForce.FOK):
                self._order_book.remove_order(order.id)
                order.cancel(timestamp=event.timestamp)
                reason = f"{order.time_in_force.value.upper()}: not immediately filled"
                self._create_order_event(order, "cancelled", reason)
                logger.info(f"Order cancelled ({order.time_in_force.value.upper()}, unfilled): {order.id}")

        return fills
    
    def _caminho_renko(self, event: MarketEvent,
                       segunda_passada: bool) -> Tuple[List[Decimal], float]:
        """(caminho do box, instante a partir do qual vale olhar).

        Caminho: [partida, sombra, fechamento] - alta: [partida, minima,
        maxima]; baixa: [partida, maxima, minima]; doji: [partida,
        fechamento]. Partida = fechamento do box anterior no MESMO pregao;
        na virada do dia (gap real) e a abertura do box.

        A segunda passada do mesmo box (ExecutionEngine.
        recheck_same_bar_fills, para a ordem de saida que a estrategia
        acabou de mandar) so olha o caminho a partir do ultimo fill: um
        alvo tocado ANTES da entrada nao pode sair no mesmo box."""
        chave = (event.symbol, event.timestamp)
        if segunda_passada and self._renko_box["chave"] == chave:
            return self._renko_box["caminho"], self._renko_box["t"]
        ultimo = self._ultimo_box.get(event.symbol)
        partida = ultimo[1] if (ultimo is not None and ultimo[0] == event.timestamp.date()) else event.open
        if event.close > event.open:
            caminho = [partida, event.low, event.high]
        elif event.close < event.open:
            caminho = [partida, event.high, event.low]
        else:
            caminho = [partida, event.close]
        if not segunda_passada:
            self._ultimo_box[event.symbol] = (event.timestamp.date(), event.close)
        self._renko_box = {"chave": chave, "caminho": caminho, "t": 0.0}
        return caminho, 0.0

    def _check_order_fill(
        self,
        order: Order,
        event: MarketEvent
    ) -> List[Fill]:
        """
        Check if an order should be filled given candle data.
        
        Returns list of fills (may be multiple for partial fills).
        """
        fills = []
        
        if order.order_type == OrderType.MARKET:
            fills = self._process_market_order(order, event)
        
        elif order.order_type == OrderType.LIMIT:
            fills = self._process_limit_order(order, event)
        
        elif order.order_type == OrderType.STOP:
            fills = self._process_stop_order(order, event)
        
        elif order.order_type == OrderType.STOP_LIMIT:
            fills = self._process_stop_limit_order(order, event)
        
        return fills
    
    def _process_market_order(
        self,
        order: Order,
        event: MarketEvent,
        base_price: Optional[Decimal] = None,
    ) -> List[Fill]:
        """
        Process market order.

        Market orders fill immediately at current price.
        For backtesting, we use candle OPEN as fill price by default
        (next-bar open fill for orders placed on previous bar).
        A caller (e.g. a triggered stop order) may supply ``base_price``
        to fill at a more realistic reference price instead of the open.
        Applies slippage.
        """
        # Market orders fill at open by default (next-bar open fill). No
        # Renko o process_market_event passa um evento cuja "abertura" e o
        # ponto de partida do caminho do box (o fechamento do anterior).
        if base_price is None:
            base_price = event.open
        
        # Apply slippage
        slippage_result = self._slippage_model.calculate_slippage(
            price=base_price,
            quantity=order.remaining_quantity,
            side=order.side.value,
            candle_high=event.high,
            candle_low=event.low,
            candle_volume=event.volume,
            **self._slippage_tick_kwarg(),
        )
        
        fill_price = slippage_result.slipped_price
        
        # Calculate commission
        commission_result = self._commission_model.calculate_commission(
            quantity=order.remaining_quantity,
            price=fill_price,
            side=order.side.value,
            is_maker=False,  # Market orders are takers
        )
        
        # Create fill
        fill = self._create_fill(
            order=order,
            quantity=order.remaining_quantity,
            price=fill_price,
            commission=commission_result.commission,
            slippage=slippage_result.slippage_amount,
            timestamp=event.timestamp,
        )
        
        # Update order
        order.add_fill(
            fill_quantity=fill.quantity,
            fill_price=fill.price,
            commission=fill.commission,
            slippage=fill.slippage,
            timestamp=event.timestamp,
        )
        
        # Remove from order book (filled)
        self._order_book.remove_order(order.id)
        
        logger.info(f"Market order filled: {fill}")
        
        return [fill]
    
    def _process_limit_order(
        self,
        order: Order,
        event: MarketEvent,
        use_open_reference: bool = True,
    ) -> List[Fill]:
        # use_open_reference: whether a favorable gap may improve the
        # fill using this bar's OPEN. True for an order that was
        # genuinely resting since before this bar started - the
        # ordinary case. False for a stop-limit's converted leg on the
        # very bar it just triggered (see _process_stop_limit_order):
        # that order was not alive as a limit order at this bar's open -
        # it was only "born" mid-bar, when price crossed the stop - so
        # the open carries no meaning for it and must not be used.
        """
        Process limit order.
        
        Limit orders fill only if market trades at or through limit price.
        - Buy limit: fills if low <= limit_price
        - Sell limit: fills if high >= limit_price
        """
        fills = []

        # Fill relative to the limit price (or the open, if the candle
        # gapped through it), NOT the candle close - filling at close
        # lets the fill "see" the rest of the candle after the touch,
        # which can hand out an arbitrary price unrelated to the gap
        # (mirrors _process_stop_order's identical, already-correct
        # gap handling immediately below).
        if order.side == OrderSide.BUY:
            # Buy limit fills if candle low <= limit price
            if event.low > order.limit_price:
                return []  # Price never reached limit
            # Gapped down through the limit -> fill at the open (better,
            # i.e. lower, than the limit price). Otherwise fill at the
            # limit price itself.
            fill_price = min(order.limit_price, event.open) if use_open_reference else order.limit_price
        else:
            # Sell limit fills if candle high >= limit price
            if event.high < order.limit_price:
                return []  # Price never reached limit
            # Gapped up through the limit -> fill at the open (better,
            # i.e. higher, than the limit price). Otherwise fill at the
            # limit price itself.
            fill_price = max(order.limit_price, event.open) if use_open_reference else order.limit_price
        
        # Apply slippage (usually minimal for limit orders)
        slippage_result = self._slippage_model.calculate_slippage(
            price=fill_price,
            quantity=order.remaining_quantity,
            side=order.side.value,
            candle_high=event.high,
            candle_low=event.low,
            candle_volume=event.volume,
            **self._slippage_tick_kwarg(),
        )
        
        final_price = slippage_result.slipped_price
        
        # Calculate commission (may be maker rate)
        commission_result = self._commission_model.calculate_commission(
            quantity=order.remaining_quantity,
            price=final_price,
            side=order.side.value,
            is_maker=True,  # Limit orders can be makers
        )
        
        # Create fill
        fill = self._create_fill(
            order=order,
            quantity=order.remaining_quantity,
            price=final_price,
            commission=commission_result.commission,
            slippage=slippage_result.slippage_amount,
            timestamp=event.timestamp,
        )
        
        # Update order
        order.add_fill(
            fill_quantity=fill.quantity,
            fill_price=fill.price,
            commission=fill.commission,
            slippage=fill.slippage,
            timestamp=event.timestamp,
        )
        
        # Remove from order book
        self._order_book.remove_order(order.id)
        
        logger.info(f"Limit order filled: {fill}")
        
        return [fill]
    
    def _process_stop_order(
        self,
        order: Order,
        event: MarketEvent
    ) -> List[Fill]:
        """
        Process stop order.
        
        Stop orders trigger when market trades at or through stop price.
        Then execute as market order.
        - Buy stop: triggers if high >= stop_price
        - Sell stop: triggers if low <= stop_price
        """
        triggered = False
        
        if order.side == OrderSide.BUY:
            # Buy stop triggers if candle high >= stop price
            triggered = event.high >= order.stop_price
        else:
            # Sell stop triggers if candle low <= stop price
            triggered = event.low <= order.stop_price
        
        if not triggered:
            return []
        
        logger.debug(f"Stop order triggered: {order.id}")
        
        # After trigger, execute as market order — but fill relative to the
        # stop price (or the open, if the candle gapped through the stop),
        # NOT the candle close. Filling at close lets the fill "see" the
        # rest of the candle after the trigger, which can hand out
        # unrealistically favorable prices (e.g. a sell-stop triggered by
        # the low, filled at a much higher close).
        if order.side == OrderSide.BUY:
            # Gapped up through the stop -> fill near the open (worse, i.e.
            # higher, than the stop price). Otherwise fill at the stop price.
            reference_price = max(order.stop_price, event.open)
        else:
            # Gapped down through the stop -> fill near the open (worse,
            # i.e. lower, than the stop price). Otherwise fill at the stop price.
            reference_price = min(order.stop_price, event.open)

        return self._process_market_order(order, event, base_price=reference_price)
    
    def _process_stop_limit_order(
        self,
        order: Order,
        event: MarketEvent
    ) -> List[Fill]:
        """
        Process stop-limit order.
        
        Stop-limit triggers like stop, then becomes limit order.
        - Buy stop-limit: triggers if high >= stop, then limit at limit_price
        - Sell stop-limit: triggers if low <= stop, then limit at limit_price
        """
        triggered = False
        
        if order.side == OrderSide.BUY:
            triggered = event.high >= order.stop_price
        else:
            triggered = event.low <= order.stop_price
        
        if not triggered:
            return []
        
        logger.debug(f"Stop-limit order triggered: {order.id}")

        if order.stop_price == order.limit_price and "cover" in order.tags:
            # The universal NTSL protective-stop idiom: the ToCover
            # functions require a Limit argument, so SellToCoverStop(x, x)
            # (stop==limit) is what every script that just wants a plain
            # stop produces. Rodada 48/50/60 converted this to a genuine
            # LIMIT order below, which fills correctly on the SAME bar it
            # triggers but can never fill on a LATER bar if that bar (or
            # any bar since) gapped straight through and kept moving away -
            # the limit condition (price trading back UP to it) then can
            # never be satisfied again, and Rodada 60 accepted that as
            # correct stop-LIMIT behavior with its own regression test.
            #
            # Rodada 63: a real 543-trade Profit Pro export of
            # estrategia_A.ntsl - which gaps through its
            # own -400pt EXIT stop routinely on a trending day - disproves
            # that acceptance for COVER orders specifically. Every real
            # trade in it stops out near the configured distance; none
            # rides the trend the way South Krenak's stranded LIMIT reading did.
            # Real Profit evidently treats a cover's stop==limit as a
            # stop-MARKET once triggered, not a true limit - filled here
            # exactly like _process_stop_order (worse of the stop price or
            # the bar's open, so a genuine gap still costs realistically
            # more than the configured stop), on WHICHEVER bar first
            # satisfies the trigger, regardless of how far price has
            # already moved by then.
            #
            # Gated on "cover" in order.tags: an ENTRY order (BuyStop/
            # SellShortStop/*Limit) is a different real-world decision -
            # a trader placing a breakout entry wants it skipped, not
            # chased, if price gaps straight through the cap
            # (TestStopOrderLimitCap, Rodada 44 - already confirmed
            # against real Profit behavior the other way). Only a cover
            # order's job is "get out no matter what."
            if order.side == OrderSide.BUY:
                reference_price = max(order.stop_price, event.open)
            else:
                reference_price = min(order.stop_price, event.open)
            return self._process_market_order(order, event, base_price=reference_price)

        # This is the order's OWN triggering bar: it was dormant (just a
        # stop) at this bar's open and only became a live limit order
        # mid-bar, the moment price crossed the stop. Reusing the
        # ordinary "gapped through the limit, fill at the (better) open"
        # rule here treated that open as if the order had been resting
        # since before the bar - so a long's protective sell-stop filled
        # at whatever the bar's open happened to be, arbitrarily far on
        # the FAVORABLE side of the limit (a bar opening far above the
        # limit - the ordinary shape of a single-bar dip-and-recover -
        # could hand out a net PROFIT where a loss was configured; see
        # "Rodada 50" in the development history).
        # use_open_reference=False fills at the limit price itself on
        # the SAME bar instead, which is what NTSL's stop=limit
        # protective-stop idiom needs (Rodada 48 fixed the identical
        # shape of bug on the backtesting.py bridge).
        #
        # Converting the order to a plain LIMIT going forward - rather
        # than special-casing every future bar - means it behaves as an
        # ordinary resting limit order (open-reference gap improvement
        # included) from here on, exactly mirroring how this engine's
        # own STOP orders are converted to MARKET on trigger.
        #
        # Rodada 60 (investigated, reverted): a same-direction check
        # (SELL: low <= limit_price) was tried here on the theory that a
        # triggered stop should keep "falling through" to its limit. That
        # is wrong: a SELL LIMIT (which is exactly what this order is,
        # the instant it triggers) only ever fills at its limit price OR
        # BETTER - i.e. AT OR ABOVE the limit, same as any ordinary sell
        # limit, never below. test_the_cap_against_a_gap_still_holds
        # covers exactly this: a bar that gaps straight through both stop
        # and limit and never trades back up into the limit's range must
        # NOT fill - only end-of-data force-closes that position. A real
        # strategy whose cover orders are cancelled and resubmitted every
        # bar (see cancel_cover_orders() / _AVISO_CANCELA_RECOLOCA) can
        # still end up unprotected through a fast gap for real: the
        # order never survives long enough into a later bar to catch a
        # bounce back into its limit's range, because next bar's script
        # cancels and replaces it with a fresh, again-untriggered stop -
        # this matches the real Profit Pro cancel+resubmit fragility
        # Rodada 49 already documented, not a new engine bug.
        order.order_type = OrderType.LIMIT
        return self._process_limit_order(order, event, use_open_reference=False)
    
    def _validate_order(self, order: Order):
        """Validate order parameters"""
        if order.quantity <= 0:
            raise ValueError("Quantity must be positive")
        if order.symbol is None or order.symbol == "":
            raise ValueError("Symbol is required")
        
        # Validate order type requirements
        if order.order_type == OrderType.LIMIT and order.limit_price is None:
            raise ValueError("Limit order requires limit_price")
        if order.order_type == OrderType.STOP and order.stop_price is None:
            raise ValueError("Stop order requires stop_price")
        if order.order_type == OrderType.STOP_LIMIT:
            if order.stop_price is None or order.limit_price is None:
                raise ValueError("Stop-limit requires both stop_price and limit_price")
        
        # GTX (post-only): the order must only ever rest in the book as a
        # maker. If it would already cross the last known market price at
        # submission time, a real post-only order would be rejected by the
        # exchange rather than immediately taking liquidity.
        if order.time_in_force == TimeInForce.GTX:
            if order.order_type != OrderType.LIMIT:
                raise ValueError("GTX (post-only) is only supported for limit orders")
            
            last_price = self._last_price.get(order.symbol)
            if last_price is not None:
                if order.side == OrderSide.BUY and order.limit_price >= last_price:
                    raise ValueError(
                        f"GTX buy limit {order.limit_price} would cross the market "
                        f"(last price {last_price})"
                    )
                if order.side == OrderSide.SELL and order.limit_price <= last_price:
                    raise ValueError(
                        f"GTX sell limit {order.limit_price} would cross the market "
                        f"(last price {last_price})"
                    )
    
    def _create_fill(
        self,
        order: Order,
        quantity: Decimal,
        price: Decimal,
        commission: Decimal,
        slippage: Decimal,
        timestamp: datetime,
        is_maker: bool = False,
    ) -> Fill:
        """Create a fill record"""
        fill = Fill(
            order_id=order.id,
            symbol=order.symbol,
            side=order.side.value,
            quantity=quantity,
            price=price,
            timestamp=timestamp,
            commission=commission,
            slippage=slippage,
            liquidity="maker" if is_maker else "taker",
        )
        
        # Add to fill history
        self._fills.append(fill)
        
        # Create fill event
        self._create_fill_event(fill)
        
        return fill
    
    def _create_order_event(
        self,
        order: Order,
        action: str,
        reason: str = ""
    ) -> OrderEvent:
        """Create order lifecycle event"""
        event = OrderEvent(
            order_id=order.id,
            symbol=order.symbol,
            action=action,
            reason=reason,
            order_data=order.to_dict(),
        )
        
        self._order_events.append(event)
        return event
    
    def _create_fill_event(self, fill: Fill) -> FillEvent:
        """Create fill event"""
        event = FillEvent(
            fill_id=fill.id,
            order_id=fill.order_id,
            symbol=fill.symbol,
            side=fill.side,
            quantity=fill.quantity,
            price=fill.price,
            commission=fill.commission,
            slippage=fill.slippage,
            fill_data=fill.to_dict(),
        )
        
        self._fill_events.append(event)
        return event
    
    def get_order_events(self) -> List[OrderEvent]:
        """Get and clear order events"""
        events = list(self._order_events)
        self._order_events.clear()
        return events
    
    def get_fill_events(self) -> List[FillEvent]:
        """Get and clear fill events"""
        events = list(self._fill_events)
        self._fill_events.clear()
        return events
    
    def get_state(self) -> dict:
        """Get broker state summary"""
        return {
            "pending_orders": self._order_book.order_count,
            "total_fills": len(self._fills),
            "buy_orders": len(self._order_book.buy_orders),
            "sell_orders": len(self._order_book.sell_orders),
        }