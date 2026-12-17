"""
Unit Tests for Execution Engine

Tests for:
- Orders (types, lifecycle, validation)
- Fills (execution records)
- Position (management, P&L)
- Portfolio (tracking, margin)
- Broker (order matching)
- Execution Engine (orchestration)
- Slippage models
- Commission models
"""

import pytest
from decimal import Decimal
from datetime import datetime, timedelta
from unittest.mock import Mock

# Import execution engine components
from engine.execution.orders import (
    Order, OrderType, OrderSide, OrderStatus, TimeInForce,
    market_buy, limit_sell, stop_buy, stop_sell, stop_limit_sell
)
from engine.execution.fills import Fill
from engine.execution.position import Position, PositionSide, PositionManager
from engine.execution.portfolio import Portfolio, PortfolioState
from engine.execution.broker import Broker, OrderBook
from engine.execution.execution_engine import ExecutionEngine, ExecutionConfig
from engine.execution.models import Candle, CandleTimeframe
from engine.execution.slippage import (
    NoSlippage, FixedSlippage, PercentageSlippage, create_slippage_model,
    SlippageModelType
)
from engine.execution.commission import (
    NoCommission, FixedCommission, PercentageCommission, create_commission_model,
    CommissionModelType
)
from engine.instruments import AssetType, InstrumentSpec


# =============================================================================
# ORDER TESTS
# =============================================================================

class TestOrderCreation:
    """Test order creation and validation"""
    
    def test_market_buy_order(self):
        """Create simple market buy order"""
        order = market_buy("WDO", 10)
        
        assert order.symbol == "WDO"
        assert order.side == OrderSide.BUY
        assert order.order_type == OrderType.MARKET
        assert order.quantity == Decimal("10")
        assert order.status == OrderStatus.PENDING
        assert order.is_active
    
    def test_limit_sell_order(self):
        """Create limit sell order"""
        order = limit_sell("WIN", 5, Decimal("118500"))
        
        assert order.side == OrderSide.SELL
        assert order.order_type == OrderType.LIMIT
        assert order.limit_price == Decimal("118500")
        assert order.remaining_quantity == Decimal("5")
    
    def test_stop_order(self):
        """Create stop order"""
        order = stop_buy("WDO", 10, Decimal("118600"))
        
        assert order.order_type == OrderType.STOP
        assert order.stop_price == Decimal("118600")
    
    def test_stop_limit_order(self):
        """Create stop-limit order"""
        order = stop_limit_sell("WIN", 5, Decimal("118400"), Decimal("118350"))
        
        assert order.order_type == OrderType.STOP_LIMIT
        assert order.stop_price == Decimal("118400")
        assert order.limit_price == Decimal("118350")
    
    def test_invalid_quantity(self):
        """Reject orders with invalid quantity"""
        with pytest.raises(ValueError):
            market_buy("WDO", 0)
        
        with pytest.raises(ValueError):
            market_buy("WDO", -5)
    
    def test_limit_order_requires_price(self):
        """Limit orders must have limit_price"""
        with pytest.raises(ValueError):
            Order(
                symbol="WDO",
                side=OrderSide.BUY,
                order_type=OrderType.LIMIT,
                quantity=Decimal("10")
                # Missing limit_price
            )


class TestOrderLifecycle:
    """Test order status changes"""
    
    def test_partial_fill(self):
        """Order partially filled"""
        order = market_buy("WDO", 10)
        
        order.add_fill(
            fill_quantity=Decimal("6"),
            fill_price=Decimal("118500")
        )
        
        assert order.status == OrderStatus.PARTIALLY_FILLED
        assert order.filled_quantity == Decimal("6")
        assert order.remaining_quantity == Decimal("4")
        assert order.fill_ratio == Decimal("0.6")
    
    def test_complete_fill(self):
        """Order fully filled"""
        order = market_buy("WDO", 10)
        
        order.add_fill(
            fill_quantity=Decimal("10"),
            fill_price=Decimal("118500")
        )
        
        assert order.status == OrderStatus.FILLED
        assert order.is_complete
        assert not order.is_active
    
    def test_multiple_partial_fills(self):
        """Multiple partial fills"""
        order = market_buy("WDO", 10)
        
        order.add_fill(Decimal("3"), Decimal("118500"))  # 3 filled
        order.add_fill(Decimal("5"), Decimal("118520"))  # 8 total filled
        order.add_fill(Decimal("2"), Decimal("118510"))  # 10 total (complete)
        
        assert order.status == OrderStatus.FILLED
        assert order.filled_quantity == Decimal("10")
        assert order.avg_fill_price == Decimal("118512")  # Weighted avg: (3*118500 + 5*118520 + 2*118510) / 10 = 1185120/10 = 118512
    
    def test_cancel_order(self):
        """Cancel pending order"""
        order = market_buy("WDO", 10)
        
        order.cancel()
        
        assert order.status == OrderStatus.CANCELLED
        assert order.is_complete
    
    def test_cannot_cancel_filled_order(self):
        """Cannot cancel already filled order"""
        order = market_buy("WDO", 10)
        order.add_fill(Decimal("10"), Decimal("118500"))
        
        with pytest.raises(ValueError):
            order.cancel()


# =============================================================================
# POSITION TESTS
# =============================================================================

class TestPositionManagement:
    """Test position tracking and P&L"""
    
    def test_open_long_position(self):
        """Open long position"""
        pos = Position(symbol="WDO")
        pos.apply_fill(
            quantity=Decimal("10"),
            price=Decimal("118500"),
            side="buy"
        )
        
        assert pos.is_long
        assert pos.quantity == Decimal("10")
        assert pos.avg_entry_price == Decimal("118500")
    
    def test_open_short_position(self):
        """Open short position"""
        pos = Position(symbol="WIN")
        pos.apply_fill(
            quantity=Decimal("5"),
            price=Decimal("118600"),
            side="sell"
        )
        
        assert pos.is_short
        assert pos.quantity == Decimal("5")
    
    def test_increase_position(self):
        """Increase existing position"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        pos.apply_fill(Decimal("5"), Decimal("118550"), "buy")
        
        assert pos.quantity == Decimal("15")
        # Weighted avg: (10*118500 + 5*118550) / 15 = 1777750 / 15 = 118516.666...
        assert pos.avg_entry_price.quantize(Decimal("0.0001")) == Decimal("118516.6667")
    
    def test_partial_close(self):
        """Partially close position"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        pos.apply_fill(
            Decimal("4"), Decimal("118600"), "sell",
            realized_pnl=Decimal("400")  # (118600-118500)*4
        )
        
        assert pos.quantity == Decimal("6")
        assert pos.realized_pnl == Decimal("400")
    
    def test_close_position(self):
        """Close position completely"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        pos.apply_fill(
            Decimal("10"), Decimal("118600"), "sell",
            realized_pnl=Decimal("1000")
        )
        
        assert pos.is_flat
        assert pos.realized_pnl == Decimal("1000")
    
    def test_flip_position(self):
        """Flip from long to short"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        pos.apply_fill(
            Decimal("15"), Decimal("118600"), "sell",
            realized_pnl=Decimal("1000")
        )
        
        assert pos.is_short
        assert pos.quantity == Decimal("5")
        assert pos.avg_entry_price == Decimal("118600")
    
    def test_unrealized_pnl_long(self):
        """Calculate unrealized P&L for long"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        pos.update_price(Decimal("118600"))
        
        # Profit: (118600 - 118500) * 10 = 1000
        assert pos.unrealized_pnl == Decimal("1000")
    
    def test_unrealized_pnl_short(self):
        """Calculate unrealized P&L for short"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "sell")
        pos.update_price(Decimal("118400"))
        
        # Profit: (118500 - 118400) * 10 = 1000
        assert pos.unrealized_pnl == Decimal("1000")


# =============================================================================
# PORTFOLIO TESTS
# =============================================================================

class TestPortfolio:
    """Test portfolio management"""
    
    def test_initial_portfolio(self):
        """Portfolio starts with initial cash"""
        portfolio = Portfolio(initial_cash=Decimal("100000"))
        
        assert portfolio.cash == Decimal("100000")
        assert portfolio.equity == Decimal("100000")
        assert len(portfolio.position_manager.get_open_positions()) == 0
    
    def test_apply_fill_buy(self):
        """Buy reduces cash"""
        portfolio = Portfolio(initial_cash=Decimal("100000"))
        portfolio.apply_fill(
            symbol="WDO",
            quantity=Decimal("10"),
            price=Decimal("118500"),
            side="buy"
        )
        
        # Cash reduced by 10 * 118500 = 1,185,000
        assert portfolio.cash == Decimal("100000") - Decimal("1185000")
    
    def test_apply_fill_sell(self):
        """Sell increases cash"""
        portfolio = Portfolio(initial_cash=Decimal("2000000"))
        
        # First buy
        portfolio.apply_fill("WDO", Decimal("10"), Decimal("118500"), "buy")
        
        # Then sell at profit
        portfolio.apply_fill(
            "WDO", Decimal("10"), Decimal("118600"), "sell",
            realized_pnl=Decimal("1000")
        )
        
        assert portfolio.realized_pnl == Decimal("1000")
    
    def test_portfolio_equity(self):
        """Equity = Cash + Positions"""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        
        # Buy position
        portfolio.apply_fill("WDO", Decimal("10"), Decimal("118500"), "buy")
        
        # Update price
        portfolio.update_price("WDO", Decimal("118600"))
        
        # Position value: 10 * 118600 = 1,186,000
        # Cash: 1,000,000 - 1,185,000 = -185,000
        # Equity: -185,000 + 1,186,000 = 1,001,000
        assert portfolio.equity == Decimal("1001000")
    
    def test_leverage(self):
        """Calculate leverage"""
        portfolio = Portfolio(initial_cash=Decimal("1000000"))
        
        # Buy position worth 1,185,000
        portfolio.apply_fill("WDO", Decimal("10"), Decimal("118500"), "buy")
        
        state = portfolio.get_state()
        
        # Gross exposure: 1,185,000
        # Equity: ~1,000,000 (minus small cash change)
        # Leverage should be > 1
        assert state.leverage > Decimal("1")


# =============================================================================
# BROKER TESTS
# =============================================================================

class TestBroker:
    """Test order matching engine"""
    
    def test_market_order_fill(self):
        """Market order fills immediately"""
        broker = Broker()
        
        order = market_buy("WDO", 10)
        broker.submit_order(order)
        
        # Create candle
        candle = Candle(
            symbol="WDO",
            timeframe=CandleTimeframe.M5,
            timestamp=datetime.now(),
            open=Decimal("118500"),
            high=Decimal("118550"),
            low=Decimal("118450"),
            close=Decimal("118520"),
            volume=Decimal("1000"),
        )
        
        from engine.execution.events import MarketEvent
        event = MarketEvent(
            timestamp=candle.timestamp,
            symbol=candle.symbol,
            open=candle.open,
            high=candle.high,
            low=candle.low,
            close=candle.close,
            volume=candle.volume,
        )
        
        fills = broker.process_market_event(event)
        
        assert len(fills) == 1
        assert fills[0].quantity == Decimal("10")
        assert order.status == OrderStatus.FILLED
    
    def test_limit_order_fill(self):
        """Limit order fills when price reached"""
        broker = Broker()
        
        # Buy limit at 118400
        order = limit_buy("WDO", 10, Decimal("118400"))
        broker.submit_order(order)
        
        # Candle trades at 118350 (below limit)
        candle_low = Candle(
            symbol="WDO",
            timeframe=CandleTimeframe.M5,
            timestamp=datetime.now(),
            open=Decimal("118500"),
            high=Decimal("118550"),
            low=Decimal("118350"),  # Below limit
            close=Decimal("118450"),
            volume=Decimal("1000"),
        )
        
        from engine.execution.events import MarketEvent
        event = MarketEvent(
            timestamp=candle_low.timestamp,
            symbol=candle_low.symbol,
            open=candle_low.open,
            high=candle_low.high,
            low=candle_low.low,
            close=candle_low.close,
            volume=candle_low.volume,
        )
        
        fills = broker.process_market_event(event)
        
        assert len(fills) == 1
        assert order.status == OrderStatus.FILLED
    
    def test_limit_order_no_fill(self):
        """Limit order doesn't fill if price not reached"""
        broker = Broker()
        
        # Buy limit at 118400
        order = limit_buy("WDO", 10, Decimal("118400"))
        broker.submit_order(order)
        
        # Candle low is 118450 (above limit)
        candle = Candle(
            symbol="WDO",
            timeframe=CandleTimeframe.M5,
            timestamp=datetime.now(),
            open=Decimal("118500"),
            high=Decimal("118550"),
            low=Decimal("118450"),  # Above limit
            close=Decimal("118520"),
            volume=Decimal("1000"),
        )
        
        from engine.execution.events import MarketEvent
        event = MarketEvent(
            timestamp=candle.timestamp,
            symbol=candle.symbol,
            open=candle.open,
            high=candle.high,
            low=candle.low,
            close=candle.close,
            volume=candle.volume,
        )
        
        fills = broker.process_market_event(event)

        assert len(fills) == 0
        assert order.is_active  # Still pending


class TestDayOrderSurvivesToItsFirstEvaluation:
    """A DAY order (time_in_force's default, so this includes plain
    market orders) must get exactly one guaranteed fill attempt on the
    candle immediately after its own creation, even if that candle
    falls on a different calendar date than order.created_at.

    Without this, every order created from a daily-or-coarser candle
    (D1/W1/MN - one bar IS one session) expired here before ever
    reaching _check_order_fill, since the very next candle is BY
    DEFINITION a new calendar date for those timeframes. That produced
    zero trades on ANY daily-timeframe backtest regardless of what the
    strategy actually did - reproduced for real via
    BacktestEngine.run() on D1 candles (see
    tests/test_backtest.py::TestDailyTimeframeProducesTrades).
    """

    def _event(self, day_offset: int, price: Decimal = Decimal("118500")):
        from engine.execution.events import MarketEvent
        return MarketEvent(
            timestamp=datetime(2026, 1, 1) + timedelta(days=day_offset),
            symbol="WIN", open=price, high=price + 50, low=price - 50, close=price,
            volume=Decimal("1000"),
        )

    def test_market_order_fills_on_the_next_candle_even_across_a_day_boundary(self) -> None:
        """The exact shape of a D1 backtest: order created while
        processing day D's candle, first (and only) evaluation
        opportunity is day D+1's candle."""
        broker = Broker()
        order = market_buy("WIN", 1)
        order.created_at = datetime(2026, 1, 1)
        broker.submit_order(order)

        fills = broker.process_market_event(self._event(day_offset=1))

        assert len(fills) == 1
        assert order.status == OrderStatus.FILLED

    def test_day_limit_order_that_misses_its_first_evaluation_still_expires_on_the_next_one(self) -> None:
        """The safety net this whole rule exists for must still work:
        an order that had its one guaranteed shot and didn't fill is
        correctly expired once a further day passes - the fix only
        delays expiration eligibility by exactly one evaluation, it
        doesn't disable the rule."""
        broker = Broker()
        order = limit_buy("WIN", 1, Decimal("100"))  # far below any real price - never fills
        order.created_at = datetime(2026, 1, 1)
        broker.submit_order(order)

        # First evaluation (day D+1): doesn't fill, but must NOT expire yet.
        fills_day2 = broker.process_market_event(self._event(day_offset=1))
        assert fills_day2 == []
        assert order.is_active

        # Second evaluation (day D+2): already evaluated once and still
        # a new day relative to creation -> now it must expire.
        fills_day3 = broker.process_market_event(self._event(day_offset=2))
        assert fills_day3 == []
        assert order.status == OrderStatus.EXPIRED

    def test_market_order_created_and_evaluated_same_day_fills_as_before(self) -> None:
        """Sanity check that intraday-style same-day fills (the
        common case this bug never affected) are unchanged."""
        broker = Broker()
        order = market_buy("WIN", 1)
        order.created_at = datetime(2026, 1, 1, 9, 0)
        broker.submit_order(order)

        from engine.execution.events import MarketEvent
        event = MarketEvent(
            timestamp=datetime(2026, 1, 1, 9, 1), symbol="WIN",
            open=Decimal("118500"), high=Decimal("118550"), low=Decimal("118450"),
            close=Decimal("118520"), volume=Decimal("1000"),
        )
        fills = broker.process_market_event(event)

        assert len(fills) == 1
        assert order.status == OrderStatus.FILLED


class TestOneConditionalFillPerCandlePriority:
    """Rodada 58: OrderBook.get_all_orders() used to return every BUY
    order before every SELL order (list(buy_orders.values()) +
    list(sell_orders.values())), regardless of submission order. Since
    process_market_event() only lets ONE conditional (non-market) order
    fill per symbol per candle (Rodada 29 - a deliberate, still-correct
    guard against one OHLC candle resolving two different resting
    orders in an order it can't actually prove), a BUY order eligible
    in the same candle as a SELL order always won that slot, no matter
    which one the strategy actually placed first or which the market
    genuinely touched first.

    This silently starves a protective stop resting alongside a grid's
    same-side entry ladder: on a candle where both the grid's next BUY
    leg and the position's protective SELL stop are eligible, the BUY
    always claimed the slot, the stop got skipped, and it would simply
    lose the same race again next candle - reproduced for real on a
    WIN grid strategy, where the stop sat untouched for months while
    the grid kept adding to the losing side.

    Fixed by sorting get_all_orders() by created_at, restoring
    whichever order the strategy's own script actually submitted first
    that bar as the one with first claim on the slot."""

    def test_sell_stop_submitted_first_wins_over_buy_limit_same_candle(self):
        """The exact shape of the real bug: a resting protective SELL
        stop (submitted first, as estrategia_D.ntsl's own code
        does - SellToCoverStop before the grid's BuyLimit calls) must
        fill instead of a same-candle-eligible BUY limit order that was
        submitted after it, even though BUY orders happen to occupy an
        earlier dict in the order book."""
        from engine.execution.events import MarketEvent
        from engine.execution.orders import stop_sell, limit_buy

        broker = Broker()

        stop_order = stop_sell("WIN", 1, Decimal("99500"), limit_price=Decimal("99400"))
        broker.submit_order(stop_order)

        buy_order = limit_buy("WIN", 1, Decimal("99600"))
        broker.submit_order(buy_order)

        # One candle where BOTH are eligible: low sweeps through the
        # stop's trigger+limit zone AND through the buy limit's level.
        event = MarketEvent(
            timestamp=datetime.now(), symbol="WIN",
            open=Decimal("99700"), high=Decimal("99700"),
            low=Decimal("99300"), close=Decimal("99450"), volume=Decimal("1000"),
        )
        fills = broker.process_market_event(event)

        assert len(fills) == 1, "only one conditional order may fill this candle (Rodada 29 still holds)"
        assert fills[0].order_id == stop_order.id, (
            "the SELL stop was submitted first and must win the slot - "
            "before the fix the BUY limit always won purely because "
            "buy_orders is iterated before sell_orders"
        )
        assert buy_order.is_active, "the losing order stays resting, unfilled, for the next candle"

    def test_buy_limit_submitted_first_wins_over_sell_when_reversed(self):
        """Sanity check the fix isn't just flipping a hardcoded bias the
        other way: when a BUY order is genuinely submitted first, it
        must win instead."""
        from engine.execution.events import MarketEvent
        from engine.execution.orders import stop_sell, limit_buy

        broker = Broker()

        buy_order = limit_buy("WIN", 1, Decimal("99600"))
        broker.submit_order(buy_order)

        stop_order = stop_sell("WIN", 1, Decimal("99500"), limit_price=Decimal("99400"))
        broker.submit_order(stop_order)

        event = MarketEvent(
            timestamp=datetime.now(), symbol="WIN",
            open=Decimal("99700"), high=Decimal("99700"),
            low=Decimal("99300"), close=Decimal("99450"), volume=Decimal("1000"),
        )
        fills = broker.process_market_event(event)

        assert len(fills) == 1
        assert fills[0].order_id == buy_order.id


# =============================================================================
# SLIPPAGE TESTS
# =============================================================================

class TestSlippageModels:
    """Test slippage calculations"""
    
    def test_no_slippage(self):
        """No slippage model"""
        model = NoSlippage()
        result = model.calculate_slippage(
            price=Decimal("118500"),
            quantity=Decimal("10"),
            side="buy"
        )
        
        assert result.slipped_price == Decimal("118500")
        assert result.slippage_amount == Decimal("0")
    
    def test_fixed_slippage(self):
        """Fixed tick slippage"""
        model = FixedSlippage(ticks=Decimal("2"))
        result = model.calculate_slippage(
            price=Decimal("118500"),
            quantity=Decimal("10"),
            side="buy",
            tick_size=Decimal("5")
        )
        
        # 2 ticks * R$5 = R$10 slippage
        assert result.slippage_amount == Decimal("10")
        assert result.slipped_price == Decimal("118510")
    
    def test_percentage_slippage(self):
        """Percentage slippage"""
        model = PercentageSlippage(percentage=Decimal("0.001"))  # 0.1%
        result = model.calculate_slippage(
            price=Decimal("118500"),
            quantity=Decimal("10"),
            side="buy"
        )
        
        # 0.1% of 118500 = 118.5
        assert result.slippage_amount == Decimal("118.5")


# =============================================================================
# COMMISSION TESTS
# =============================================================================

class TestCommissionModels:
    """Test commission calculations"""
    
    def test_no_commission(self):
        """No commission model"""
        model = NoCommission()
        result = model.calculate_commission(
            quantity=Decimal("10"),
            price=Decimal("118500"),
            side="buy"
        )
        
        assert result.commission == Decimal("0")
    
    def test_fixed_commission(self):
        """Fixed commission per trade"""
        model = FixedCommission(per_trade=Decimal("5"))
        result = model.calculate_commission(
            quantity=Decimal("10"),
            price=Decimal("118500"),
            side="buy"
        )
        
        assert result.commission == Decimal("5")
    
    def test_per_share_commission(self):
        """Per-contract commission"""
        model = create_commission_model(
            CommissionModelType.PER_SHARE,
            per_unit=Decimal("0.50")
        )
        result = model.calculate_commission(
            quantity=Decimal("10"),
            price=Decimal("118500"),
            side="buy"
        )
        
        # 10 contracts * R$0.50 = R$5
        assert result.commission == Decimal("5")


# =============================================================================
# EXECUTION ENGINE TESTS
# =============================================================================

class TestExecutionEngine:
    """Test complete execution engine"""
    
    def test_engine_initialization(self):
        """Engine initializes correctly"""
        engine = ExecutionEngine(
            initial_cash=Decimal("100000"),
            slippage_model_type=SlippageModelType.NONE,
            commission_model_type=CommissionModelType.NONE,
        )
        
        assert engine.cash == Decimal("100000")
        assert len(engine.positions) == 0
    
    def test_process_candle(self):
        """Process candle and fill orders"""
        engine = ExecutionEngine(initial_cash=Decimal("1000000"))
        
        # Submit order
        order = market_buy("WDO", 10)
        engine.submit_order(order)
        
        # Process candle
        candle = Candle(
            symbol="WDO",
            timeframe=CandleTimeframe.M5,
            timestamp=datetime.now(),
            open=Decimal("118500"),
            high=Decimal("118550"),
            low=Decimal("118450"),
            close=Decimal("118520"),
            volume=Decimal("1000"),
        )
        
        engine.process_candle(candle)
        
        # Order should be filled
        assert order.status == OrderStatus.FILLED
        assert len(engine.positions) == 1
    
    def test_generate_report(self):
        """Generate execution report"""
        engine = ExecutionEngine(initial_cash=Decimal("100000"))
        
        # Submit and fill order
        order = market_buy("WDO", 10)
        engine.submit_order(order)
        
        candle = Candle(
            symbol="WDO",
            timeframe=CandleTimeframe.M5,
            timestamp=datetime.now(),
            open=Decimal("118500"),
            high=Decimal("118550"),
            low=Decimal("118450"),
            close=Decimal("118520"),
            volume=Decimal("1000"),
        )
        
        engine.process_candle(candle)
        
        # Generate report
        report = engine.generate_report()
        
        assert report.filled_orders == 1
        assert report.total_fills >= 1


class TestCancelCoverOrders:
    """Rodada 58: the NTSL runtime's _cover_position() (SellToCoverStop /
    SellToCoverLimit / BuyToCoverStop / BuyToCoverLimit) cancels any
    still-resting order tagged "cover" before placing a new one on the
    first cover call of a new bar - but only if the execution engine it's
    driving actually exposes a cancel_cover_orders() method (checked via
    hasattr). the backtesting.py bridge (not in this repository) (used by /ntsl/backtest) has always
    had this method; ExecutionEngine (used by /backtest, /optimize,
    /walk-forward) did not, so grid/martingale strategies that resubmit a
    protective cover order every bar without ever calling
    CancelPendingOrders in between (e.g. estrategia_D.ntsl*.ntsl)
    silently accumulated stale, wrongly-priced cover orders bar after
    bar - one of which could win the one-conditional-fill-per-candle slot
    (Rodada 29) instead of the current, correctly-priced one, or the
    position could simply end up resting behind several stale orders
    that never trigger, riding unprotected to the end of the data."""

    def test_cancel_cover_orders_cancels_only_cover_tagged_pending_orders(self):
        engine = ExecutionEngine(initial_cash=Decimal("1000000"))

        stale_cover = stop_sell("WIN", 1, Decimal("99500"), tags=["cover"])
        engine.submit_order(stale_cover)

        other_cover = stop_buy("WIN", 1, Decimal("99000"), tags=["cover"])
        engine.submit_order(other_cover)

        unrelated = limit_sell("WIN", 1, Decimal("100500"))
        engine.submit_order(unrelated)

        cancelled_count = engine.cancel_cover_orders()

        assert cancelled_count == 2
        assert stale_cover.status == OrderStatus.CANCELLED
        assert other_cover.status == OrderStatus.CANCELLED
        assert unrelated.is_active, "non-cover orders must not be touched"

    def test_new_cover_order_survives_its_own_cancel_cover_orders_call(self):
        """The runtime calls cancel_cover_orders() BEFORE placing the new
        cover order for the bar, so a freshly submitted cover order must
        never be swept up by a later call in the same bar."""
        engine = ExecutionEngine(initial_cash=Decimal("1000000"))

        stale_cover = stop_sell("WIN", 1, Decimal("99500"), tags=["cover"])
        engine.submit_order(stale_cover)

        engine.cancel_cover_orders()

        fresh_cover = stop_sell("WIN", 1, Decimal("99400"), tags=["cover"])
        engine.submit_order(fresh_cover)

        assert stale_cover.status == OrderStatus.CANCELLED
        assert fresh_cover.is_active


class TestCancelEntryOrders:
    """Rodada 61: the NTSL runtime's _place_order() cancels any still-
    resting order tagged "entry" before placing a new plain entry order
    (BuyStop/SellStop/SellShortStop/*Limit - NOT a Cover order, those use
    cancel_cover_orders() above) on the first entry submission of a new
    bar - but only if the execution engine exposes cancel_entry_orders()
    (checked via hasattr). manual NTSL (Nelogica) 10.4: an exposure-increasing
    order not filled by the next candle's close is cancelled or replaced
    by the platform. A script that recomputes and resubmits its entry
    order every bar it wants one live (the ordinary NTSL pattern for a
    retest/breakout entry whose trigger price tracks the market, e.g.
    estrategia_E.ntsl's reentry-on-retest block) used to queue a
    brand new resting order alongside every earlier bar's still-unfilled
    one instead of replacing it - confirmed via a minimal repro on
    the backtesting.py bridge (not in this repository) (pipeline a): a script resubmitting a
    SellShortStop every bar at a price far from the market accumulated
    14 simultaneously-resting orders before this fix, 1 after."""

    def test_cancel_entry_orders_cancels_only_entry_tagged_pending_orders(self):
        engine = ExecutionEngine(initial_cash=Decimal("1000000"))

        stale_entry = stop_sell("WIN", 1, Decimal("99500"), tags=["entry"])
        engine.submit_order(stale_entry)

        other_entry = stop_buy("WIN", 1, Decimal("99000"), tags=["entry"])
        engine.submit_order(other_entry)

        cover = stop_sell("WIN", 1, Decimal("99400"), tags=["cover"])
        engine.submit_order(cover)

        unrelated = limit_sell("WIN", 1, Decimal("100500"))
        engine.submit_order(unrelated)

        cancelled_count = engine.cancel_entry_orders()

        assert cancelled_count == 2
        assert stale_entry.status == OrderStatus.CANCELLED
        assert other_entry.status == OrderStatus.CANCELLED
        assert cover.is_active, "cover-tagged orders must not be touched"
        assert unrelated.is_active, "untagged orders must not be touched"

    def test_new_entry_order_survives_its_own_cancel_entry_orders_call(self):
        """The runtime calls cancel_entry_orders() BEFORE placing the new
        entry order for the bar, so a freshly submitted entry order must
        never be swept up by a later call in the same bar."""
        engine = ExecutionEngine(initial_cash=Decimal("1000000"))

        stale_entry = stop_sell("WIN", 1, Decimal("99500"), tags=["entry"])
        engine.submit_order(stale_entry)

        engine.cancel_entry_orders()

        fresh_entry = stop_sell("WIN", 1, Decimal("99400"), tags=["entry"])
        engine.submit_order(fresh_entry)

        assert stale_entry.status == OrderStatus.CANCELLED
        assert fresh_entry.is_active


class TestRecheckSameBarFills:
    """Rodada 64: a cover order placed by strategy logic reacting to a
    fill that just happened on THIS SAME candle (e.g. NTSLRuntime's
    on_bar() filling a market entry, then immediately placing a target/
    stop for it) is invisible to that candle's own process_candle() call
    - it didn't exist yet when that ran. Without a second check, such an
    order only becomes eligible starting the NEXT candle, even if THIS
    candle's own remaining range already reaches it."""

    def test_a_cover_order_placed_after_process_candle_still_fills_this_same_candle(self):
        engine = ExecutionEngine(initial_cash=Decimal("1000000"))

        entry = market_buy("WIN", 1)
        engine.submit_order(entry)

        candle = Candle(
            symbol="WIN", timeframe=CandleTimeframe.M15, timestamp=datetime.now(),
            open=Decimal("100000"), high=Decimal("100200"),
            low=Decimal("99900"), close=Decimal("100100"),
            volume=Decimal("1000"),
        )
        engine.process_candle(candle)
        assert entry.status == OrderStatus.FILLED
        assert engine.positions["WIN"].quantity == Decimal("1")

        # Strategy logic reacting to the just-filled entry places a
        # target - reachable within THIS candle's own high (100200).
        target = limit_sell("WIN", 1, Decimal("100150"), tags=["cover"])
        engine.submit_order(target)
        assert target.status != OrderStatus.FILLED, (
            "sanity check: process_candle() already ran for this candle, "
            "so submitting the order alone must not fill it"
        )

        engine.recheck_same_bar_fills(candle)

        assert target.status == OrderStatus.FILLED, (
            "the target was reachable within the SAME candle the "
            "position opened on - recheck_same_bar_fills() must catch "
            "it instead of leaving it for the next candle"
        )
        assert "WIN" not in engine.positions, "position should be flat and closed out"

    def test_does_nothing_when_nothing_new_is_eligible(self):
        """Calling it when there's nothing new to catch must be a safe
        no-op, not re-fire anything already resolved this candle."""
        engine = ExecutionEngine(initial_cash=Decimal("1000000"))

        entry = market_buy("WIN", 1)
        engine.submit_order(entry)

        candle = Candle(
            symbol="WIN", timeframe=CandleTimeframe.M15, timestamp=datetime.now(),
            open=Decimal("100000"), high=Decimal("100050"),
            low=Decimal("99950"), close=Decimal("100010"),
            volume=Decimal("1000"),
        )
        engine.process_candle(candle)
        equity_before = engine.equity

        engine.recheck_same_bar_fills(candle)

        assert engine.positions["WIN"].quantity == Decimal("1")
        assert engine.equity == equity_before


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def market_buy(symbol: str, quantity: Decimal | float) -> Order:
    """Helper: create market buy order"""
    return Order(
        symbol=symbol,
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=Decimal(str(quantity)),
    )


def limit_buy(symbol: str, quantity: Decimal | float, 
              limit_price: Decimal | float) -> Order:
    """Helper: create limit buy order"""
    return Order(
        symbol=symbol,
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        quantity=Decimal(str(quantity)),
        limit_price=Decimal(str(limit_price)),
    )


class TestExecutionEngineCurrencyConversion:
    """Fase 2: the new *_currency() methods (engine/instruments/).
    Points-based properties (cash, equity, unrealized_pnl,
    max_drawdown %, etc.) must be completely unaffected by whether an
    instrument_spec is configured - that is the whole point of this
    architecture (execution/margin logic must never depend on it)."""

    WIN = InstrumentSpec(
        symbol="WIN", asset_type=AssetType.FUTURES,
        point_value=Decimal("0.20"), tick_size=Decimal("5"),
    )

    def _candle(self, close: Decimal, symbol: str = "WIN") -> Candle:
        return Candle(
            symbol=symbol, timeframe=CandleTimeframe.M5, timestamp=datetime.now(),
            open=close, high=close, low=close, close=close, volume=Decimal("1000"),
        )

    def test_no_spec_means_currency_methods_return_none(self):
        engine = ExecutionEngine(initial_cash=Decimal("50000"))
        assert engine.equity_currency() is None
        assert engine.realized_pnl_currency() is None
        assert engine.unrealized_pnl_currency() is None
        assert engine.total_pnl_currency() is None
        assert engine.max_drawdown_currency() is None
        assert engine.expectancy_currency() is None

    def test_points_state_identical_with_and_without_spec(self):
        no_spec = ExecutionEngine(initial_cash=Decimal("50000"))
        with_spec = ExecutionEngine(initial_cash=Decimal("50000"), instrument_spec=self.WIN)

        for engine in (no_spec, with_spec):
            engine.submit_order(market_buy("WIN", 1))
            engine.process_candle(self._candle(Decimal("100000")))
            engine.process_candle(self._candle(Decimal("100200")))  # +200 points unrealized

        assert no_spec.cash == with_spec.cash
        assert no_spec.equity == with_spec.equity
        assert no_spec._max_drawdown == with_spec._max_drawdown

    def test_unrealized_pnl_currency_scales_correctly(self):
        engine = ExecutionEngine(initial_cash=Decimal("50000"), instrument_spec=self.WIN)
        engine.submit_order(market_buy("WIN", 1))
        engine.process_candle(self._candle(Decimal("100000")))
        engine.process_candle(self._candle(Decimal("100500")))  # +500 points

        assert engine.equity - Decimal("50000") == Decimal("500")  # points, unconverted
        assert engine.unrealized_pnl_currency() == Decimal("100.00")  # 500 * 0.20
        assert engine.equity_currency() == Decimal("50000") + Decimal("100.00")

    def test_max_drawdown_currency(self):
        engine = ExecutionEngine(initial_cash=Decimal("50000"), instrument_spec=self.WIN)
        engine.submit_order(market_buy("WIN", 1))
        engine.process_candle(self._candle(Decimal("100000")))
        engine.process_candle(self._candle(Decimal("100500")))  # peak: +500 points
        engine.process_candle(self._candle(Decimal("100200")))  # drawdown from peak: 300 points

        assert engine.max_drawdown_currency() == Decimal("300") * Decimal("0.20")

class TestStopLimitOrderFillsAtItsOwnLimit:
    """Rodada 50: a triggered stop-limit filled at the triggering bar's
    OPEN instead of at its own limit price, whenever the open sat on the
    favorable side of the limit - which is the ordinary shape of a
    single-bar dip-and-recover. Found while checking whether Optimization
    and Walk-Forward (both run on this native engine, not the
    backtesting.py bridge) still worked after the Rodada 48 fix to the
    bridge's own, differently-shaped version of this bug.

    _process_stop_limit_order() delegated straight to
    _process_limit_order(), whose "gapped through the limit -> fill at
    the (better) open" rule is correct ONLY for an order that was
    genuinely resting since before the bar started. A stop-limit is not
    that: it is dormant at the bar's open and is only "born" mid-bar,
    the moment price crosses the stop - so the open carries no meaning
    for it. A long protected by a sell-stop at -200 points, triggered by
    a bar whose open sat above the limit (routine for a dip-and-recover
    candle), filled at that open instead - handing back a PROFIT where a
    loss was configured, scaling without bound the further the open sat
    from the limit.
    """

    SOURCE = """
    var n : Float;
    begin
      n := n + 1;
      if (n = 3) then
        BuyAtMarket(1);
      if (n = 6) and (BuyPosition > 0) then
        SellToCoverStop(99800, 99800, BuyPosition);
    end.
    """

    @staticmethod
    def _spec():
        from engine.instruments.known_specs import build_known_registry

        return build_known_registry().get("WIN")

    def _dips_and_recovers(self, open_of_trigger_bar: float) -> list:
        """14 flat bars at 100000, except bar index 8 (the trigger bar):
        opens at `open_of_trigger_bar`, dips to 99700 (crossing the
        99800 stop) and closes back at 99950."""
        n = 14
        opens = [100000.0] * n
        highs = [100030.0] * n
        lows = [99970.0] * n
        closes = [100000.0] * n
        top = max(100010.0, open_of_trigger_bar + 10.0)
        opens[8], highs[8], lows[8], closes[8] = open_of_trigger_bar, top, 99700.0, 99950.0
        for i in range(9, n):
            opens[i] = highs[i] = lows[i] = closes[i] = 99950.0

        base_ts = datetime(2026, 8, 4, 9, 0)
        candles = []
        for i in range(n):
            candles.append(Candle(
                symbol="WIN", timeframe=CandleTimeframe.M1,
                timestamp=base_ts + timedelta(minutes=i),
                open=Decimal(str(opens[i])), high=Decimal(str(highs[i])),
                low=Decimal(str(lows[i])), close=Decimal(str(closes[i])),
                volume=Decimal("1000"),
            ))
        return candles

    def _run(self, open_of_trigger_bar: float):
        from engine.backtest import BacktestConfig, BacktestEngine
        from engine.strategy.ntsl_strategy import NTSLStrategy

        spec = self._spec()
        engine = BacktestEngine(
            strategy=NTSLStrategy(ntsl_source=self.SOURCE),
            config=BacktestConfig(
                initial_cash=Decimal("500000"), symbols=["WIN"], instrument_spec=spec,
                warmup_bars=2, commission_rate=Decimal("0"),
            ),
        )
        engine.run(self._dips_and_recovers(open_of_trigger_bar))
        trades, _, _ = engine.compute_canonical_result(spec)
        return trades

    @pytest.mark.parametrize("open_of_trigger_bar", [99900.0, 99800.0, 100000.0, 101000.0])
    def test_fills_at_the_limit_regardless_of_the_triggering_bar_open(self, open_of_trigger_bar):
        trades = self._run(open_of_trigger_bar)
        assert len(trades) == 1
        assert float(trades[0].exit_price) == 99800.0, (
            f"with the trigger bar opening at {open_of_trigger_bar}, the stop "
            "must still fill at its own 99800 limit - the bar's open must not "
            "improve (or worsen) it"
        )

    def test_a_gap_through_stop_and_limit_still_fills_worse_than_the_stop(self):
        """Rodada 63: this used to assert the OPPOSITE - that a bar
        gapping past stop==limit and never trading back must ride
        unfilled to end-of-data, since "the whole point of a stop-LIMIT
        is refusing to fill beyond the limit". A real 543-trade Profit
        Pro export of estrategia_A.ntsl disproves
        that: every real trade stops out near its configured distance
        on a real, routinely-gapping instrument, never rides the trend.
        Real Profit treats stop==limit (the only spelling the ToCover
        functions allow) as a stop-MARKET once triggered - filled at
        the worse of the stop price or the triggering bar's open, same
        as a plain STOP order, regardless of how far the gap goes."""
        n = 14
        opens = [100000.0] * n
        highs = [100030.0] * n
        lows = [99970.0] * n
        closes = [100000.0] * n
        for i in range(8, n):
            opens[i] = highs[i] = lows[i] = closes[i] = 99000.0
        highs[8] = 99050.0

        base_ts = datetime(2026, 8, 4, 9, 0)
        candles = [
            Candle(symbol="WIN", timeframe=CandleTimeframe.M1,
                  timestamp=base_ts + timedelta(minutes=i),
                  open=Decimal(str(opens[i])), high=Decimal(str(highs[i])),
                  low=Decimal(str(lows[i])), close=Decimal(str(closes[i])),
                  volume=Decimal("1000"))
            for i in range(n)
        ]

        from engine.backtest import BacktestConfig, BacktestEngine
        from engine.strategy.ntsl_strategy import NTSLStrategy

        spec = self._spec()
        engine = BacktestEngine(
            strategy=NTSLStrategy(ntsl_source=self.SOURCE),
            config=BacktestConfig(
                initial_cash=Decimal("500000"), symbols=["WIN"], instrument_spec=spec,
                warmup_bars=2, commission_rate=Decimal("0"),
            ),
        )
        engine.run(candles)
        trades, _, _ = engine.compute_canonical_result(spec)
        assert len(trades) == 1
        assert trades[0].exit_time == candles[8].timestamp, (
            "the stop must fire on the bar that actually gaps through it "
            "(index 8, Low=99000 <= stop=99800), not ride unfilled to "
            "end-of-data"
        )
        assert float(trades[0].exit_price) == 99000.0, (
            "gapped through the stop with the bar's own open (99000) worse "
            "than the configured stop (99800) - fills at that worse, "
            "realistic price, same as a plain STOP order would"
        )

    def test_a_resting_limit_order_still_gets_the_gap_improvement(self):
        """use_open_reference must default to True for the ordinary
        _process_limit_order() call path (a ,plain LIMIT order that has
        genuinely been resting) - only the stop-limit's own triggering
        bar is the special case."""
        from engine.execution.broker import Broker
        from engine.execution.events import MarketEvent
        from engine.execution.orders import limit_sell

        broker = Broker()
        order = limit_sell("WIN", 1, Decimal("99800"))
        broker.submit_order(order)

        event = MarketEvent(
            timestamp=datetime.now(), symbol="WIN",
            open=Decimal("100000"), high=Decimal("100100"),
            low=Decimal("99950"), close=Decimal("100050"), volume=Decimal("1000"),
        )
        fills = broker.process_market_event(event)
        assert len(fills) == 1
        assert fills[0].price == Decimal("100000"), (
            "a genuinely resting limit order gapping favourably must still "
            "improve to the bar's open - unaffected by the stop-limit fix"
        )


class TestCoverOrderCanFillOnItsOwnEntryBar:
    """Rodada 64, end-to-end through the real BacktestEngine/NTSLStrategy
    pipeline: a position that opens THIS bar (BuyAtMarket filling at
    this bar's own open) can have its target/stop reached within the
    REST of this SAME bar - a real Profit Pro export of
    estrategia_A.ntsl shows 60% of all its trades are
    exactly this shape (entry and exit inside one 15-min candle). Before
    this fix, a cover order the script places while reacting to a fill
    that just happened THIS bar was never checked against this bar's
    own remaining range - only starting the NEXT bar, one bar later
    than the real fill."""

    SOURCE = """
    var n : Float;
    begin
      n := n + 1;
      if (n = 3) and not HasPosition then
        BuyAtMarket(1);
      if HasPosition then
      begin
        SellToCoverLimit(BuyPrice + 100);
        SellToCoverStop(BuyPrice - 400, BuyPrice - 400);
      end;
    end.
    """

    @staticmethod
    def _spec():
        from engine.instruments.known_specs import build_known_registry

        return build_known_registry().get("WIN")

    def _entry_bar_reaches_target(self) -> list:
        """14 flat bars at 100000. n=3 (bar index 2) signals the entry,
        which fills at bar index 3's open (100000) - that SAME bar's
        high (100200) already covers the 100+point target."""
        n = 14
        opens = [100000.0] * n
        highs = [100030.0] * n
        lows = [99970.0] * n
        closes = [100000.0] * n
        highs[3], lows[3], closes[3] = 100200.0, 99950.0, 100050.0

        base_ts = datetime(2026, 8, 4, 9, 0)
        return [
            Candle(symbol="WIN", timeframe=CandleTimeframe.M1,
                   timestamp=base_ts + timedelta(minutes=i),
                   open=Decimal(str(opens[i])), high=Decimal(str(highs[i])),
                   low=Decimal(str(lows[i])), close=Decimal(str(closes[i])),
                   volume=Decimal("1000"))
            for i in range(n)
        ]

    def _run(self, candles: list):
        from engine.backtest import BacktestConfig, BacktestEngine
        from engine.strategy.ntsl_strategy import NTSLStrategy

        engine = BacktestEngine(
            strategy=NTSLStrategy(ntsl_source=self.SOURCE),
            config=BacktestConfig(
                initial_cash=Decimal("500000"), symbols=["WIN"], instrument_spec=self._spec(),
                warmup_bars=2, commission_rate=Decimal("0"),
            ),
        )
        engine.run(candles)
        trades, _, _ = engine.compute_canonical_result(self._spec())
        return trades

    def test_target_reachable_within_the_entry_bar_fills_that_same_bar(self):
        candles = self._entry_bar_reaches_target()
        trades = self._run(candles)
        assert len(trades) == 1
        assert trades[0].entry_time == candles[3].timestamp, (
            "sanity check: the entry fills at bar index 3's open"
        )
        assert trades[0].exit_time == candles[3].timestamp, (
            "the 100-point target was reachable within bar index 3's own "
            "high (100200) - the SAME bar the position opened on - so it "
            "must close there, not ride to the next bar's open"
        )
        assert float(trades[0].exit_price) == 100100.0, (
            "must fill at the target's own price (100100), not some other "
            "price from a later bar"
        )

    def test_a_position_resting_from_an_earlier_bar_is_unaffected(self):
        """Guard against the fix over-firing: a cover order re-declared
        on a bar where the position has been open for a while (the
        ordinary multi-bar case) must still only be checked starting
        the NEXT bar, exactly as before this fix - _entered_position_
        this_bar must gate strictly to the entry bar itself."""
        n = 14
        opens = [100000.0] * n
        highs = [100030.0] * n
        lows = [99970.0] * n
        closes = [100000.0] * n
        # Bar index 3 (the entry bar) stays flat - target NOT reachable
        # there. Bar index 5 is where it finally becomes reachable,
        # two bars after the position opened.
        highs[5] = 100200.0

        base_ts = datetime(2026, 8, 4, 9, 0)
        candles = [
            Candle(symbol="WIN", timeframe=CandleTimeframe.M1,
                   timestamp=base_ts + timedelta(minutes=i),
                   open=Decimal(str(opens[i])), high=Decimal(str(highs[i])),
                   low=Decimal(str(lows[i])), close=Decimal(str(closes[i])),
                   volume=Decimal("1000"))
            for i in range(n)
        ]
        trades = self._run(candles)
        assert len(trades) == 1
        assert trades[0].exit_time == candles[5].timestamp
        assert float(trades[0].exit_price) == 100100.0

    def test_leftover_sibling_cover_order_does_not_open_a_phantom_on_a_later_bar(self):
        """Broker.process_market_event() only guards ONE call at a time
        (Rodada 29's "at most one conditional fill per candle" is local
        to a single call) - it does NOT, by itself, stop a losing cover
        leg from surviving to fire on a LATER bar. The regular per-bar
        pipeline handles this correctly on its own (the flat-cleanup at
        the top of on_bar() runs in the SAME bar right after a normal
        fill, before any later bar's processing could see the leftover)
        - but recheck_same_bar_fills() closes the position from a POINT
        IN on_bar() that runs AFTER that cleanup already ran this bar,
        so a leftover sibling from a same-bar completion survives past
        it and is still resting when the NEXT bar's regular processing
        checks it - reachable there, with no opposite trade left to
        close against, it opens a phantom position instead."""
        n = 14
        opens = [100000.0] * n
        highs = [100030.0] * n
        lows = [99970.0] * n
        closes = [100000.0] * n
        # Entry bar (3): BOTH the target (100100) and stop (99600) are
        # reachable - the target wins (submitted first). Bar 4 dips
        # back down to where the stale stop would have triggered.
        highs[3], lows[3], closes[3] = 100200.0, 99500.0, 100050.0
        lows[4] = 99500.0

        base_ts = datetime(2026, 8, 4, 9, 0)
        candles = [
            Candle(symbol="WIN", timeframe=CandleTimeframe.M1,
                   timestamp=base_ts + timedelta(minutes=i),
                   open=Decimal(str(opens[i])), high=Decimal(str(highs[i])),
                   low=Decimal(str(lows[i])), close=Decimal(str(closes[i])),
                   volume=Decimal("1000"))
            for i in range(n)
        ]
        trades = self._run(candles)
        assert len(trades) == 1, (
            f"expected exactly 1 trade (target wins on the entry bar, "
            f"stale stop cancelled before bar 4 could see it), got "
            f"{len(trades)} - a phantom position opened from the leftover"
        )
        assert trades[0].exit_time == candles[3].timestamp
        assert float(trades[0].exit_price) == 100100.0


class TestScriptReactsAgainAfterASameBarClose:
    """A real 488-trade Profit Pro export of estrategia_A.ntsl
    .ntsl shows real entries filling right after a same-bar close, using
    THAT SAME bar's own close to re-decide (2026-06-23 11:15->11:30: a
    position opens and closes within bar 11:15, and Profit's very next
    entry fills at bar 11:30's open - one bar earlier than South Krenak, which
    only gets to check "not HasPosition" again on bar 11:30's OWN script
    pass, one bar after Profit already re-entered).

    Root cause: NTSLRuntime.on_bar() runs the script body exactly ONCE
    per bar, BEFORE _check_same_bar_cover_completion() can close a
    position later in that same bar's processing - so "if not
    HasPosition then ..." already evaluated (and skipped, position was
    open) by the time it goes flat. The script never gets a second look
    at ITS OWN bar's data once the position closes mid-processing.

    Fixed by re-running the top-level script body a second time right
    after a same-bar close, using a statement-identity marker
    (_bar_stmt_executed) so already-executed LEAF statements (an
    assignment, a loop, a trading call) can never fire twice in one bar
    - only IfStatement conditions are always re-evaluated fresh (cheap,
    side-effect-free reads), letting a branch that was false the first
    time (e.g. "not HasPosition") get a genuine second chance if state
    changed. Loop/procedure bodies are never touched by this marking -
    they keep running through the ordinary, unmodified dispatcher every
    time their OWN loop reaches them, so a for/while inside a script
    behaves identically to before this feature exists."""

    SOURCE = """
    var n : Float;
    begin
      n := n + 1;
      if (n >= 3) and not HasPosition and (Close > 100000) then
        BuyAtMarket(1);
      if HasPosition then
      begin
        SellToCoverLimit(BuyPrice + 100);
        SellToCoverStop(BuyPrice - 400, BuyPrice - 400);
      end;
    end.
    """

    @staticmethod
    def _spec():
        from engine.instruments.known_specs import build_known_registry

        return build_known_registry().get("WIN")

    def _candles(self):
        """Bar 2 (n=3): Close=100001 (>100000) signals the entry, which
        fills at bar 3's open. Bar 3's own range (100000-100200) covers
        the 100-point target - a same-bar close - AND bar 3's own Close
        (100050) is STILL >100000, so a script that gets a second look
        at THIS bar should re-enter, filling at bar 4's open. Bar 4's
        own Close (99900) is NOT >100000, so if the fix is absent and
        the only re-check happens on bar 4's own (too-late) pass
        instead, no second entry appears at all - a clean 1-trade vs.
        2-trade signal, not just an earlier-vs-later timing difference."""
        n = 14
        opens = [100000.0] * n
        highs = [100010.0] * n
        lows = [99990.0] * n
        closes = [99995.0] * n
        opens[2], highs[2], lows[2], closes[2] = 100000.0, 100010.0, 99990.0, 100001.0
        opens[3], highs[3], lows[3], closes[3] = 100000.0, 100200.0, 99900.0, 100050.0
        opens[4], highs[4], lows[4], closes[4] = 100050.0, 100060.0, 99800.0, 99900.0

        base_ts = datetime(2026, 8, 4, 9, 0)
        return [
            Candle(symbol="WIN", timeframe=CandleTimeframe.M1,
                   timestamp=base_ts + timedelta(minutes=i),
                   open=Decimal(str(opens[i])), high=Decimal(str(highs[i])),
                   low=Decimal(str(lows[i])), close=Decimal(str(closes[i])),
                   volume=Decimal("1000"))
            for i in range(n)
        ]

    def _run(self, source, candles):
        from engine.backtest import BacktestConfig, BacktestEngine
        from engine.strategy.ntsl_strategy import NTSLStrategy

        strategy = NTSLStrategy(ntsl_source=source)
        engine = BacktestEngine(
            strategy=strategy,
            config=BacktestConfig(
                initial_cash=Decimal("500000"), symbols=["WIN"], instrument_spec=self._spec(),
                warmup_bars=2, commission_rate=Decimal("0"),
            ),
        )
        engine.run(candles)
        trades, _, _ = engine.compute_canonical_result(self._spec())
        return trades, strategy._ntsl_runtime

    @staticmethod
    def _var(runtime, name):
        name = name.lower()
        for scope in runtime.env.scopes:
            if name in scope:
                return scope[name]
        return None

    def test_reenters_using_the_same_bar_its_position_just_closed_on(self):
        trades, _ = self._run(self.SOURCE, self._candles())
        assert len(trades) == 2, (
            f"expected 2 trades - the original same-bar round trip PLUS "
            f"a fresh entry reacting to bar 3's own still-true signal - "
            f"got {len(trades)}"
        )
        assert trades[0].exit_time == trades[0].entry_time, "first trade closes same-bar as usual"
        second = trades[1]
        assert second.entry_time == datetime(2026, 8, 4, 9, 4), (
            "the second entry must fill at bar 4's open - reacting to "
            "bar 3's OWN close, one bar earlier than bar 4's own (too "
            "late) script pass would have caught it"
        )

    def test_a_bar_counter_still_increments_exactly_once_per_bar(self):
        """The replay pass must never double-fire a plain, unconditional
        assignment - n must still count real bars 1:1, not skip or
        double-count on a bar where a same-bar close triggers a
        replay."""
        source = """
        var n : Float; nAtEntry : Float;
        begin
          n := n + 1;
          if (n >= 3) and not HasPosition and (Close > 100000) then
          begin
            BuyAtMarket(1);
            nAtEntry := n;
          end;
          if HasPosition then
          begin
            SellToCoverLimit(BuyPrice + 100);
            SellToCoverStop(BuyPrice - 400, BuyPrice - 400);
          end;
        end.
        """
        trades, runtime = self._run(source, self._candles())
        assert len(trades) == 2
        # nAtEntry captures n at the moment the SECOND BuyAtMarket ran
        # (during bar 3's replay pass, reacting to bar 3's own close) -
        # must be 4 (bar index 3, 1-indexed by this counter), not 5 or
        # higher, which would mean "n := n + 1" fired twice on bar 3
        # (once per pass) before the second entry read it.
        assert self._var(runtime, "nAtEntry") == Decimal("4"), (
            "n was incremented more than once on the replay bar - the "
            "bar counter is no longer 1:1 with real bars"
        )

    def test_a_loop_inside_the_script_is_unaffected(self):
        """A for-loop reached through the SAME top-level statement list
        this feature instruments must keep running through the
        ordinary, unmodified per-iteration dispatcher - the statement-
        identity marker must never reach inside a loop's own body, or
        it would silently skip every iteration after the first."""
        source = """
        var n : Float; i : Float; vSum : Float;
        begin
          n := n + 1;
          vSum := 0;
          for i := 1 to 5 do
            vSum := vSum + i;
          if (n >= 3) and not HasPosition and (Close > 100000) then
            BuyAtMarket(1);
          if HasPosition then
          begin
            SellToCoverLimit(BuyPrice + 100);
            SellToCoverStop(BuyPrice - 400, BuyPrice - 400);
          end;
        end.
        """
        trades, runtime = self._run(source, self._candles())
        assert len(trades) == 2, (
            "the loop existing in the script must not interfere with "
            "the same-bar re-entry feature"
        )
        # vSum := 0; for i:=1 to 5 do vSum := vSum + i always sums to
        # 15 in exactly one pass. If the replay pass ran the loop's own
        # iterations again (rather than skipping the whole loop
        # statement as one already-executed unit), vSum would come out
        # doubled (30) or otherwise wrong on the replay bar.
        assert self._var(runtime, "vSum") == Decimal("15"), (
            "the loop re-ran (or partially re-ran) on the replay bar - "
            "vSum should sum 1..5 exactly once"
        )
