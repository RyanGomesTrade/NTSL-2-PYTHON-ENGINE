"""
Comprehensive Pytest Suite - Execution Engine Integration Tests

Tests the complete execution flow:
- Order submission → Broker processing → Fill → Position update → Portfolio tracking
"""
import pytest
from decimal import Decimal
from datetime import datetime

from engine.execution import (
    ExecutionEngine, market_buy, market_sell,
    limit_buy, limit_sell, stop_sell,
    SlippageModelType, CommissionModelType
)
from engine.execution.models import Candle, CandleTimeframe


class TestExecutionEngineBasic:
    """Test basic Execution Engine functionality"""

    def test_create_execution_engine(self):
        """Create engine with default settings"""
        engine = ExecutionEngine(
            initial_cash=Decimal("1000000")
        )
        
        assert engine.cash == Decimal("1000000")
        assert engine.portfolio is not None
        assert engine.broker is not None

    def test_create_engine_with_slippage(self):
        """Create engine with slippage model"""
        engine = ExecutionEngine(
            initial_cash=Decimal("1000000"),
            slippage_model_type=SlippageModelType.PERCENTAGE,
            slippage_params={"percentage": Decimal("0.001")}
        )
        
        assert engine.slippage_model is not None

    def test_create_engine_with_commission(self):
        """Create engine with commission model"""
        engine = ExecutionEngine(
            initial_cash=Decimal("1000000"),
            commission_model_type=CommissionModelType.FIXED,
            commission_params={"per_trade": Decimal("5.00")}
        )
        
        assert engine.commission_model is not None


class TestOrderExecution:
    """Test order execution flow"""

    def test_submit_market_order(self):
        """Submit market order"""
        engine = ExecutionEngine(initial_cash=Decimal("1000000"))
        
        order = market_buy("WDO", Decimal("10"))
        submitted = engine.submit_order(order)
        
        assert submitted is True
        assert order.is_active is True

    def test_process_candle_fills_market_order(self):
        """Process candle fills market order"""
        engine = ExecutionEngine(initial_cash=Decimal("1000000"))
        
        order = market_buy("WDO", Decimal("10"))
        engine.submit_order(order)
        
        candle = Candle(
            symbol="WDO",
            timeframe=CandleTimeframe.M5,
            timestamp=datetime.now(),
            open=Decimal("118500"),
            high=Decimal("118550"),
            low=Decimal("118450"),
            close=Decimal("118520"),
            volume=Decimal("1000")
        )
        
        engine.process_candle(candle)
        
        assert order.status.value == "filled"
        assert order.filled_quantity == Decimal("10")

    def test_position_created_on_fill(self):
        """Position created when order fills"""
        engine = ExecutionEngine(initial_cash=Decimal("1000000"))
        
        order = market_buy("WDO", Decimal("10"))
        engine.submit_order(order)
        
        candle = Candle(
            "WDO", CandleTimeframe.M5, datetime.now(),
            Decimal("118500"), Decimal("118550"),
            Decimal("118450"), Decimal("118520"),
            Decimal("1000")
        )
        engine.process_candle(candle)
        
        pos = engine.positions.get("WDO")
        assert pos is not None
        assert pos.is_long is True
        assert pos.quantity == Decimal("10")

    def test_portfolio_updated_on_fill(self):
        """Portfolio cash updated when order fills"""
        engine = ExecutionEngine(initial_cash=Decimal("1000000"))
        
        initial_cash = engine.portfolio.cash
        
        order = market_buy("WDO", Decimal("10"))
        engine.submit_order(order)
        
        candle = Candle(
            "WDO", CandleTimeframe.M5, datetime.now(),
            Decimal("118500"), Decimal("118550"),
            Decimal("118450"), Decimal("118520"),
            Decimal("1000")
        )
        engine.process_candle(candle)
        
        # Cash should decrease due to margin
        state = engine.portfolio.get_state()
        assert state.margin_used > 0


class TestLimitOrderExecution:
    """Test limit order execution"""

    def test_limit_buy_not_filled(self):
        """Limit buy not filled if price not reached"""
        engine = ExecutionEngine(initial_cash=Decimal("1000000"))
        
        # Limit buy @ 118400
        order = limit_buy("WDO", Decimal("10"), Decimal("118400"))
        engine.submit_order(order)
        
        # Candle stays above limit
        candle = Candle(
            "WDO", CandleTimeframe.M5, datetime.now(),
            Decimal("118500"), Decimal("118550"),
            Decimal("118450"), Decimal("118520"),
            Decimal("1000")
        )
        engine.process_candle(candle)
        
        # Should not fill (low 118450 > limit 118400)
        assert order.status.value != "FILLED"

    def test_limit_buy_filled(self):
        """Limit buy filled when price reached"""
        engine = ExecutionEngine(initial_cash=Decimal("2000000"))
        
        # Limit buy @ 118500
        order = limit_buy("WDO", Decimal("10"), Decimal("118500"))
        engine.submit_order(order)
        
        # Candle touches limit
        candle = Candle(
            "WDO", CandleTimeframe.M5, datetime.now(),
            Decimal("118500"), Decimal("118550"),
            Decimal("118450"), Decimal("118520"),
            Decimal("1000")
        )
        engine.process_candle(candle)
        
        # Should fill (low 118450 < limit 118500)
        assert order.status.value == "filled"

    def test_limit_sell_filled(self):
        """Limit sell filled when price reached"""
        engine = ExecutionEngine(initial_cash=Decimal("1000000"))
        
        # Open short first
        short_order = market_sell("WDO", Decimal("10"))
        engine.submit_order(short_order)
        
        candle1 = Candle(
            "WDO", CandleTimeframe.M5, datetime.now(),
            Decimal("118500"), Decimal("118550"),
            Decimal("118450"), Decimal("118520"),
            Decimal("1000")
        )
        engine.process_candle(candle1)
        
        # Limit sell @ 118600
        order = limit_sell("WDO", Decimal("10"), Decimal("118600"))
        engine.submit_order(order)
        
        # Candle touches limit
        candle2 = Candle(
            "WDO", CandleTimeframe.M5, datetime.now(),
            Decimal("118520"), Decimal("118650"),
            Decimal("118500"), Decimal("118620"),
            Decimal("1000")
        )
        engine.process_candle(candle2)
        
        # Should fill (high 118650 > limit 118600)
        assert order.status.value == "filled"

    def test_limit_buy_fills_at_open_when_gapped_through(self):
        """Bar opens BELOW the buy limit price (a gap down, better for
        the buyer) - fill must clamp to the open, not the close, or a
        real market gap hands the buyer an arbitrary, unrelated price
        (Rodada 28 fix: broker.py's limit path used event.close and
        never checked for a gap at all, unlike its own stop-order path,
        which already did this correctly)."""
        engine = ExecutionEngine(initial_cash=Decimal("2000000"))

        order = limit_buy("WDO", Decimal("10"), Decimal("118500"))
        engine.submit_order(order)

        # Gapped down through the limit: open (118300) < limit (118500)
        candle = Candle(
            "WDO", CandleTimeframe.M5, datetime.now(),
            Decimal("118300"), Decimal("118350"),
            Decimal("118250"), Decimal("118320"),
            Decimal("1000"),
        )
        engine.process_candle(candle)

        assert order.status.value == "filled"
        assert order.avg_fill_price == Decimal("118300")

    def test_limit_sell_fills_at_open_when_gapped_through(self):
        """Bar opens ABOVE the sell limit price (a gap up, better for
        the seller) - fill must clamp to the open, not the close."""
        engine = ExecutionEngine(initial_cash=Decimal("1000000"))

        short_order = market_sell("WDO", Decimal("10"))
        engine.submit_order(short_order)
        candle1 = Candle(
            "WDO", CandleTimeframe.M5, datetime.now(),
            Decimal("118500"), Decimal("118550"),
            Decimal("118450"), Decimal("118520"),
            Decimal("1000"),
        )
        engine.process_candle(candle1)

        order = limit_sell("WDO", Decimal("10"), Decimal("118500"))
        engine.submit_order(order)

        # Gapped up through the limit: open (118700) > limit (118500)
        candle2 = Candle(
            "WDO", CandleTimeframe.M5, datetime.now(),
            Decimal("118700"), Decimal("118750"),
            Decimal("118650"), Decimal("118720"),
            Decimal("1000"),
        )
        engine.process_candle(candle2)

        assert order.status.value == "filled"
        assert order.avg_fill_price == Decimal("118700")

    def test_stop_and_limit_bracket_fills_only_once_per_candle(self):
        """A manual stop-loss + take-profit bracket (two independent
        resting orders on the same symbol, exactly what a strategy
        submits when it has no native OCO/bracket primitive) must fill
        AT MOST ONCE per candle. Before this fix, Broker.process_market_
        event() iterated every resting order independently with no
        guard between them - if a single candle's High/Low touched BOTH
        levels, both filled: the first closed the long, and the second
        (now acting on a flat position) opened a phantom short (Rodada
        29)."""
        engine = ExecutionEngine(initial_cash=Decimal("2000000"))

        entry = market_buy("WDO", Decimal("10"))
        engine.submit_order(entry)
        entry_candle = Candle(
            "WDO", CandleTimeframe.M5, datetime.now(),
            Decimal("100000"), Decimal("100050"),
            Decimal("99950"), Decimal("100020"),
            Decimal("1000"),
        )
        engine.process_candle(entry_candle)
        assert engine.positions["WDO"].quantity == Decimal("10")

        stop_order = stop_sell("WDO", Decimal("10"), Decimal("99850"))
        target_order = limit_sell("WDO", Decimal("10"), Decimal("100300"))
        engine.submit_order(stop_order)
        engine.submit_order(target_order)

        # Touches BOTH the stop (low 99800 <= 99850) and the target
        # (high 100350 >= 100300) in the same candle.
        bracket_candle = Candle(
            "WDO", CandleTimeframe.M5, datetime.now(),
            Decimal("100000"), Decimal("100350"),
            Decimal("99800"), Decimal("100000"),
            Decimal("1000"),
        )
        engine.process_candle(bracket_candle)

        # .positions only reports OPEN positions - a symbol dropping out
        # of it is exactly what "closed flat" (not "flipped short")
        # looks like here.
        assert "WDO" not in engine.positions, (
            f"Posicao deveria estar flat (fechada), mas ainda aparece como aberta: {engine.positions.get('WDO')}"
        )

        filled = [o for o in (stop_order, target_order) if o.status.value == "filled"]
        assert len(filled) == 1, "Exatamente uma das duas ordens do bracket deve preencher, nunca as duas."


class TestMultipleOrders:
    """Test multiple orders and positions"""

    def test_multiple_symbols(self):
        """Trade multiple symbols"""
        engine = ExecutionEngine(initial_cash=Decimal("1000000"))
        
        # Order 1: WDO long
        order1 = market_buy("WDO", Decimal("10"))
        engine.submit_order(order1)
        
        # Order 2: WIN short
        order2 = market_sell("WIN", Decimal("5"))
        engine.submit_order(order2)
        
        # Process candles
        candles = [
            Candle("WDO", CandleTimeframe.M5, datetime.now(),
                   Decimal("118500"), Decimal("118550"),
                   Decimal("118450"), Decimal("118520"), Decimal("1000")),
            Candle("WIN", CandleTimeframe.M5, datetime.now(),
                   Decimal("118600"), Decimal("118650"),
                   Decimal("118550"), Decimal("118620"), Decimal("800")),
        ]
        
        for candle in candles:
            engine.process_candle(candle)
        
        # Check positions
        assert "WDO" in engine.positions
        assert "WIN" in engine.positions
        assert engine.positions["WDO"].is_long is True
        assert engine.positions["WIN"].is_short is True

    def test_multiple_orders_same_symbol(self):
        """Multiple orders for same symbol"""
        engine = ExecutionEngine(initial_cash=Decimal("1000000"))
        
        # Order 1
        order1 = market_buy("WDO", Decimal("5"))
        engine.submit_order(order1)
        
        # Order 2
        order2 = market_buy("WDO", Decimal("5"))
        engine.submit_order(order2)
        
        candle = Candle(
            "WDO", CandleTimeframe.M5, datetime.now(),
            Decimal("118500"), Decimal("118550"),
            Decimal("118450"), Decimal("118520"),
            Decimal("1000")
        )
        engine.process_candle(candle)
        
        # Both should fill
        assert order1.status.value == "filled"
        assert order2.status.value == "filled"
        
        # Position should have 10 contracts
        pos = engine.positions["WDO"]
        assert pos.quantity == Decimal("10")


class TestPortfolioIntegration:
    """Test portfolio integration with execution"""

    def test_equity_updates_with_pnl(self):
        """Equity updates as P&L changes"""
        engine = ExecutionEngine(initial_cash=Decimal("1000000"))
        
        # Open position
        order = market_buy("WDO", Decimal("10"))
        engine.submit_order(order)
        
        candle1 = Candle(
            "WDO", CandleTimeframe.M5, datetime.now(),
            Decimal("118500"), Decimal("118550"),
            Decimal("118450"), Decimal("118520"),
            Decimal("1000")
        )
        engine.process_candle(candle1)
        
        initial_equity = engine.portfolio.get_state().equity
        
        # Price moves up
        engine.portfolio.update_prices({"WDO": Decimal("118600")})
        
        new_equity = engine.portfolio.get_state().equity
        
        # Equity should increase
        assert new_equity > initial_equity

    def test_cash_changes_on_realization(self):
        """Cash changes when P&L realized"""
        engine = ExecutionEngine(initial_cash=Decimal("5000000"))
        
        initial_cash = engine.portfolio.cash
        
        # Open and close position
        open_order = market_buy("WDO", Decimal("10"))
        engine.submit_order(open_order)
        
        candle1 = Candle(
            "WDO", CandleTimeframe.M5, datetime.now(),
            Decimal("118500"), Decimal("118550"),
            Decimal("118450"), Decimal("118520"),
            Decimal("1000")
        )
        engine.process_candle(candle1)
        
        # Close position
        close_order = market_sell("WDO", Decimal("10"))
        engine.submit_order(close_order)
        
        candle2 = Candle(
            "WDO", CandleTimeframe.M5, datetime.now(),
            Decimal("118520"), Decimal("118650"),
            Decimal("118500"), Decimal("118620"),
            Decimal("1000")
        )
        engine.process_candle(candle2)
        
        # Cash should increase (realized profit)
        assert engine.portfolio.cash > initial_cash


class TestExecutionEdgeCases:
    """Test edge cases in execution"""

    def test_order_rejected_insufficient_margin(self):
        """Order rejected if insufficient margin"""
        engine = ExecutionEngine(initial_cash=Decimal("10000"))
        
        # Try to open large position
        order = market_buy("WDO", Decimal("1000"))  # Too large
        submitted = engine.submit_order(order)
        
        # Should be rejected or partial
        assert submitted is False or order.status.value in ["rejected", "pending"]

    def test_candle_processing_order(self):
        """Candles processed in order"""
        engine = ExecutionEngine(initial_cash=Decimal("1000000"))
        
        order = market_buy("WDO", Decimal("10"))
        engine.submit_order(order)
        
        # Multiple candles
        prices = [
            (Decimal("118500"), Decimal("118520")),
            (Decimal("118520"), Decimal("118550")),
            (Decimal("118550"), Decimal("118600")),
        ]
        
        for i, (open_p, close_p) in enumerate(prices):
            candle = Candle(
                "WDO", CandleTimeframe.M5, datetime.now(),
                open_p, open_p + Decimal("50"),
                open_p - Decimal("50"), close_p,
                Decimal("1000")
            )
            engine.process_candle(candle)
        
        # Order should be filled
        assert order.status.value == "filled"