"""
Advanced Orders Tests - Stop Loss, Take Profit, Trailing Stop

Tests:
- StopLossOrder: Creation, validation, loss calculation, conversion to Order
- TakeProfitOrder: Creation, profit calculation, R:R ratio
- TrailingStopOrder: Tick-based, percent-based, price updates, triggers
"""
import pytest
from decimal import Decimal
from engine.execution.advanced_orders import (
    StopLossOrder, TakeProfitOrder, TrailingStopOrder,
    OrderSide, OrderType
)
from engine.execution.orders import Order


class TestStopLossOrder:
    """Test Stop Loss Orders"""

    def test_create_stop_loss_long(self):
        """Stop loss for long position (sell stop)"""
        sl = StopLossOrder(
            symbol="WDO",
            quantity=Decimal("10"),
            stop_price=Decimal("118400"),
            entry_price=Decimal("118500"),
            side=OrderSide.SELL
        )
        
        assert sl.symbol == "WDO"
        assert sl.quantity == Decimal("10")
        assert sl.stop_price == Decimal("118400")
        assert sl.entry_price == Decimal("118500")
        assert sl.side == OrderSide.SELL
        assert sl.is_active is True
        assert sl.triggered is False

    def test_stop_loss_loss_amount_long(self):
        """Calculate loss amount for long position"""
        sl = StopLossOrder(
            symbol="WDO",
            quantity=Decimal("10"),
            stop_price=Decimal("118400"),
            entry_price=Decimal("118500"),
            side=OrderSide.SELL
        )
        
        # Loss = (118500 - 118400) * 10 = 1000
        loss = sl.get_loss_amount()
        assert loss == Decimal("1000")

    def test_stop_loss_loss_percent_long(self):
        """Calculate loss percentage for long position"""
        sl = StopLossOrder(
            symbol="WDO",
            quantity=Decimal("10"),
            stop_price=Decimal("118400"),
            entry_price=Decimal("118500"),
            side=OrderSide.SELL
        )
        
        # Loss % = 100 / 118500 * 100 = 0.0844%
        loss_pct = sl.get_loss_percent()
        assert loss_pct > Decimal("0.08")
        assert loss_pct < Decimal("0.09")

    def test_stop_loss_to_order(self):
        """Convert stop loss to executable Order"""
        sl = StopLossOrder(
            symbol="WDO",
            quantity=Decimal("10"),
            stop_price=Decimal("118400"),
            entry_price=Decimal("118500"),
            side=OrderSide.SELL
        )
        
        order = sl.to_order()
        
        assert isinstance(order, Order)
        assert order.symbol == "WDO"
        assert order.side == OrderSide.SELL
        assert order.order_type == OrderType.STOP
        assert order.quantity == Decimal("10")
        assert order.stop_price == Decimal("118400")

    def test_stop_loss_update_price(self):
        """Manually update stop price"""
        sl = StopLossOrder(
            symbol="WDO",
            quantity=Decimal("10"),
            stop_price=Decimal("118400"),
            entry_price=Decimal("118500"),
            side=OrderSide.SELL
        )
        
        sl.update_stop_price(Decimal("118350"))
        assert sl.stop_price == Decimal("118350")
        
        # Loss increases
        loss = sl.get_loss_amount()
        assert loss == Decimal("1500")  # (118500 - 118350) * 10

    def test_stop_loss_invalid_quantity(self):
        """Negative quantity raises error"""
        with pytest.raises(ValueError, match="positive"):
            StopLossOrder(
                symbol="WDO",
                quantity=Decimal("-10"),
                stop_price=Decimal("118400"),
                entry_price=Decimal("118500")
            )

    def test_stop_loss_zero_quantity(self):
        """Zero quantity raises error"""
        with pytest.raises(ValueError, match="positive"):
            StopLossOrder(
                symbol="WDO",
                quantity=Decimal("0"),
                stop_price=Decimal("118400"),
                entry_price=Decimal("118500")
            )


class TestTakeProfitOrder:
    """Test Take Profit Orders"""

    def test_create_take_profit_long(self):
        """Take profit for long position (sell limit)"""
        tp = TakeProfitOrder(
            symbol="WDO",
            quantity=Decimal("10"),
            target_price=Decimal("118600"),
            entry_price=Decimal("118500"),
            side=OrderSide.SELL
        )
        
        assert tp.symbol == "WDO"
        assert tp.quantity == Decimal("10")
        assert tp.target_price == Decimal("118600")
        assert tp.side == OrderSide.SELL
        assert tp.is_active is True
        assert tp.filled is False

    def test_take_profit_profit_amount_long(self):
        """Calculate profit amount for long position"""
        tp = TakeProfitOrder(
            symbol="WDO",
            quantity=Decimal("10"),
            target_price=Decimal("118600"),
            entry_price=Decimal("118500"),
            side=OrderSide.SELL
        )
        
        # Profit = (118600 - 118500) * 10 = 1000
        profit = tp.get_profit_amount()
        assert profit == Decimal("1000")

    def test_take_profit_profit_percent_long(self):
        """Calculate profit percentage for long position"""
        tp = TakeProfitOrder(
            symbol="WDO",
            quantity=Decimal("10"),
            target_price=Decimal("118600"),
            entry_price=Decimal("118500"),
            side=OrderSide.SELL
        )
        
        # Profit % = 100 / 118500 * 100 = 0.0844%
        profit_pct = tp.get_profit_percent()
        assert profit_pct > Decimal("0.08")
        assert profit_pct < Decimal("0.09")

    def test_take_profit_to_order(self):
        """Convert take profit to executable Order"""
        tp = TakeProfitOrder(
            symbol="WDO",
            quantity=Decimal("10"),
            target_price=Decimal("118600"),
            entry_price=Decimal("118500"),
            side=OrderSide.SELL
        )
        
        order = tp.to_order()
        
        assert isinstance(order, Order)
        assert order.symbol == "WDO"
        assert order.side == OrderSide.SELL
        assert order.order_type == OrderType.LIMIT
        assert order.quantity == Decimal("10")
        assert order.limit_price == Decimal("118600")

    def test_take_profit_reward_risk_ratio(self):
        """Calculate R:R ratio vs stop loss"""
        tp = TakeProfitOrder(
            symbol="WDO",
            quantity=Decimal("10"),
            target_price=Decimal("118600"),
            entry_price=Decimal("118500"),
            side=OrderSide.SELL
        )
        
        sl = StopLossOrder(
            symbol="WDO",
            quantity=Decimal("10"),
            stop_price=Decimal("118400"),
            entry_price=Decimal("118500"),
            side=OrderSide.SELL
        )
        
        # Profit = 1000, Loss = 1000, R:R = 1:1
        ratio = tp.get_reward_risk_ratio(sl)
        assert ratio == Decimal("1")
        
        # Better R:R with wider stop
        sl2 = StopLossOrder(
            symbol="WDO",
            quantity=Decimal("10"),
            stop_price=Decimal("118450"),
            entry_price=Decimal("118500"),
            side=OrderSide.SELL
        )
        # Profit = 1000, Loss = 500, R:R = 2:1
        ratio2 = tp.get_reward_risk_ratio(sl2)
        assert ratio2 == Decimal("2")

    def test_take_profit_invalid_quantity(self):
        """Negative quantity raises error"""
        with pytest.raises(ValueError, match="positive"):
            TakeProfitOrder(
                symbol="WDO",
                quantity=Decimal("-10"),
                target_price=Decimal("118600"),
                entry_price=Decimal("118500")
            )


class TestTrailingStopOrder:
    """Test Trailing Stop Orders"""

    def test_create_trailing_stop_ticks(self):
        """Trailing stop with tick-based distance"""
        ts = TrailingStopOrder(
            symbol="WDO",
            quantity=Decimal("10"),
            trail_ticks=Decimal("20"),
            tick_size=Decimal("5"),
            initial_price=Decimal("118500"),
            side=OrderSide.SELL
        )
        
        assert ts.trail_ticks == Decimal("20")
        assert ts.trail_percent is None
        assert ts.tick_size == Decimal("5")
        assert ts.best_price_seen == Decimal("118500")
        # Stop = 118500 - (20 * 5) = 118400
        assert ts.current_stop_price == Decimal("118400")

    def test_create_trailing_stop_percent(self):
        """Trailing stop with percentage-based distance"""
        ts = TrailingStopOrder(
            symbol="WDO",
            quantity=Decimal("10"),
            trail_percent=Decimal("0.001"),  # 0.1%
            initial_price=Decimal("118500"),
            side=OrderSide.SELL
        )
        
        assert ts.trail_percent == Decimal("0.001")
        # Stop = 118500 - (118500 * 0.001) = 118381.5
        assert ts.current_stop_price == Decimal("118381.5")

    def test_create_trailing_stop_both_params(self):
        """Specifying both tick and percent raises error"""
        with pytest.raises(ValueError, match="either"):
            TrailingStopOrder(
                symbol="WDO",
                quantity=Decimal("10"),
                trail_ticks=Decimal("20"),
                trail_percent=Decimal("0.001"),
                initial_price=Decimal("118500")
            )

    def test_create_trailing_stop_neither_param(self):
        """Specifying neither param raises error"""
        with pytest.raises(ValueError, match="Must specify"):
            TrailingStopOrder(
                symbol="WDO",
                quantity=Decimal("10"),
                initial_price=Decimal("118500")
            )

    def test_trailing_stop_update_long_rising(self):
        """Trailing stop adjusts up as price rises (long position)"""
        ts = TrailingStopOrder(
            symbol="WDO",
            quantity=Decimal("10"),
            trail_ticks=Decimal("20"),
            tick_size=Decimal("5"),
            initial_price=Decimal("118500"),
            side=OrderSide.SELL
        )
        
        # Price rises to 118600
        updated = ts.update(Decimal("118600"))
        
        assert updated is True
        assert ts.best_price_seen == Decimal("118600")
        # New stop = 118600 - 100 = 118500
        assert ts.current_stop_price == Decimal("118500")

    def test_trailing_stop_update_long_falling(self):
        """Trailing stop doesn't adjust down when price falls"""
        ts = TrailingStopOrder(
            symbol="WDO",
            quantity=Decimal("10"),
            trail_ticks=Decimal("20"),
            tick_size=Decimal("5"),
            initial_price=Decimal("118500"),
            side=OrderSide.SELL
        )
        
        # Price falls to 118400
        updated = ts.update(Decimal("118400"))
        
        assert updated is False
        assert ts.best_price_seen == Decimal("118500")
        # Stop stays at 118400
        assert ts.current_stop_price == Decimal("118400")

    def test_trailing_stop_is_triggered_long(self):
        """Trailing stop triggers when price hits stop"""
        ts = TrailingStopOrder(
            symbol="WDO",
            quantity=Decimal("10"),
            trail_ticks=Decimal("20"),
            tick_size=Decimal("5"),
            initial_price=Decimal("118500"),
            side=OrderSide.SELL
        )
        
        # Price above stop - not triggered
        assert ts.is_triggered(Decimal("118450")) is False
        
        # Price at stop - triggered
        assert ts.is_triggered(Decimal("118400")) is True
        
        # Price below stop - triggered
        assert ts.is_triggered(Decimal("118350")) is True

    def test_trailing_stop_to_order(self):
        """Convert trailing stop to executable Order"""
        ts = TrailingStopOrder(
            symbol="WDO",
            quantity=Decimal("10"),
            trail_ticks=Decimal("20"),
            tick_size=Decimal("5"),
            initial_price=Decimal("118500"),
            side=OrderSide.SELL
        )
        
        order = ts.to_order()
        
        assert isinstance(order, Order)
        assert order.symbol == "WDO"
        assert order.side == OrderSide.SELL
        assert order.order_type == OrderType.STOP
        assert order.quantity == Decimal("10")
        assert order.stop_price == Decimal("118400")

    def test_trailing_stop_invalid_quantity(self):
        """Negative quantity raises error"""
        with pytest.raises(ValueError, match="positive"):
            TrailingStopOrder(
                symbol="WDO",
                quantity=Decimal("-10"),
                trail_ticks=Decimal("20"),
                initial_price=Decimal("118500")
            )

    def test_trailing_stop_short_position(self):
        """Trailing stop for short position (tracks lowest price)"""
        ts = TrailingStopOrder(
            symbol="WDO",
            quantity=Decimal("10"),
            trail_ticks=Decimal("20"),
            tick_size=Decimal("5"),
            initial_price=Decimal("118500"),
            side=OrderSide.BUY  # Buy stop for short exit
        )
        
        # Initial stop = 118500 + 100 = 118600
        assert ts.current_stop_price == Decimal("118600")
        
        # Price falls to 118400 - stop adjusts down
        updated = ts.update(Decimal("118400"))
        assert updated is True
        assert ts.best_price_seen == Decimal("118400")
        # New stop = 118400 + 100 = 118500
        assert ts.current_stop_price == Decimal("118500")
        
        # Price rises to 118500 - stop doesn't adjust up
        updated2 = ts.update(Decimal("118500"))
        assert updated2 is False
        assert ts.current_stop_price == Decimal("118500")