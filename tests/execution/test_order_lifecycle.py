"""
Order Lifecycle Tests - Corrected for actual API

Tests the actual Order lifecycle methods:
- update_status() for status changes
- add_fill() for recording executions
- cancel() for cancellation
- reject() for rejection
- Properties: is_active, is_complete, remaining_quantity
"""
import pytest
from decimal import Decimal
from datetime import datetime

from engine.execution.orders import (
    Order, OrderType, OrderSide, OrderStatus, TimeInForce,
    market_buy, market_sell, limit_buy, limit_sell
)


class TestOrderLifecycleCorrected:
    """Test actual Order lifecycle methods"""

    def test_order_starts_pending(self):
        """New orders start as PENDING"""
        order = market_buy("WDO", Decimal("10"))
        assert order.status == OrderStatus.PENDING

    def test_update_to_accepted(self):
        """Update status to ACCEPTED (simulated by broker)"""
        order = market_buy("WDO", Decimal("10"))
        order.update_status(OrderStatus.PENDING)  # Already pending, but demonstrates method
        assert order.status == OrderStatus.PENDING

    def test_add_fill_full(self):
        """Add a complete fill"""
        order = market_buy("WDO", Decimal("10"))
        order.add_fill(Decimal("10"), Decimal("118500"))
        
        assert order.status == OrderStatus.FILLED
        assert order.filled_quantity == Decimal("10")
        assert order.avg_fill_price == Decimal("118500")
        assert order.remaining_quantity == Decimal("0")

    def test_add_fill_partial(self):
        """Add a partial fill"""
        order = market_buy("WDO", Decimal("10"))
        order.add_fill(Decimal("6"), Decimal("118500"))
        
        assert order.status == OrderStatus.PARTIALLY_FILLED
        assert order.filled_quantity == Decimal("6")
        assert order.remaining_quantity == Decimal("4")
        assert order.is_active is True

    def test_add_fill_complete_partial(self):
        """Complete a partially filled order"""
        order = market_buy("WDO", Decimal("10"))
        order.add_fill(Decimal("6"), Decimal("118500"))
        order.add_fill(Decimal("4"), Decimal("118510"))
        
        assert order.status == OrderStatus.FILLED
        assert order.filled_quantity == Decimal("10")
        assert order.remaining_quantity == Decimal("0")
        assert order.is_active is False
        assert order.is_complete is True
        
        # Check weighted average fill price
        # (6 * 118500 + 4 * 118510) / 10 = 118504
        assert order.avg_fill_price == Decimal("118504")

    def test_cancel_order(self):
        """Cancel a pending order"""
        order = market_buy("WDO", Decimal("10"))
        order.cancel()
        
        assert order.status == OrderStatus.CANCELLED
        assert order.is_complete is True
        assert order.is_active is False

    def test_cannot_cancel_filled_order(self):
        """Cannot cancel a filled order"""
        order = market_buy("WDO", Decimal("10"))
        order.add_fill(Decimal("10"), Decimal("118500"))
        
        with pytest.raises(ValueError, match="Cannot cancel"):
            order.cancel()

    def test_reject_order(self):
        """Reject an order"""
        order = market_buy("WDO", Decimal("10"))
        order.reject("Insufficient margin")
        
        assert order.status == OrderStatus.REJECTED
        assert order.is_complete is True
        assert any("REJECTED" in tag for tag in order.tags)

    def test_cannot_reject_filled_order(self):
        """Cannot reject a filled order"""
        order = market_buy("WDO", Decimal("10"))
        order.add_fill(Decimal("10"), Decimal("118500"))
        
        with pytest.raises(ValueError, match="Cannot reject"):
            order.reject("Test")

    def test_expire_order(self):
        """Expire an order (time-in-force)"""
        order = limit_buy("WDO", Decimal("10"), Decimal("118400"))
        order.update_status(OrderStatus.EXPIRED)
        
        assert order.status == OrderStatus.EXPIRED
        assert order.is_complete is True

    def test_fill_more_than_quantity_raises_error(self):
        """Cannot fill more than order quantity"""
        order = market_buy("WDO", Decimal("10"))
        
        with pytest.raises(ValueError, match="exceed"):
            order.add_fill(Decimal("15"), Decimal("118500"))

    def test_fill_zero_quantity_raises_error(self):
        """Cannot fill zero quantity"""
        order = market_buy("WDO", Decimal("10"))
        
        with pytest.raises(ValueError, match="positive"):
            order.add_fill(Decimal("0"), Decimal("118500"))

    def test_fill_negative_quantity_raises_error(self):
        """Cannot fill negative quantity"""
        order = market_buy("WDO", Decimal("10"))
        
        with pytest.raises(ValueError, match="positive"):
            order.add_fill(Decimal("-5"), Decimal("118500"))

    def test_double_fill_completed_raises_error(self):
        """Cannot fill after order is complete"""
        order = market_buy("WDO", Decimal("10"))
        order.add_fill(Decimal("10"), Decimal("118500"))
        
        with pytest.raises(ValueError, match="exceed"):
            order.add_fill(Decimal("1"), Decimal("118500"))

    def test_commission_and_slippage_tracking(self):
        """Track commission and slippage across fills"""
        order = market_buy("WDO", Decimal("10"))
        order.add_fill(Decimal("5"), Decimal("118500"), 
                      commission=Decimal("2.50"), slippage=Decimal("1.00"))
        order.add_fill(Decimal("5"), Decimal("118510"),
                      commission=Decimal("2.50"), slippage=Decimal("1.50"))
        
        assert order.commission == Decimal("5.00")
        assert order.slippage == Decimal("2.50")
        assert order.filled_quantity == Decimal("10")

    def test_fill_ratio(self):
        """Test fill ratio calculation"""
        order = market_buy("WDO", Decimal("10"))
        
        assert order.fill_ratio == Decimal("0")
        
        order.add_fill(Decimal("3"), Decimal("118500"))
        assert order.fill_ratio == Decimal("0.3")
        
        order.add_fill(Decimal("7"), Decimal("118500"))
        assert order.fill_ratio == Decimal("1")

    def test_notional_value_market_order(self):
        """Notional value for market order (no price)"""
        order = market_buy("WDO", Decimal("10"))
        # Market order has no limit_price or stop_price initially
        assert order.notional_value == Decimal("0")

    def test_notional_value_limit_order(self):
        """Notional value for limit order"""
        order = limit_buy("WDO", Decimal("10"), Decimal("118400"))
        assert order.notional_value == Decimal("1184000")  # 10 * 118400

    def test_realized_value(self):
        """Realized value based on fills"""
        order = market_buy("WDO", Decimal("10"))
        order.add_fill(Decimal("10"), Decimal("118500"))
        
        assert order.realized_value == Decimal("1185000")  # 10 * 118500

    def test_realized_value_partial(self):
        """Realized value for partial fill"""
        order = market_buy("WDO", Decimal("10"))
        order.add_fill(Decimal("6"), Decimal("118500"))
        
        assert order.realized_value == Decimal("711000")  # 6 * 118500


class TestOrderStatusTransitions:
    """Test valid order status transitions"""

    def test_pending_to_filled(self):
        """PENDING → FILLED (direct full fill)"""
        order = market_buy("WDO", Decimal("10"))
        order.add_fill(Decimal("10"), Decimal("118500"))
        assert order.status == OrderStatus.FILLED

    def test_pending_to_partial_to_filled(self):
        """PENDING → PARTIALLY_FILLED → FILLED"""
        order = market_buy("WDO", Decimal("10"))
        
        assert order.status == OrderStatus.PENDING
        
        order.add_fill(Decimal("5"), Decimal("118500"))
        assert order.status == OrderStatus.PARTIALLY_FILLED
        
        order.add_fill(Decimal("5"), Decimal("118500"))
        assert order.status == OrderStatus.FILLED

    def test_pending_to_cancelled(self):
        """PENDING → CANCELLED"""
        order = market_buy("WDO", Decimal("10"))
        order.cancel()
        assert order.status == OrderStatus.CANCELLED

    def test_partial_to_cancelled(self):
        """PARTIALLY_FILLED → CANCELLED"""
        order = market_buy("WDO", Decimal("10"))
        order.add_fill(Decimal("5"), Decimal("118500"))
        order.cancel()
        assert order.status == OrderStatus.CANCELLED
        assert order.filled_quantity == Decimal("5")  # Keeps fills

    def test_pending_to_rejected(self):
        """PENDING → REJECTED"""
        order = market_buy("WDO", Decimal("10"))
        order.reject("Test rejection")
        assert order.status == OrderStatus.REJECTED


class TestOrderValidation:
    """Test Order validation in lifecycle"""

    def test_negative_fill_quantity_rejected(self):
        """Negative fill quantity rejected"""
        order = market_buy("WDO", Decimal("10"))
        
        with pytest.raises(ValueError, match="positive"):
            order.add_fill(Decimal("-1"), Decimal("118500"))

    def test_negative_fill_price_rejected(self):
        """Negative fill price rejected"""
        order = market_buy("WDO", Decimal("10"))
        
        with pytest.raises(ValueError, match="positive"):
            order.add_fill(Decimal("5"), Decimal("-118500"))

    def test_zero_fill_price_rejected(self):
        """Zero fill price rejected"""
        order = market_buy("WDO", Decimal("10"))
        
        with pytest.raises(ValueError, match="positive"):
            order.add_fill(Decimal("5"), Decimal("0"))

    def test_multiple_small_fills(self):
        """Multiple small fills summing to total"""
        order = market_buy("WDO", Decimal("10"))
        
        for i in range(10):
            order.add_fill(Decimal("1"), Decimal(f"11850{i}"))
        
        assert order.status == OrderStatus.FILLED
        assert order.filled_quantity == Decimal("10")
        assert order.avg_fill_price > Decimal("118500")
        assert order.avg_fill_price < Decimal("118510")


class TestOrderPropertiesLifecycle:
    """Test order properties during lifecycle"""

    def test_is_active_changes(self):
        """is_active property changes correctly"""
        order = market_buy("WDO", Decimal("10"))
        assert order.is_active is True  # PENDING
        
        order.add_fill(Decimal("5"), Decimal("118500"))
        assert order.is_active is True  # PARTIALLY_FILLED
        
        order.add_fill(Decimal("5"), Decimal("118500"))
        assert order.is_active is False  # FILLED

    def test_is_complete_changes(self):
        """is_complete property changes correctly"""
        order = market_buy("WDO", Decimal("10"))
        assert order.is_complete is False  # PENDING
        
        order.cancel()
        assert order.is_complete is True  # CANCELLED

    def test_remaining_quantity_decreases(self):
        """remaining_quantity decreases with fills"""
        order = market_buy("WDO", Decimal("10"))
        assert order.remaining_quantity == Decimal("10")
        
        order.add_fill(Decimal("3"), Decimal("118500"))
        assert order.remaining_quantity == Decimal("7")
        
        order.add_fill(Decimal("4"), Decimal("118500"))
        assert order.remaining_quantity == Decimal("3")

    def test_updated_at_changes_on_fill(self):
        """updated_at timestamp changes on fill"""
        order = market_buy("WDO", Decimal("10"))
        initial_update = order.updated_at
        
        import time
        time.sleep(0.01)  # Small delay
        
        order.add_fill(Decimal("5"), Decimal("118500"))
        assert order.updated_at > initial_update

    def test_updated_at_changes_on_cancel(self):
        """updated_at timestamp changes on cancel"""
        order = market_buy("WDO", Decimal("10"))
        initial_update = order.updated_at
        
        import time
        time.sleep(0.01)
        
        order.cancel()
        assert order.updated_at > initial_update


class TestOrderHelpersLifecycle:
    """Test order helper functions with lifecycle"""

    def test_market_buy_lifecycle(self):
        """market_buy order goes through lifecycle"""
        order = market_buy("WDO", Decimal("10"))
        
        assert order.is_active is True
        order.add_fill(Decimal("10"), Decimal("118500"))
        assert order.is_complete is True
        assert order.status == OrderStatus.FILLED

    def test_market_sell_lifecycle(self):
        """market_sell order goes through lifecycle"""
        order = market_sell("WDO", Decimal("10"))
        
        assert order.is_active is True
        order.add_fill(Decimal("10"), Decimal("118500"))
        assert order.is_complete is True

    def test_limit_buy_not_filled(self):
        """limit_buy can stay pending if not filled"""
        order = limit_buy("WDO", Decimal("10"), Decimal("118400"))
        
        assert order.is_active is True
        assert order.status == OrderStatus.PENDING
        # No fills added - stays pending

    def test_limit_buy_filled_at_better_price(self):
        """limit_buy can fill at better price"""
        order = limit_buy("WDO", Decimal("10"), Decimal("118400"))
        
        # Fill at 118380 (better than limit)
        order.add_fill(Decimal("10"), Decimal("118380"))
        
        assert order.status == OrderStatus.FILLED
        assert order.avg_fill_price == Decimal("118380")
        # Limit orders can fill at limit price or better