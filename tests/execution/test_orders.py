"""
Comprehensive Pytest Suite for Orders Module

Tests:
- Order creation (Market, Limit, Stop, Stop-Limit)
- Order validation (quantity, price, side)
- Order lifecycle (PENDING → FILLED/CANCELLED)
- Order helpers (market_buy, market_sell, etc.)
- Time-in-force validation
"""
import pytest
from decimal import Decimal
from datetime import datetime

from engine.execution.orders import (
    Order, OrderType, OrderSide, OrderStatus, TimeInForce,
    market_buy, market_sell, limit_buy, limit_sell,
    stop_buy, stop_sell, stop_limit_buy, stop_limit_sell
)


class TestOrderCreation:
    """Test order creation with various types"""

    def test_market_buy_order(self):
        """Create a valid market buy order"""
        order = market_buy("WDO", Decimal("10"))
        
        assert order.symbol == "WDO"
        assert order.order_type == OrderType.MARKET
        assert order.side == OrderSide.BUY
        assert order.quantity == Decimal("10")
        assert order.status == OrderStatus.PENDING
        assert order.limit_price is None
        assert order.stop_price is None

    def test_market_sell_order(self):
        """Create a valid market sell order"""
        order = market_sell("WIN", Decimal("5"))
        
        assert order.symbol == "WIN"
        assert order.order_type == OrderType.MARKET
        assert order.side == OrderSide.SELL
        assert order.quantity == Decimal("5")

    def test_limit_buy_order(self):
        """Create a valid limit buy order"""
        order = limit_buy("WDO", Decimal("10"), Decimal("118400"))
        
        assert order.order_type == OrderType.LIMIT
        assert order.side == OrderSide.BUY
        assert order.limit_price == Decimal("118400")

    def test_limit_sell_order(self):
        """Create a valid limit sell order"""
        order = limit_sell("WDO", Decimal("10"), Decimal("118600"))
        
        assert order.order_type == OrderType.LIMIT
        assert order.side == OrderSide.SELL
        assert order.limit_price == Decimal("118600")

    def test_stop_buy_order(self):
        """Create a valid stop buy order"""
        order = stop_buy("WDO", Decimal("10"), Decimal("118600"))
        
        assert order.order_type == OrderType.STOP
        assert order.side == OrderSide.BUY
        assert order.stop_price == Decimal("118600")

    def test_stop_sell_order(self):
        """Create a valid stop sell order"""
        order = stop_sell("WDO", Decimal("10"), Decimal("118400"))
        
        assert order.order_type == OrderType.STOP
        assert order.side == OrderSide.SELL
        assert order.stop_price == Decimal("118400")

    def test_stop_limit_buy_order(self):
        """Create a valid stop-limit buy order"""
        order = stop_limit_buy("WDO", Decimal("10"), Decimal("118600"), Decimal("118650"))
        
        assert order.order_type == OrderType.STOP_LIMIT
        assert order.side == OrderSide.BUY
        assert order.stop_price == Decimal("118600")
        assert order.limit_price == Decimal("118650")

    def test_stop_limit_sell_order(self):
        """Create a valid stop-limit sell order"""
        order = stop_limit_sell("WDO", Decimal("10"), Decimal("118400"), Decimal("118350"))
        
        assert order.order_type == OrderType.STOP_LIMIT
        assert order.side == OrderSide.SELL
        assert order.stop_price == Decimal("118400")
        assert order.limit_price == Decimal("118350")


class TestOrderValidation:
    """Test order validation rules"""

    def test_negative_quantity_raises_error(self):
        """Negative quantity should raise ValueError"""
        with pytest.raises(ValueError, match="(?i)quantity"):
            market_buy("WDO", Decimal("-10"))

    def test_zero_quantity_raises_error(self):
        """Zero quantity should raise ValueError"""
        with pytest.raises(ValueError, match="(?i)quantity"):
            market_buy("WDO", Decimal("0"))

    def test_negative_price_raises_error_for_limit(self):
        """Negative limit price should raise ValueError"""
        with pytest.raises(ValueError, match="price"):
            limit_buy("WDO", Decimal("10"), Decimal("-118400"))

    def test_negative_price_raises_error_for_stop(self):
        """Negative stop price should raise ValueError"""
        with pytest.raises(ValueError, match="price"):
            stop_buy("WDO", Decimal("10"), Decimal("-118600"))

    def test_stop_limit_prices_validation(self):
        """Stop-limit order validates both prices"""
        # Valid
        order = stop_limit_buy("WDO", Decimal("10"), Decimal("118600"), Decimal("118650"))
        assert order.stop_price == Decimal("118600")
        assert order.limit_price == Decimal("118650")
        
        # Invalid stop price
        with pytest.raises(ValueError):
            stop_limit_buy("WDO", Decimal("10"), Decimal("-100"), Decimal("118650"))
        
        # Invalid limit price
        with pytest.raises(ValueError):
            stop_limit_buy("WDO", Decimal("10"), Decimal("118600"), Decimal("-100"))

    def test_market_order_no_price_required(self):
        """Market orders don't require price"""
        order = market_buy("WDO", Decimal("10"))
        assert order.limit_price is None
        assert order.stop_price is None


class TestOrderLifecycle:
    """Test order status transitions"""

    def test_order_starts_pending(self):
        """New orders start as PENDING"""
        order = market_buy("WDO", Decimal("10"))
        assert order.status == OrderStatus.PENDING

    def test_pending_to_filled(self):
        """Transition from PENDING to FILLED via fill"""
        order = market_buy("WDO", Decimal("10"))
        order.add_fill(Decimal("10"), Decimal("118500"))
        assert order.status == OrderStatus.FILLED
        assert order.avg_fill_price == Decimal("118500")
        assert order.filled_quantity == Decimal("10")

    def test_partial_fill(self):
        """Partial fill updates quantity"""
        order = market_buy("WDO", Decimal("10"))
        order.add_fill(Decimal("5"), Decimal("118500"))
        assert order.status == OrderStatus.PARTIALLY_FILLED
        assert order.filled_quantity == Decimal("5")
        assert order.remaining_quantity == Decimal("5")

    def test_complete_partial_fill(self):
        """Complete a partially filled order"""
        order = market_buy("WDO", Decimal("10"))
        order.add_fill(Decimal("5"), Decimal("118500"))
        order.add_fill(Decimal("5"), Decimal("118510"))
        assert order.status == OrderStatus.FILLED
        assert order.filled_quantity == Decimal("10")
        assert order.remaining_quantity == Decimal("0")

    def test_cancel_order(self):
        """Cancel a pending order"""
        order = market_buy("WDO", Decimal("10"))
        order.cancel()
        assert order.status == OrderStatus.CANCELLED

    def test_cannot_cancel_filled_order(self):
        """Cannot cancel a filled order"""
        order = market_buy("WDO", Decimal("10"))
        order.add_fill(Decimal("10"), Decimal("118500"))
        with pytest.raises(ValueError):
            order.cancel()

    def test_reject_order(self):
        """Reject an order"""
        order = market_buy("WDO", Decimal("10"))
        order.reject("Insufficient margin")
        assert order.status == OrderStatus.REJECTED
        assert any("Insufficient margin" in tag for tag in order.tags)

    def test_expire_order(self):
        """Expire an order (time-in-force)"""
        order = limit_buy("WDO", Decimal("10"), Decimal("118400"))
        order.update_status(OrderStatus.EXPIRED)
        assert order.status == OrderStatus.EXPIRED


class TestTimeInForce:
    """Test Time-in-Force enum"""

    def test_day_order(self):
        """DAY order"""
        order = limit_buy("WDO", Decimal("10"), Decimal("118400"))
        order.time_in_force = TimeInForce.DAY
        assert order.time_in_force == TimeInForce.DAY

    def test_gtc_order(self):
        """GTC (Good Till Cancelled) order"""
        order = limit_buy("WDO", Decimal("10"), Decimal("118400"))
        order.time_in_force = TimeInForce.GTC
        assert order.time_in_force == TimeInForce.GTC

    def test_ioc_order(self):
        """IOC (Immediate or Cancel) order"""
        order = limit_buy("WDO", Decimal("10"), Decimal("118400"))
        order.time_in_force = TimeInForce.IOC
        assert order.time_in_force == TimeInForce.IOC

    def test_fok_order(self):
        """FOK (Fill or Kill) order"""
        order = limit_buy("WDO", Decimal("10"), Decimal("118400"))
        order.time_in_force = TimeInForce.FOK
        assert order.time_in_force == TimeInForce.FOK


class TestOrderHelpers:
    """Test order helper functions"""

    def test_market_buy_helper(self):
        """market_buy creates correct order"""
        order = market_buy("WDO", Decimal("10"))
        assert isinstance(order, Order)
        assert order.side == OrderSide.BUY
        assert order.order_type == OrderType.MARKET

    def test_market_sell_helper(self):
        """market_sell creates correct order"""
        order = market_sell("WDO", Decimal("10"))
        assert order.side == OrderSide.SELL
        assert order.order_type == OrderType.MARKET

    def test_limit_buy_helper(self):
        """limit_buy creates correct order"""
        order = limit_buy("WDO", Decimal("10"), Decimal("118400"))
        assert order.side == OrderSide.BUY
        assert order.order_type == OrderType.LIMIT
        assert order.limit_price == Decimal("118400")

    def test_limit_sell_helper(self):
        """limit_sell creates correct order"""
        order = limit_sell("WDO", Decimal("10"), Decimal("118600"))
        assert order.side == OrderSide.SELL
        assert order.order_type == OrderType.LIMIT
        assert order.limit_price == Decimal("118600")

    def test_stop_buy_helper(self):
        """stop_buy creates correct order"""
        order = stop_buy("WDO", Decimal("10"), Decimal("118600"))
        assert order.order_type == OrderType.STOP
        assert order.stop_price == Decimal("118600")

    def test_stop_sell_helper(self):
        """stop_sell creates correct order"""
        order = stop_sell("WDO", Decimal("10"), Decimal("118400"))
        assert order.order_type == OrderType.STOP
        assert order.stop_price == Decimal("118400")


class TestOrderProperties:
    """Test order calculated properties"""

    def test_remaining_quantity_full(self):
        """Remaining quantity when not filled"""
        order = market_buy("WDO", Decimal("10"))
        assert order.remaining_quantity == Decimal("10")

    def test_remaining_quantity_partial(self):
        """Remaining quantity after partial fill"""
        order = market_buy("WDO", Decimal("10"))
        order.add_fill(Decimal("6"), Decimal("118500"))
        assert order.remaining_quantity == Decimal("4")

    def test_is_active_pending(self):
        """is_active for pending order"""
        order = market_buy("WDO", Decimal("10"))
        assert order.is_active is True

    def test_is_active_filled(self):
        """is_active for filled order"""
        order = market_buy("WDO", Decimal("10"))
        order.add_fill(Decimal("10"), Decimal("118500"))
        assert order.is_active is False

    def test_is_active_cancelled(self):
        """is_active for cancelled order"""
        order = market_buy("WDO", Decimal("10"))
        order.cancel()
        assert order.is_active is False

    def test_is_buy(self):
        """is_buy property via side"""
        buy_order = market_buy("WDO", Decimal("10"))
        sell_order = market_sell("WDO", Decimal("10"))
        assert buy_order.side == OrderSide.BUY
        assert sell_order.side == OrderSide.SELL


class TestOrderEdgeCases:
    """Test edge cases and error handling"""

    def test_fill_more_than_quantity(self):
        """Cannot fill more than order quantity"""
        order = market_buy("WDO", Decimal("10"))
        with pytest.raises(ValueError, match="Fill would exceed"):
            order.add_fill(Decimal("15"), Decimal("118500"))

    def test_fill_zero_quantity(self):
        """Cannot fill zero quantity"""
        order = market_buy("WDO", Decimal("10"))
        with pytest.raises(ValueError, match="quantity"):
            order.add_fill(Decimal("0"), Decimal("118500"))

    def test_double_fill_to_complete(self):
        """Filling completed order raises error"""
        order = market_buy("WDO", Decimal("10"))
        order.add_fill(Decimal("10"), Decimal("118500"))
        with pytest.raises(ValueError, match="Fill would exceed"):
            order.add_fill(Decimal("1"), Decimal("118500"))

    def test_order_id_uniqueness(self):
        """Each order has unique ID"""
        order1 = market_buy("WDO", Decimal("10"))
        order2 = market_buy("WDO", Decimal("10"))
        assert order1.id != order2.id

    def test_created_at_timestamp(self):
        """Order has creation timestamp"""
        order = market_buy("WDO", Decimal("10"))
        assert order.created_at is not None
        assert isinstance(order.created_at, datetime)