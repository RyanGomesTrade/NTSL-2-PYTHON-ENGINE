"""
Comprehensive Pytest Suite for Position Module

Tests:
- Position creation and initialization
- Long/Short position management
- Position fills (open, increase, decrease, close, flip)
- P&L calculations (realized, unrealized)
- Position metrics
- PositionManager for multi-symbol tracking
"""
import pytest
from decimal import Decimal
from datetime import datetime

from engine.execution.position import Position, PositionSide, PositionManager


class TestPositionCreation:
    """Test position creation and initialization"""

    def test_create_empty_position(self):
        """Create empty position (FLAT)"""
        pos = Position(symbol="WDO")
        
        assert pos.symbol == "WDO"
        assert pos.side == PositionSide.FLAT
        assert pos.quantity == Decimal("0")
        assert pos.avg_entry_price == Decimal("0")
        assert pos.is_flat is True
        assert pos.is_long is False
        assert pos.is_short is False

    def test_create_position_with_symbol(self):
        """Position created with correct symbol"""
        pos = Position(symbol="WIN")
        assert pos.symbol == "WIN"

    def test_position_created_at(self):
        """Position has creation timestamp"""
        pos = Position(symbol="WDO")
        assert pos.created_at is not None
        assert isinstance(pos.created_at, datetime)


class TestLongPosition:
    """Test long position management"""

    def test_open_long_position(self):
        """Open a long position"""
        pos = Position(symbol="WDO")
        pos.apply_fill(
            quantity=Decimal("10"),
            price=Decimal("118500"),
            side="buy"
        )
        
        assert pos.side == PositionSide.LONG
        assert pos.quantity == Decimal("10")
        assert pos.avg_entry_price == Decimal("118500")
        assert pos.is_long is True

    def test_increase_long_position(self):
        """Increase long position (weighted average)"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        pos.apply_fill(Decimal("5"), Decimal("118600"), "buy")
        
        # Quantity: 10 + 5 = 15
        # Avg: (10*118500 + 5*118600) / 15 = 118533.33...
        assert pos.quantity == Decimal("15")
        # Decimal precision is 28 significant digits by default
        assert pos.avg_entry_price == (Decimal("10") * Decimal("118500") + Decimal("5") * Decimal("118600")) / Decimal("15")

    def test_partial_close_long(self):
        """Partially close long position"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        pos.apply_fill(Decimal("4"), Decimal("118600"), "sell", realized_pnl=Decimal("400"))
        
        assert pos.quantity == Decimal("6")
        assert pos.side == PositionSide.LONG
        assert pos.realized_pnl == Decimal("400")

    def test_close_long_position(self):
        """Close long position completely"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        pos.apply_fill(Decimal("10"), Decimal("118600"), "sell", realized_pnl=Decimal("1000"))
        
        assert pos.quantity == Decimal("0")
        assert pos.side == PositionSide.FLAT
        assert pos.realized_pnl == Decimal("1000")
        assert pos.is_flat is True

    def test_flip_long_to_short(self):
        """Flip from long to short"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        pos.apply_fill(Decimal("15"), Decimal("118600"), "sell", realized_pnl=Decimal("1000"))
        
        # Sold 15: close 10 long + open 5 short
        assert pos.side == PositionSide.SHORT
        assert pos.quantity == Decimal("5")
        assert pos.avg_entry_price == Decimal("118600")
        assert pos.realized_pnl == Decimal("1000")


class TestShortPosition:
    """Test short position management"""

    def test_open_short_position(self):
        """Open a short position"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "sell")
        
        assert pos.side == PositionSide.SHORT
        assert pos.quantity == Decimal("10")
        assert pos.avg_entry_price == Decimal("118500")
        assert pos.is_short is True

    def test_increase_short_position(self):
        """Increase short position (weighted average)"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "sell")
        pos.apply_fill(Decimal("5"), Decimal("118400"), "sell")
        
        # Quantity: 10 + 5 = 15
        # Avg: (10*118500 + 5*118400) / 15 = 118466.67
        assert pos.quantity == Decimal("15")
        # Decimal precision is 28 significant digits by default
        assert pos.avg_entry_price == (Decimal("10") * Decimal("118500") + Decimal("5") * Decimal("118400")) / Decimal("15")

    def test_partial_close_short(self):
        """Partially close short position"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "sell")
        pos.apply_fill(Decimal("4"), Decimal("118400"), "buy", realized_pnl=Decimal("400"))
        
        assert pos.quantity == Decimal("6")
        assert pos.side == PositionSide.SHORT
        assert pos.realized_pnl == Decimal("400")

    def test_close_short_position(self):
        """Close short position completely"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "sell")
        pos.apply_fill(Decimal("10"), Decimal("118400"), "buy", realized_pnl=Decimal("1000"))
        
        assert pos.quantity == Decimal("0")
        assert pos.side == PositionSide.FLAT
        assert pos.realized_pnl == Decimal("1000")

    def test_flip_short_to_long(self):
        """Flip from short to long"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "sell")
        pos.apply_fill(Decimal("15"), Decimal("118600"), "buy", realized_pnl=Decimal("-1000"))
        
        # Bought 15: close 10 short + open 5 long
        assert pos.side == PositionSide.LONG
        assert pos.quantity == Decimal("5")
        assert pos.avg_entry_price == Decimal("118600")
        assert pos.realized_pnl == Decimal("-1000")


class TestPositionPnL:
    """Test P&L calculations"""

    def test_unrealized_pnl_long_profit(self):
        """Unrealized P&L for long position with profit"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        pos.update_price(Decimal("118600"))
        
        # (118600 - 118500) * 10 = 1000
        assert pos.unrealized_pnl == Decimal("1000")
        assert pos.pnl_percent > 0

    def test_unrealized_pnl_long_loss(self):
        """Unrealized P&L for long position with loss"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        pos.update_price(Decimal("118400"))
        
        # (118400 - 118500) * 10 = -1000
        assert pos.unrealized_pnl == Decimal("-1000")
        assert pos.pnl_percent < 0

    def test_unrealized_pnl_short_profit(self):
        """Unrealized P&L for short position with profit (price down)"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "sell")
        pos.update_price(Decimal("118400"))
        
        # (118500 - 118400) * 10 = 1000
        assert pos.unrealized_pnl == Decimal("1000")

    def test_unrealized_pnl_short_loss(self):
        """Unrealized P&L for short position with loss (price up)"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "sell")
        pos.update_price(Decimal("118600"))
        
        # (118500 - 118600) * 10 = -1000
        assert pos.unrealized_pnl == Decimal("-1000")

    def test_total_pnl(self):
        """Total P&L (realized + unrealized)"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        pos.apply_fill(Decimal("5"), Decimal("118600"), "sell", realized_pnl=Decimal("500"))
        pos.update_price(Decimal("118700"))
        
        # Realized: 500
        # Unrealized: (118700 - 118500) * 5 = 1000
        # Total: 1500
        assert pos.realized_pnl == Decimal("500")
        assert pos.unrealized_pnl == Decimal("1000")
        assert pos.total_pnl == Decimal("1500")

    def test_pnl_percent(self):
        """P&L percentage calculation"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        pos.update_price(Decimal("118620"))
        
        # P&L % = (118620 - 118500) / 118500 * 100 = 0.101%
        assert pos.pnl_percent > 0
        assert pos.pnl_percent < Decimal("1")


class TestPositionMetrics:
    """Test position metrics and properties"""

    def test_notional_value(self):
        """Notional value calculation"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        pos.update_price(Decimal("118600"))
        
        assert pos.notional_value == Decimal("1186000")  # 10 * 118600

    def test_cost_basis(self):
        """Cost basis calculation"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        
        assert pos.cost_basis == Decimal("1185000")  # 10 * 118500

    def test_price_difference(self):
        """Price difference (current - avg_entry)"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        pos.update_price(Decimal("118600"))
        
        assert pos.price_difference == Decimal("100")

    def test_trade_history(self):
        """Track trade history with fill IDs"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy", fill_id="fill_001")
        pos.apply_fill(Decimal("5"), Decimal("118600"), "sell", realized_pnl=Decimal("500"), fill_id="fill_002")
        
        assert "fill_001" in pos.trade_history
        assert "fill_002" in pos.trade_history
        assert len(pos.trade_history) == 2

    def test_total_trades_counter(self):
        """Total trades counter"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy", fill_id="f1")
        assert pos.total_trades == 1
        
        pos.apply_fill(Decimal("5"), Decimal("118600"), "sell", realized_pnl=Decimal("500"), fill_id="f2")
        assert pos.total_trades == 2


class TestPositionManager:
    """Test PositionManager for multi-symbol tracking"""

    def test_create_position_manager(self):
        """Create empty position manager"""
        pm = PositionManager()
        assert len(pm.get_all_positions()) == 0
        assert len(pm.get_open_positions()) == 0

    def test_get_position_creates_if_missing(self):
        """get_position creates position if doesn't exist"""
        pm = PositionManager()
        pos = pm.get_position("WDO")
        
        assert pos is not None
        assert pos.symbol == "WDO"
        assert pos.is_flat is True

    def test_apply_fill_via_manager(self):
        """Apply fill through position manager"""
        pm = PositionManager()
        pm.apply_fill("WDO", Decimal("10"), Decimal("118500"), "buy", fill_id="f1")
        
        pos = pm.get_position("WDO")
        assert pos.is_long is True
        assert pos.quantity == Decimal("10")

    def test_get_open_positions(self):
        """Get only open (non-flat) positions"""
        pm = PositionManager()
        pm.apply_fill("WDO", Decimal("10"), Decimal("118500"), "buy", fill_id="f1")
        pm.apply_fill("WIN", Decimal("5"), Decimal("118600"), "sell", fill_id="f2")
        
        # Close WDO
        pm.apply_fill("WDO", Decimal("10"), Decimal("118600"), "sell", realized_pnl=Decimal("1000"), fill_id="f3")
        
        open_pos = pm.get_open_positions()
        assert len(open_pos) == 1
        assert "WIN" in open_pos
        assert "WDO" not in open_pos

    def test_update_multiple_prices(self):
        """Update prices for multiple positions"""
        pm = PositionManager()
        pm.apply_fill("WDO", Decimal("10"), Decimal("118500"), "buy", fill_id="f1")
        pm.apply_fill("WIN", Decimal("5"), Decimal("118600"), "sell", fill_id="f2")
        
        pm.update_prices({
            "WDO": Decimal("118600"),
            "WIN": Decimal("118550")
        })
        
        wdo_pos = pm.get_position("WDO")
        win_pos = pm.get_position("WIN")
        
        assert wdo_pos.unrealized_pnl == Decimal("1000")
        assert win_pos.unrealized_pnl == Decimal("250")

    def test_total_unrealized_pnl(self):
        """Calculate total unrealized P&L across all positions"""
        pm = PositionManager()
        pm.apply_fill("WDO", Decimal("10"), Decimal("118500"), "buy", fill_id="f1")
        pm.apply_fill("WIN", Decimal("5"), Decimal("118600"), "sell", fill_id="f2")
        
        pm.update_prices({
            "WDO": Decimal("118600"),
            "WIN": Decimal("118550")
        })
        
        # WDO: +1000, WIN: +250
        total = pm.total_unrealized_pnl
        assert total == Decimal("1250")

    def test_get_all_positions(self):
        """Get all positions including flat"""
        pm = PositionManager()
        pm.apply_fill("WDO", Decimal("10"), Decimal("118500"), "buy", fill_id="f1")
        pm.apply_fill("WDO", Decimal("10"), Decimal("118600"), "sell", realized_pnl=Decimal("1000"), fill_id="f2")
        
        all_pos = pm.get_all_positions()
        assert len(all_pos) == 1
        assert all_pos["WDO"].is_flat is True


class TestPositionEdgeCases:
    """Test edge cases and error handling"""

    def test_apply_fill_invalid_side(self):
        """Invalid side raises error"""
        pos = Position(symbol="WDO")
        with pytest.raises(ValueError, match="side"):
            pos.apply_fill(Decimal("10"), Decimal("118500"), "invalid")

    def test_apply_fill_zero_quantity(self):
        """Zero quantity raises error"""
        pos = Position(symbol="WDO")
        with pytest.raises(ValueError, match="quantity"):
            pos.apply_fill(Decimal("0"), Decimal("118500"), "buy")

    def test_update_price_negative(self):
        """Negative price raises error"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        with pytest.raises(ValueError, match="price"):
            pos.update_price(Decimal("-100"))

    def test_close_more_than_quantity(self):
        """Cannot close more than position quantity"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        # Trying to sell 15 when only have 10 should flip position
        pos.apply_fill(Decimal("15"), Decimal("118600"), "sell", realized_pnl=Decimal("1000"))
        assert pos.is_short is True
        assert pos.quantity == Decimal("5")

    def test_position_reset_on_close(self):
        """Position metrics reset when closed"""
        pos = Position(symbol="WDO")
        pos.apply_fill(Decimal("10"), Decimal("118500"), "buy")
        pos.update_price(Decimal("118600"))
        pos.apply_fill(Decimal("10"), Decimal("118600"), "sell", realized_pnl=Decimal("1000"))
        
        assert pos.quantity == Decimal("0")
        assert pos.unrealized_pnl == Decimal("0")
        assert pos.realized_pnl == Decimal("1000")  # Realized is kept