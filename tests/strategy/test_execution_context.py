"""
Tests for Execution Context

Tests for ExecutionContext, OrderResult, PositionInfo, AccountInfo.
"""
import pytest
from decimal import Decimal

from engine.strategy.execution_context import (
    ExecutionContext,
    OrderResult,
    PositionInfo,
    AccountInfo
)
from engine.strategy.context import StrategyContext


class TestOrderResult:
    """Test OrderResult dataclass"""
   
    def test_default_values(self):
        """Default OrderResult values"""
        result = OrderResult(order_id="123", status="ACCEPTED")
        assert result.order_id == "123"
        assert result.status == "ACCEPTED"
        assert result.message == ""
        assert result.fill_price is None
        assert result.fill_quantity is None
        assert result.commission is None
        assert result.slippage is None
   
    def test_filled_result(self):
        """Filled order result"""
        result = OrderResult(
            order_id="123",
            status="FILLED",
            message="Order filled",
            fill_price=Decimal("118500"),
            fill_quantity=Decimal("1"),
            commission=Decimal("0.50"),
            slippage=Decimal("25")
        )
        assert result.status == "FILLED"
        assert result.fill_price == Decimal("118500")
        assert result.fill_quantity == Decimal("1")
        assert result.commission == Decimal("0.50")
        assert result.slippage == Decimal("25")
   
    def test_rejected_result(self):
        """Rejected order result"""
        result = OrderResult(
            order_id="",
            status="REJECTED",
            message="Insufficient funds"
        )
        assert result.status == "REJECTED"
        assert "Insufficient" in result.message


class TestPositionInfo:
    """Test PositionInfo dataclass"""
   
    def test_long_position(self):
        """Long position"""
        pos = PositionInfo(
            symbol="WDO",
            quantity=Decimal("10"),
            avg_price=Decimal("118000"),
            current_price=Decimal("118500"),
            unrealized_pnl=Decimal("5000"),
            realized_pnl=Decimal("0"),
            market_value=Decimal("1185000"),
            side="LONG"
        )
        assert pos.symbol == "WDO"
        assert pos.quantity == Decimal("10")
        assert pos.side == "LONG"
        assert pos.unrealized_pnl == Decimal("5000")
   
    def test_short_position(self):
        """Short position"""
        pos = PositionInfo(
            symbol="WDO",
            quantity=Decimal("-5"),
            avg_price=Decimal("119000"),
            current_price=Decimal("118500"),
            unrealized_pnl=Decimal("2500"),
            realized_pnl=Decimal("0"),
            market_value=Decimal("592500"),
            side="SHORT"
        )
        assert pos.quantity == Decimal("-5")
        assert pos.side == "SHORT"
   
    def test_flat_position(self):
        """Flat position (zero quantity)"""
        pos = PositionInfo(
            symbol="WDO",
            quantity=Decimal("0"),
            avg_price=Decimal("0"),
            current_price=Decimal("118500"),
            unrealized_pnl=Decimal("0"),
            realized_pnl=Decimal("0"),
            market_value=Decimal("0"),
            side="FLAT"
        )
        assert pos.quantity == Decimal("0")


class TestAccountInfo:
    """Test AccountInfo dataclass"""
   
    def test_account_info(self):
        """Account information"""
        info = AccountInfo(
            cash=Decimal("100000"),
            buying_power=Decimal("100000"),
            total_equity=Decimal("105000"),
            total_exposure=Decimal("50000"),
            available_margin=Decimal("50000"),
            used_margin=Decimal("50000"),
            daily_pnl=Decimal("2000"),
            daily_pnl_percent=Decimal("1.94"),
            total_pnl=Decimal("5000"),
            total_pnl_percent=Decimal("5.00")
        )
        assert info.cash == Decimal("100000")
        assert info.total_equity == Decimal("105000")
        assert info.total_pnl == Decimal("5000")
        assert info.total_pnl_percent == Decimal("5.00")


class TestExecutionContextOrderSubmission:
    """Test ExecutionContext order submission"""
   
    @pytest.fixture
    def exec_context(self):
        """Create execution context with mocks"""
        # Mock execution engine
        class MockEngine:
            def market_buy(self, symbol, quantity, client_order_id=None):
                class Order:
                    id = "MO123"
                    status = type('obj', (object,), {'value': 'ACCEPTED'})
                return Order()
            
            def market_sell(self, symbol, quantity, client_order_id=None):
                class Order:
                    id = "MO124"
                    status = type('obj', (object,), {'value': 'ACCEPTED'})
                return Order()
            
            def limit_buy(self, symbol, quantity, price, client_order_id=None):
                class Order:
                    id = "LO123"
                    status = type('obj', (object,), {'value': 'ACCEPTED'})
                return Order()
            
            def limit_sell(self, symbol, quantity, price, client_order_id=None):
                class Order:
                    id = "LO124"
                    status = type('obj', (object,), {'value': 'ACCEPTED'})
                return Order()

            def submit_order(self, order):
                # Update order status to ACCEPTED (simulate broker acceptance)
                order.status = type('obj', (object,), {'value': 'ACCEPTED'})
                return True
       
        # Mock portfolio
        class MockPortfolio:
            cash = Decimal("100000")
            total_equity = Decimal("100000")
           
            def get_position(self, symbol):
                return None
       
        # Mock risk engine
        class MockRiskEngine:
            def validate(self, order, portfolio):
                from engine.risk.rules import RiskCheckResult, RiskLevel
                return RiskCheckResult(
                    rule_name="mock",
                    passed=True,
                    level=RiskLevel.INFO,
                    message="Mock passed"
                )
       
        # Create context
        strategy_context = StrategyContext.create(symbols=["WDO"])
       
        return ExecutionContext(
            execution_engine=MockEngine(),
            portfolio=MockPortfolio(),
            risk_engine=MockRiskEngine(),
            strategy_context=strategy_context
        )
   
    def test_submit_market_buy(self, exec_context):
        """Submit market buy order"""
        result = exec_context.submit_order(
            symbol="WDO",
            side="BUY",
            quantity=Decimal("1"),
            order_type="MARKET"
        )
        assert result.status == "ACCEPTED"
        assert result.order_id != ""
   
    def test_submit_market_sell(self, exec_context):
        """Submit market sell order"""
        result = exec_context.submit_order(
            symbol="WDO",
            side="SELL",
            quantity=Decimal("1"),
            order_type="MARKET"
        )
        assert result.status == "ACCEPTED"
        assert result.order_id != ""
   
    def test_submit_limit_buy(self, exec_context):
        """Submit limit buy order"""
        result = exec_context.submit_order(
            symbol="WDO",
            side="BUY",
            quantity=Decimal("1"),
            order_type="LIMIT",
            price=Decimal("118500")
        )
        assert result.status == "ACCEPTED"
        assert result.order_id != ""
   
    def test_submit_limit_sell(self, exec_context):
        """Submit limit sell order"""
        result = exec_context.submit_order(
            symbol="WDO",
            side="SELL",
            quantity=Decimal("1"),
            order_type="LIMIT",
            price=Decimal("118500")
        )
        assert result.status == "ACCEPTED"
        assert result.order_id != ""
   
    def test_submit_invalid_side(self, exec_context):
        """Submit with invalid side"""
        result = exec_context.submit_order(
            symbol="WDO",
            side="INVALID",
            quantity=Decimal("1")
        )
        assert result.status == "REJECTED"
        assert "Invalid side" in result.message
   
    def test_submit_zero_quantity(self, exec_context):
        """Submit with zero quantity"""
        result = exec_context.submit_order(
            symbol="WDO",
            side="BUY",
            quantity=Decimal("0")
        )
        assert result.status == "REJECTED"
        assert "Invalid quantity" in result.message
   
    def test_submit_negative_quantity(self, exec_context):
        """Submit with negative quantity"""
        result = exec_context.submit_order(
            symbol="WDO",
            side="BUY",
            quantity=Decimal("-1")
        )
        assert result.status == "REJECTED"
        assert "Invalid quantity" in result.message
   
    def test_submit_invalid_order_type(self, exec_context):
        """Submit with invalid order type"""
        result = exec_context.submit_order(
            symbol="WDO",
            side="BUY",
            quantity=Decimal("1"),
            order_type="INVALID"
        )
        assert result.status == "REJECTED"
        assert "Invalid order type" in result.message
   
    def test_submit_limit_without_price(self, exec_context):
        """Submit limit order without price"""
        result = exec_context.submit_order(
            symbol="WDO",
            side="BUY",
            quantity=Decimal("1"),
            order_type="LIMIT"
        )
        assert result.status == "REJECTED"
        assert "limit_price" in result.message.lower()
   
    def test_buy_helper(self, exec_context):
        """Buy helper method"""
        result = exec_context.buy("WDO", Decimal("1"))
        assert result.status == "ACCEPTED"
   
    def test_sell_helper(self, exec_context):
        """Sell helper method"""
        result = exec_context.sell("WDO", Decimal("1"))
        assert result.status == "ACCEPTED"
   
    def test_close_position_no_position(self, exec_context):
        """Close position when no position exists"""
        result = exec_context.close_position("WDO")
        assert result.status == "REJECTED"
        assert "No open position" in result.message


class TestExecutionContextQueries:
    """Test ExecutionContext queries"""
   
    @pytest.fixture
    def exec_context_with_position(self):
        """Create execution context with position"""
        class MockEngine:
            pass
       
        class MockPosition:
            quantity = Decimal("10")
            avg_price = Decimal("118000")
       
        class MockPortfolio:
            cash = Decimal("100000")
            total_equity = Decimal("105000")
           
            def get_position(self, symbol):
                if symbol == "WDO":
                    return MockPosition()
                return None
       
        class MockRiskEngine:
            pass
       
        strategy_context = StrategyContext.create(symbols=["WDO"])
        ctx = ExecutionContext(
            execution_engine=MockEngine(),
            portfolio=MockPortfolio(),
            risk_engine=MockRiskEngine(),
            strategy_context=strategy_context
        )
       
        # Set current price
        ctx.update_bar("WDO", type('obj', (object,), {
            'open': Decimal("118400"),
            'high': Decimal("118600"),
            'low': Decimal("118300"),
            'close': Decimal("118500"),
            'volume': Decimal("1000"),
            'timestamp': None
        })())
       
        return ctx
   
    def test_get_position(self, exec_context_with_position):
        """Get position"""
        ctx = exec_context_with_position
        pos = ctx.get_position("WDO")
       
        assert pos is not None
        assert pos.symbol == "WDO"
        assert pos.quantity == Decimal("10")
        assert pos.side == "LONG"
   
    def test_get_position_none(self, exec_context_with_position):
        """Get non-existent position"""
        ctx = exec_context_with_position
        pos = ctx.get_position("WIN")
        assert pos is None
   
    def test_has_position_true(self, exec_context_with_position):
        """Has position returns True"""
        ctx = exec_context_with_position
        assert ctx.has_position("WDO") is True
   
    def test_has_position_false(self, exec_context_with_position):
        """Has position returns False"""
        ctx = exec_context_with_position
        assert ctx.has_position("WIN") is False
   
    def test_get_account_info(self, exec_context_with_position):
        """Get account information"""
        ctx = exec_context_with_position
        info = ctx.get_account_info()
       
        assert info.cash == Decimal("100000")
        assert info.total_equity == Decimal("105000")
   
    def test_get_cash(self, exec_context_with_position):
        """Get cash balance"""
        ctx = exec_context_with_position
        cash = ctx.get_cash()
        assert cash == Decimal("100000")
   
    def test_get_current_price(self, exec_context_with_position):
        """Get current price"""
        ctx = exec_context_with_position
        price = ctx.get_current_price("WDO")
        assert price == Decimal("118500")
   
    def test_update_bar(self, exec_context_with_position):
        """Update bar data"""
        ctx = exec_context_with_position
        ctx.update_bar("WDO", type('obj', (object,), {
            'close': Decimal("119000")
        })())
       
        price = ctx.get_current_price("WDO")
        assert price == Decimal("119000")


__all__ = [
    'TestOrderResult',
    'TestPositionInfo',
    'TestAccountInfo',
    'TestExecutionContextOrderSubmission',
    'TestExecutionContextQueries'
]