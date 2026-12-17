"""
Execution Context for Strategies

The ExecutionContext provides strategies with access to:
- Order submission (market, limit, stop)
- Position management (query, close)
- Portfolio state (cash, exposure, P&L)
- Risk limits (pre-trade validation)
- Market data (current bar, history)
- Account info (buying power, margin)

This is the primary interface between strategy and execution engine.
"""
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Optional, Dict, Any, List, TYPE_CHECKING

if TYPE_CHECKING:
    from ..execution import ExecutionEngine, Portfolio, RiskEngine
    from .context import StrategyContext


@dataclass
class OrderResult:
    """Result of order submission"""
    order_id: str
    status: str  # SUBMITTED, ACCEPTED, REJECTED, FILLED, CANCELLED
    message: str = ""
    fill_price: Optional[Decimal] = None
    fill_quantity: Optional[Decimal] = None
    commission: Optional[Decimal] = None
    slippage: Optional[Decimal] = None


@dataclass
class PositionInfo:
    """Position information"""
    symbol: str
    quantity: Decimal
    avg_price: Decimal
    current_price: Decimal
    unrealized_pnl: Decimal
    realized_pnl: Decimal
    market_value: Decimal
    side: str  # LONG, SHORT, FLAT


@dataclass
class AccountInfo:
    """Account information"""
    cash: Decimal
    buying_power: Decimal
    total_equity: Decimal
    total_exposure: Decimal
    available_margin: Decimal
    used_margin: Decimal
    daily_pnl: Decimal
    daily_pnl_percent: Decimal
    total_pnl: Decimal
    total_pnl_percent: Decimal


class ExecutionContext:
    """
    Execution context for strategies.
    
    Provides clean interface for order submission, position management,
    and account queries. All interactions with the execution engine
    go through this context.
    
    Example:
        class MyStrategy(Strategy):
            def on_bar(self, bar):
                # Submit order
                result = self.ctx.submit_order(
                    symbol=bar.symbol,
                    side="BUY",
                    quantity=Decimal("1"),
                    order_type="MARKET"
                )
                
                if result.status == "ACCEPTED":
                    self.log(f"Order accepted: {result.order_id}")
                
                # Query position
                pos = self.ctx.get_position(bar.symbol)
                if pos and pos.quantity > Decimal("0"):
                    self.log(f"Long {pos.quantity} @ {pos.avg_price}")
                
                # Query account
                account = self.ctx.get_account_info()
                self.log(f"Cash: {account.cash}, Exposure: {account.total_exposure}")
    """
    
    def __init__(
        self,
        execution_engine: Any,
        portfolio: Any,
        risk_engine: Any,
        strategy_context: Any
    ):
        """
        Initialize execution context.
        
        Args:
            execution_engine: Phase 4 ExecutionEngine
            portfolio: Phase 4 Portfolio
            risk_engine: Phase 4 RiskEngine (or wrapper)
            strategy_context: StrategyContext with config
        """
        self._engine = execution_engine
        self._portfolio = portfolio
        self._risk_engine = risk_engine
        self._strategy_context = strategy_context
        
        self._last_bar: Dict[str, Any] = {}
        self._pending_orders: Dict[str, OrderResult] = {}
    
    # ========================================================================
    # ORDER SUBMISSION
    # ========================================================================
    
    def buy(
        self,
        symbol: str,
        quantity: Decimal,
        price: Optional[Decimal] = None,
        **kwargs: Any
    ) -> OrderResult:
        """
        Submit a buy order (convenience wrapper around ``submit_order``).

        Args:
            symbol: Symbol to buy.
            quantity: Order quantity.
            price: Limit price (None for market order).
            **kwargs: Additional order parameters.

        Returns:
            OrderResult with status and fill details.
        """
        order_type = "LIMIT" if price is not None else "MARKET"
        return self.submit_order(
            symbol=symbol,
            side="BUY",
            quantity=quantity,
            order_type=order_type,
            price=price,
            **kwargs
        )
    
    def sell(
        self,
        symbol: str,
        quantity: Decimal,
        price: Optional[Decimal] = None,
        **kwargs: Any
    ) -> OrderResult:
        """
        Submit a sell order (convenience wrapper around ``submit_order``).

        Args:
            symbol: Symbol to sell.
            quantity: Order quantity.
            price: Limit price (None for market order).
            **kwargs: Additional order parameters.

        Returns:
            OrderResult with status and fill details.
        """
        order_type = "LIMIT" if price is not None else "MARKET"
        return self.submit_order(
            symbol=symbol,
            side="SELL",
            quantity=quantity,
            order_type=order_type,
            price=price,
            **kwargs
        )
    
    def close_position(self, symbol: str) -> OrderResult:
        """
        Close any open position for the given symbol.

        Args:
            symbol: Symbol to close.

        Returns:
            OrderResult with status and fill details.
        """
        pos_info = self.get_position(symbol)
        if pos_info is None or pos_info.quantity == Decimal("0"):
            return OrderResult(order_id="", status="CANCELLED", message="No position to close")
        side = "SELL" if pos_info.side.upper() == "LONG" else "BUY"
        return self.submit_order(
            symbol=symbol,
            side=side,
            quantity=pos_info.quantity,
            order_type="MARKET"
        )
    
    def submit_order(
        self,
        symbol: str,
        side: str,
        quantity: Decimal,
        order_type: str = "MARKET",
        price: Optional[Decimal] = None,
        stop_price: Optional[Decimal] = None,
        time_in_force: str = "DAY",
        client_order_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> OrderResult:
        """
        Submit an order.
        
        Args:
            symbol: Symbol to trade
            side: BUY or SELL
            quantity: Order quantity
            order_type: MARKET, LIMIT, STOP, STOP_LIMIT
            price: Limit price (for LIMIT/STOP_LIMIT)
            stop_price: Stop price (for STOP/STOP_LIMIT)
            time_in_force: DAY, GTC, IOC, FOK
            client_order_id: Optional client order ID
            metadata: Optional metadata
        
        Returns:
            OrderResult with status and details
        
        Example:
            result = ctx.submit_order(
                symbol="WDO",
                side="BUY",
                quantity=Decimal("1"),
                order_type="MARKET"
            )
        """
        # Validate side
        if side.upper() not in ["BUY", "SELL"]:
            return OrderResult(
                order_id="",
                status="REJECTED",
                message=f"Invalid side: {side}. Must be BUY or SELL"
            )
        
        # Validate quantity
        if quantity <= Decimal("0"):
            return OrderResult(
                order_id="",
                status="REJECTED",
                message=f"Invalid quantity: {quantity}. Must be > 0"
            )
        
        # Validate order type
        if order_type.lower() not in ["market", "limit", "stop", "stop_limit"]:
            return OrderResult(
                order_id="",
                status="REJECTED",
                message=f"Invalid order type: {order_type}"
            )
        
        # Risk validation
        if self._risk_engine:
            try:
                from ..execution.orders import Order, OrderSide, OrderType
                
                # Create an Order object for risk validation
                risk_order = Order(
                    symbol=symbol,
                    side=OrderSide(side.lower()),
                    order_type=OrderType(order_type.lower()),
                    quantity=quantity,
                    limit_price=price,
                    stop_price=stop_price,
                )
                
                # Get portfolio from execution engine or context
                portfolio = self._portfolio
                if hasattr(self._engine, 'portfolio') and self._engine.portfolio:
                    portfolio = self._engine.portfolio
                
                if portfolio:
                    result = self._risk_engine.validate(risk_order, portfolio)
                    if not result.passed:
                        return OrderResult(
                            order_id="",
                            status="REJECTED",
                            message=f"Risk rejected: {result.message}"
                        )
            except Exception as e:
                return OrderResult(
                    order_id="",
                    status="REJECTED",
                    message=f"Risk validation failed: {str(e)}"
                )
        
        # Create order via execution engine
        try:
            from ..execution.orders import (
                market_buy, market_sell, limit_buy, limit_sell,
                stop_buy, stop_sell, stop_limit_buy, stop_limit_sell,
            )
            if order_type.upper() == "MARKET":
                if side.upper() == "BUY":
                    order = market_buy(
                        symbol=symbol,
                        quantity=quantity,
                    )
                else:
                    order = market_sell(
                        symbol=symbol,
                        quantity=quantity,
                    )
            elif order_type.upper() == "LIMIT":
                if price is None:
                    return OrderResult(
                        order_id="",
                        status="REJECTED",
                        message="LIMIT order requires price"
                    )
                if side.upper() == "BUY":
                    order = limit_buy(
                        symbol=symbol,
                        quantity=quantity,
                        limit_price=price,
                    )
                else:
                    order = limit_sell(
                        symbol=symbol,
                        quantity=quantity,
                        limit_price=price,
                    )
            else:
                # STOP or STOP_LIMIT - use advanced orders
                if side.upper() == "BUY":
                    order = stop_buy(
                        symbol=symbol,
                        quantity=quantity,
                        stop_price=stop_price or price,
                    )
                else:
                    order = stop_sell(
                        symbol=symbol,
                        quantity=quantity,
                        stop_price=stop_price or price,
                    )
            
            # Submit order to execution engine
            success = self._engine.submit_order(order)
            
            # Store pending order
            result = OrderResult(
                order_id=order.id,
                status=order.status.value,
                message="Order submitted"
            )
            self._pending_orders[order.id] = result
            
            return result
            
        except Exception as e:
            return OrderResult(
                order_id="",
                status="REJECTED",
                message=f"Order submission failed: {str(e)}"
            )
    
    def buy(
        self,
        symbol: str,
        quantity: Decimal,
        price: Optional[Decimal] = None,
        order_type: str = "MARKET",
        **kwargs
    ) -> OrderResult:
        """
        Submit BUY order.
        
        Args:
            symbol: Symbol to buy
            quantity: Order quantity
            price: Limit price (for LIMIT orders)
            order_type: MARKET or LIMIT
            **kwargs: Additional order parameters
        
        Returns:
            OrderResult
        
        Example:
            ctx.buy("WDO", Decimal("1"))  # Market buy
            ctx.buy("WDO", Decimal("1"), price=Decimal("118500"), order_type="LIMIT")
        """
        return self.submit_order(
            symbol=symbol,
            side="BUY",
            quantity=quantity,
            order_type=order_type,
            price=price,
            **kwargs
        )
    
    def sell(
        self,
        symbol: str,
        quantity: Decimal,
        price: Optional[Decimal] = None,
        order_type: str = "MARKET",
        **kwargs
    ) -> OrderResult:
        """
        Submit SELL order.
        
        Args:
            symbol: Symbol to sell
            quantity: Order quantity
            price: Limit price (for LIMIT orders)
            order_type: MARKET or LIMIT
            **kwargs: Additional order parameters
        
        Returns:
            OrderResult
        """
        return self.submit_order(
            symbol=symbol,
            side="SELL",
            quantity=quantity,
            order_type=order_type,
            price=price,
            **kwargs
        )
    
    def close_position(
        self,
        symbol: str,
        order_type: str = "MARKET"
    ) -> OrderResult:
        """
        Close current position in symbol.
        
        Args:
            symbol: Symbol to close
            order_type: MARKET or LIMIT
        
        Returns:
            OrderResult
        """
        position = self.get_position(symbol)
        
        if not position or position.quantity == Decimal("0"):
            return OrderResult(
                order_id="",
                status="REJECTED",
                message="No open position to close"
            )
        
        # Opposite side to close
        if position.quantity > Decimal("0"):
            return self.sell(symbol, abs(position.quantity), order_type=order_type)
        else:
            return self.buy(symbol, abs(position.quantity), order_type=order_type)
    
    def cancel_order(self, order_id: str) -> bool:
        """
        Cancel an order.
        
        Args:
            order_id: Order ID to cancel
        
        Returns:
            True if cancelled, False otherwise
        """
        try:
            self._engine.cancel_order(order_id)
            return True
        except Exception:
            return False
    
    def cancel_all_orders(self, symbol: Optional[str] = None) -> int:
        """
        Cancel all pending orders.
        
        Args:
            symbol: Optional symbol filter (cancel all if None)
        
        Returns:
            Number of orders cancelled
        """
        cancelled = 0
        # Get all pending orders for symbol
        for order_id, result in list(self._pending_orders.items()):
            if result.status in ["SUBMITTED", "ACCEPTED"]:
                if symbol is None or self._get_order_symbol(order_id) == symbol:
                    if self.cancel_order(order_id):
                        cancelled += 1
        return cancelled
    
    # ========================================================================
    # POSITION QUERIES
    # ========================================================================
    
    def get_position(self, symbol: str) -> Optional[PositionInfo]:
        """
        Get current position for symbol.
        
        Args:
            symbol: Symbol to query
        
        Returns:
            PositionInfo or None if no position
        """
        if not self._portfolio:
            return None
        
        try:
            pos = self._portfolio.get_position(symbol)
            if not pos or pos.quantity == Decimal("0"):
                return None
            
            # Get current price
            current_price = self._last_bar.get(symbol, {}).get('close', Decimal("0"))
            
            # Calculate unrealized P&L
            if pos.quantity > Decimal("0"):
                # Long position
                unrealized_pnl = (current_price - pos.avg_price) * pos.quantity
            else:
                # Short position
                unrealized_pnl = (pos.avg_price - current_price) * abs(pos.quantity)
            
            return PositionInfo(
                symbol=symbol,
                quantity=pos.quantity,
                avg_price=pos.avg_price,
                current_price=current_price,
                unrealized_pnl=unrealized_pnl,
                realized_pnl=pos.realized_pnl if hasattr(pos, 'realized_pnl') else Decimal("0"),
                market_value=abs(pos.quantity) * current_price,
                side="LONG" if pos.quantity > Decimal("0") else "SHORT"
            )
        except Exception:
            return None
    
    def get_all_positions(self) -> List[PositionInfo]:
        """
        Get all open positions.
        
        Returns:
            List of PositionInfo
        """
        if not self._portfolio:
            return []
        
        positions = []
        for symbol in self._portfolio.get_all_symbols() if hasattr(self._portfolio, 'get_all_symbols') else []:
            pos = self.get_position(symbol)
            if pos:
                positions.append(pos)
        
        return positions
    
    def has_position(self, symbol: str) -> bool:
        """
        Check if strategy has a position in symbol.
        
        Args:
            symbol: Symbol to check
        
        Returns:
            True if position exists and is non-zero
        """
        pos = self.get_position(symbol)
        return pos is not None and pos.quantity != Decimal("0")
    
    def get_total_exposure(self) -> Decimal:
        """
        Get total market exposure (sum of all position values).
        
        Returns:
            Total exposure in currency
        """
        if not self._portfolio:
            return Decimal("0")
        
        positions = self.get_all_positions()
        return sum(pos.market_value for pos in positions)
    
    # ========================================================================
    # ACCOUNT QUERIES
    # ========================================================================
    
    def get_account_info(self) -> AccountInfo:
        """
        Get account information.
        
        Returns:
            AccountInfo with cash, buying power, exposure, P&L
        """
        if not self._portfolio:
            return AccountInfo(
                cash=Decimal("0"),
                buying_power=Decimal("0"),
                total_equity=Decimal("0"),
                total_exposure=Decimal("0"),
                available_margin=Decimal("0"),
                used_margin=Decimal("0"),
                daily_pnl=Decimal("0"),
                daily_pnl_percent=Decimal("0"),
                total_pnl=Decimal("0"),
                total_pnl_percent=Decimal("0")
            )
        
        # Get portfolio state
        cash = self._portfolio.cash if hasattr(self._portfolio, 'cash') else Decimal("0")
        total_equity = self._portfolio.total_equity if hasattr(self._portfolio, 'total_equity') else cash
        
        # Calculate exposure
        exposure = self.get_total_exposure()
        
        # Calculate P&L
        initial_capital = self._strategy_context.initial_capital
        total_pnl = total_equity - initial_capital
        total_pnl_pct = (total_pnl / initial_capital * Decimal("100")) if initial_capital > Decimal("0") else Decimal("0")
        
        return AccountInfo(
            cash=cash,
            buying_power=cash,  # Simplified
            total_equity=total_equity,
            total_exposure=exposure,
            available_margin=cash,  # Simplified
            used_margin=exposure,  # Simplified
            daily_pnl=Decimal("0"),  # Would need daily tracking
            daily_pnl_percent=Decimal("0"),
            total_pnl=total_pnl,
            total_pnl_percent=total_pnl_pct
        )
    
    def get_cash(self) -> Decimal:
        """Get current cash balance"""
        if self._portfolio:
            return self._portfolio.cash if hasattr(self._portfolio, 'cash') else Decimal("0")
        return Decimal("0")
    
    def get_buying_power(self) -> Decimal:
        """Get available buying power"""
        # Simplified: cash minus exposure
        account = self.get_account_info()
        return account.cash - account.total_exposure
    
    # ========================================================================
    # MARKET DATA
    # ========================================================================
    
    def update_bar(self, symbol: str, bar: Any):
        """
        Update current bar for symbol.
        
        Called by runtime before on_bar().
        
        Args:
            symbol: Symbol
            bar: Bar data with OHLCV
        """
        self._last_bar[symbol] = {
            'open': getattr(bar, 'open', Decimal("0")),
            'high': getattr(bar, 'high', Decimal("0")),
            'low': getattr(bar, 'low', Decimal("0")),
            'close': getattr(bar, 'close', Decimal("0")),
            'volume': getattr(bar, 'volume', Decimal("0")),
            'timestamp': getattr(bar, 'timestamp', datetime.now())
        }
    
    def get_current_price(self, symbol: str) -> Decimal:
        """
        Get current price for symbol.
        
        Args:
            symbol: Symbol to query
        
        Returns:
            Current price (last close)
        """
        return self._last_bar.get(symbol, {}).get('close', Decimal("0"))
    
    def get_last_bars(self, symbol: str, count: int = 10) -> List[Dict[str, Any]]:
        """
        Get last N bars for symbol.
        
                Args:
            symbol: Symbol to query
            count: Number of bars
        
        Returns:
            List of bar dictionaries
        """
        # This would need historical data access
        # For now, just return current bar
        if symbol in self._last_bar:
            return [self._last_bar[symbol]]
        return []
    
    # ========================================================================
    # INTERNAL
    # ========================================================================
    
    def _get_order_symbol(self, order_id: str) -> Optional[str]:
        """Get symbol for order (would need order tracking)"""
        # Simplified - would need full order tracking
        return None
    
    def on_fill(self, fill: Any):
        """
        Called when fill occurs.
        
        Updates pending orders.
        
        Args:
            fill: Fill data
        """
        order_id = getattr(fill, 'order_id', None)
        if order_id and order_id in self._pending_orders:
            result = self._pending_orders[order_id]
            result.status = "FILLED"
            result.fill_price = getattr(fill, 'price', None)
            result.fill_quantity = getattr(fill, 'quantity', None)
            result.commission = getattr(fill, 'commission', None)
            result.slippage = getattr(fill, 'slippage', None)


__all__ = [
    'ExecutionContext',
    'OrderResult',
    'PositionInfo',
    'AccountInfo'
]