"""
The South Krenak NTSL Engine - Execution Engine Package

Professional-grade order execution simulator for backtesting.
Simulates real broker behavior with candle-by-candle processing.
"""

from .orders import Order, OrderType, OrderSide, OrderStatus, TimeInForce, market_buy, market_sell, limit_buy, limit_sell, stop_buy, stop_sell, stop_limit_buy, stop_limit_sell
from .advanced_orders import (
    OrderState, StopLossOrder, TakeProfitOrder, TrailingStopOrder,
    OCOOrder, BracketOrder, OrderBundle
)
from .fills import Fill
from .position import Position
from .portfolio import Portfolio
from .broker import Broker
from .execution_engine import ExecutionEngine, ExecutionConfig
from .events import MarketEvent, OrderEvent, FillEvent, PositionEvent, PortfolioEvent, ErrorEvent, EventType
from .slippage import SlippageModelType, create_slippage_model, NoSlippage, FixedSlippage, PercentageSlippage
from .commission import CommissionModelType, create_commission_model, NoCommission, FixedCommission, PercentageCommission
from .models import Candle, CandleTimeframe, ExecutionReport, TradeStats

__all__ = [
    # Orders
    "Order",
    "OrderType",
    "OrderSide",
    "OrderStatus",
    "TimeInForce",
    # Fills
    "Fill",
    # Position
    "Position",
    # Portfolio
    "Portfolio",
    # Broker
    "Broker",
    # Execution Engine
    "ExecutionEngine",
    "ExecutionConfig",
    # Events
    "MarketEvent",
    "OrderEvent",
    "FillEvent",
    "PositionEvent",
    "PortfolioEvent",
    "ErrorEvent",
    "EventType",
    # Slippage
    "SlippageModelType",
    "create_slippage_model",
    "NoSlippage",
    "FixedSlippage",
    "PercentageSlippage",
    # Commission
    "CommissionModelType",
    "create_commission_model",
    "NoCommission",
    "FixedCommission",
    "PercentageCommission",
    # Models
    "Candle",
    "CandleTimeframe",
    "ExecutionReport",
    "TradeStats",
    # Helpers (from orders.py)
    "market_buy",
    "market_sell",
    "limit_buy",
    "limit_sell",
    "stop_buy",
    "stop_sell",
    "stop_limit_buy",
    "stop_limit_sell",
    # Advanced Orders
    "OrderState",
    "StopLossOrder",
    "TakeProfitOrder",
    "TrailingStopOrder",
    "OCOOrder",
    "BracketOrder",
    "OrderBundle",
]