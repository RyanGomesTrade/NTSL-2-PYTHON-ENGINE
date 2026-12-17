"""
Statistics Engine - Performance Tracking and Analytics

Exported components:
- TradeType: Enum for long/short
- Trade: Completed trade record
- TradeStats: Aggregate statistics
- SessionStats: Period statistics
- StatisticsEngine: Main engine (also exposes the pure, engine-agnostic
  StatisticsEngine.compute() pipeline - see models.py)
- TradeResult/EquityPoint/EquityCurve/StatisticsInput/StatisticsResult:
  the canonical, engine-agnostic pipeline models
- build_equity_curve: the sole source of the capital curve
"""

from .engine import (
    TradeType,
    Trade,
    TradeStats,
    SessionStats,
    StatisticsEngine
)
from .models import (
    EquityCurve,
    EquityPoint,
    StatisticsInput,
    StatisticsResult,
    TradeResult,
)
from .equity_curve import build_equity_curve

__all__ = [
    'TradeType',
    'Trade',
    'TradeStats',
    'SessionStats',
    'StatisticsEngine',
    'TradeResult',
    'EquityPoint',
    'EquityCurve',
    'StatisticsInput',
    'StatisticsResult',
    'build_equity_curve',
]