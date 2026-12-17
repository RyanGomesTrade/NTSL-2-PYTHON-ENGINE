"""
The South Krenak NTSL Engine - Phase 5: Strategy Runtime

Professional strategy execution framework integrating:
- Market Data Feed
- Technical Indicators
- Signal Generation
- Order Execution
- Portfolio Management
- Risk Controls
- Performance Statistics
- Event-Driven Scheduler

Architecture inspired by:
- QuantConnect LEAN (Security + Algorithm)
- NautilusTrader (Actor + Event Bus)
- Backtrader (Strategy + Indicator)
- Zipline (TradingAlgorithm)

Status: Phase 5 - Strategy Runtime
Date: 2026-07-20
"""

from .exceptions import (
    StrategyError,
    InitializationError,
    DataError,
    ExecutionError,
    IndicatorError,
    SignalError,
    SchedulerError,
    StateError
)

from .events import (
    StrategyEvent,
    MarketDataEvent,
    SignalEvent,
    OrderEvent,
    FillEvent,
    RiskEvent,
    PerformanceEvent,
    EventType
)

from .state import (
    StrategyState,
    BarState,
    PositionState,
    PerformanceState
)

from .context import (
    StrategyContext,
    DataConfig,
    RiskConfig,
    ExecutionConfig
)

from .indicators import (
    Indicator,
    SMA,
    EMA,
    ATR,
    RSI,
    MACD,
    BollingerBands,
    IndicatorFactory,
    IndicatorRegistry
)

from .signals import (
    Signal,
    SignalType,
    SignalStrength,
    SignalGenerator,
    CrossoverSignal,
    ThresholdSignal,
    CompositeSignal
)

from .scheduler import (
    Scheduler,
    Schedule,
    TimeUnit,
    ScheduleType
)

from .strategy import (
    Strategy,
    StrategyMetadata,
    StrategyParameters
)

from .runtime import (
    StrategyRuntime,
    RuntimeConfig,
    RuntimePhase
)

from .registry import (
    StrategyRegistry,
    StrategyMetadata,
    strategy
)

from .lifecycle import (
    StrategyLifecycle,
    LifecyclePhase
)

__all__ = [
    # Exceptions
    'StrategyError',
    'InitializationError',
    'DataError',
    'ExecutionError',
    'IndicatorError',
    'SignalError',
    'SchedulerError',
    'StateError',
    
    # Events
    'StrategyEvent',
    'MarketDataEvent',
    'SignalEvent',
    'OrderEvent',
    'FillEvent',
    'RiskEvent',
    'PerformanceEvent',
    'EventType',
    
    # State
    'StrategyState',
    'BarState',
    'PositionState',
    'PerformanceState',
    
    # Context
    'StrategyContext',
    'DataConfig',
    'RiskConfig',
    'ExecutionConfig',
    
    # Indicators
    'Indicator',
    'SMA',
    'EMA',
    'ATR',
    'RSI',
    'MACD',
    'BollingerBands',
    'IndicatorFactory',
    'IndicatorRegistry',
    
    # Signals
    'Signal',
    'SignalType',
    'SignalStrength',
    'SignalGenerator',
    'CrossoverSignal',
    'ThresholdSignal',
    'CompositeSignal',
    
    # Scheduler
    'Scheduler',
    'Schedule',
    'TimeUnit',
    'ScheduleType',
    
    # Strategy
    'Strategy',
    'StrategyMetadata',
    'StrategyParameters',
    
    # Runtime
    'StrategyRuntime',
    'RuntimeConfig',
    'RuntimeMode',
    
    # Registry
    'StrategyRegistry',
    'StrategyMetadata',
    'strategy',
    
    # Lifecycle
    'StrategyLifecycle',
    'LifecyclePhase',
]

__version__ = '5.0.0'
__author__ = 'The South Krenak NTSL Engine'