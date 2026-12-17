"""
Strategy Runtime Exceptions

Custom exceptions for strategy execution errors.
Provides clear error categorization for debugging and error handling.
"""
from typing import Optional, Dict, Any


class StrategyError(Exception):
    """Base exception for all strategy-related errors"""
    
    def __init__(
        self,
        message: str,
        strategy_name: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None
    ):
        self.message = message
        self.strategy_name = strategy_name
        self.context = context or {}
        super().__init__(self._format_message())
    
    def _format_message(self) -> str:
        msg = self.message
        if self.strategy_name:
            msg = f"[{self.strategy_name}] {msg}"
        if self.context:
            ctx_str = ", ".join(f"{k}={v}" for k, v in self.context.items())
            msg = f"{msg} ({ctx_str})"
        return msg


class InitializationError(StrategyError):
    """Raised when strategy initialization fails"""
    pass


class LifecycleError(StrategyError):
    """Raised when strategy lifecycle error occurs"""
    pass


class DataError(StrategyError):
    """Raised when data error occurs"""
    pass


class ExecutionError(StrategyError):
    """Raised when order execution fails"""
    pass


class IndicatorError(StrategyError):
    """Raised when indicator calculations fail"""
    pass


class SignalError(StrategyError):
    """Raised when signal generation fails"""
    pass


class SchedulerError(StrategyError):
    """Raised when scheduling operations fail"""
    pass


class StateError(StrategyError):
    """Raised when state management operations fail"""
    pass


__all__ = [
    'StrategyError',
    'InitializationError',
    'LifecycleError',
    'DataError',
    'ExecutionError',
    'IndicatorError',
    'SignalError',
    'SchedulerError',
    'StateError'
]