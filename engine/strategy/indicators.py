"""
Technical Indicators

Professional-grade technical indicators for strategy development.
All indicators are immutable, type-safe, and warmup-aware.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import List, Optional, Dict, Any, Type
from collections import deque
import math

from .exceptions import IndicatorError


@dataclass(frozen=True)
class IndicatorResult:
    """Indicator calculation result"""
    name: str
    value: Decimal
    timestamp: datetime
    symbol: str = ""
    period: int = 0
    additional_values: Dict[str, Decimal] = field(default_factory=dict)
    
    @property
    def is_valid(self) -> bool:
        try:
            return not (self.value.is_nan() or self.value.is_infinite())
        except:
            return False


class Indicator(ABC):
    """Abstract base class for all indicators"""
    
    name: str = "BaseIndicator"
    warmup_bars: int = 0
    
    def __init__(self):
        self._buffer: deque = deque(maxlen=1000)
        self._last_value: Optional[Decimal] = None
        self._bar_count: int = 0
    
    @abstractmethod
    def calculate(self, values: List[Decimal]) -> Decimal:
        pass
    
    @property
    def is_ready(self) -> bool:
        return len(self._buffer) >= self.warmup_bars
    
    @property
    def last_value(self) -> Optional[Decimal]:
        return self._last_value
    
    @property
    def bar_count(self) -> int:
        return self._bar_count


class SMA(Indicator):
    """Simple Moving Average"""
    name = "SMA"
    
    def __init__(self, period: int = 20):
        if period < 1:
            raise IndicatorError("SMA period must be >= 1")
        self.period = period
        self.warmup_bars = period
        self._buffer = deque(maxlen=period)
        self._sum = Decimal("0")
        super().__init__()
    
    def update(self, value: Decimal, timestamp: datetime = None) -> IndicatorResult:
        self._bar_count += 1
        if len(self._buffer) == self.period:
            self._sum -= self._buffer[0]
        self._buffer.append(value)
        self._sum += value
        result_value = self._sum / Decimal(min(len(self._buffer), self.period))
        self._last_value = result_value
        return IndicatorResult(name=self.name, value=result_value, timestamp=timestamp or datetime.now(), period=self.period)
    
    def calculate(self, values: List[Decimal]) -> Decimal:
        return sum(values) / Decimal(len(values)) if values else Decimal("0")


class EMA(Indicator):
    """Exponential Moving Average"""
    name = "EMA"
    
    def __init__(self, period: int = 20):
        if period < 1:
            raise IndicatorError("EMA period must be >= 1")
        self.period = period
        self.warmup_bars = period
        self.multiplier = Decimal("2") / Decimal(period + 1)
        self._ema_value: Optional[Decimal] = None
        super().__init__()
    
    def update(self, value: Decimal, timestamp: datetime = None) -> IndicatorResult:
        self._bar_count += 1
        self._buffer.append(value)
        if self._ema_value is None:
            self._ema_value = value
        else:
            self._ema_value = self.multiplier * value + (Decimal("1") - self.multiplier) * self._ema_value
        self._last_value = self._ema_value
        return IndicatorResult(name=self.name, value=self._ema_value, timestamp=timestamp or datetime.now(), period=self.period)
    
    def calculate(self, values: List[Decimal]) -> Decimal:
        if not values:
            return Decimal("0")
        ema = values[0]
        for v in values[1:]:
            ema = self.multiplier * v + (Decimal("1") - self.multiplier) * ema
        return ema


class ATR(Indicator):
    """Average True Range"""
    name = "ATR"
    
    def __init__(self, period: int = 14):
        if period < 1:
            raise IndicatorError("ATR period must be >= 1")
        self.period = period
        self.warmup_bars = period + 1
        self._tr_values: deque = deque(maxlen=period)
        self._previous_close: Optional[Decimal] = None
        self._atr_value: Optional[Decimal] = None
        super().__init__()
    
    def update(self, high: Decimal, low: Decimal, close: Decimal, timestamp: datetime = None) -> IndicatorResult:
        self._bar_count += 1
        if self._previous_close is None:
            tr = high - low
        else:
            tr = max(high - low, abs(high - self._previous_close), abs(low - self._previous_close))
        self._previous_close = close
        self._tr_values.append(tr)
        if len(self._tr_values) == 1:
            self._atr_value = tr
        elif len(self._tr_values) < self.period:
            self._atr_value = sum(self._tr_values) / Decimal(len(self._tr_values))
        else:
            self._atr_value = (self._atr_value * (self.period - 1) + tr) / self.period
        self._last_value = self._atr_value
        return IndicatorResult(name=self.name, value=self._atr_value, timestamp=timestamp or datetime.now(), period=self.period, additional_values={'tr': tr})
    
    def calculate(self, values: List[Decimal]) -> Decimal:
        raise IndicatorError("ATR.update() must be called with high, low, close")


class RSI(Indicator):
    """Relative Strength Index"""
    name = "RSI"
    
    def __init__(self, period: int = 14):
        if period < 2:
            raise IndicatorError("RSI period must be >= 2")
        self.period = period
        self.warmup_bars = period + 1
        self._gains: deque = deque(maxlen=period)
        self._losses: deque = deque(maxlen=period)
        self._previous_price: Optional[Decimal] = None
        self._avg_gain: Optional[Decimal] = None
        self._avg_loss: Optional[Decimal] = None
        super().__init__()
    
    def update(self, price: Decimal, timestamp: datetime = None) -> IndicatorResult:
        self._bar_count += 1
        if self._previous_price is None:
            self._previous_price = price
            self._last_value = Decimal("50")
            return IndicatorResult(name=self.name, value=Decimal("50"), timestamp=timestamp or datetime.now(), period=self.period)
        change = price - self._previous_price
        self._previous_price = price
        self._gains.append(max(change, Decimal("0")))
        self._losses.append(abs(min(change, Decimal("0"))))
        if len(self._gains) < self.period:
            self._avg_gain = sum(self._gains) / Decimal(len(self._gains))
            self._avg_loss = sum(self._losses) / Decimal(len(self._losses))
        elif len(self._gains) == self.period:
            self._avg_gain = sum(self._gains) / Decimal(self.period)
            self._avg_loss = sum(self._losses) / Decimal(self.period)
        else:
            self._avg_gain = (self._avg_gain * (self.period - 1) + self._gains[-1]) / Decimal(self.period)
            self._avg_loss = (self._avg_loss * (self.period - 1) + self._losses[-1]) / Decimal(self.period)
        if self._avg_loss == Decimal("0"):
            rsi_value = Decimal("100")
        else:
            rs = self._avg_gain / self._avg_loss
            rsi_value = Decimal("100") - (Decimal("100") / (Decimal("1") + rs))
        self._last_value = rsi_value
        return IndicatorResult(name=self.name, value=rsi_value, timestamp=timestamp or datetime.now(), period=self.period, additional_values={'avg_gain': self._avg_gain, 'avg_loss': self._avg_loss})
    
    def calculate(self, values: List[Decimal]) -> Decimal:
        raise IndicatorError("RSI.update() must be called sequentially")


class MACD(Indicator):
    """Moving Average Convergence Divergence"""
    name = "MACD"
    
    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9):
        if fast >= slow:
            raise IndicatorError("Fast period must be < slow period")
        self.fast_period = fast
        self.slow_period = slow
        self.signal_period = signal
        self.warmup_bars = slow + signal
        self._fast_ema: Optional[Decimal] = None
        self._slow_ema: Optional[Decimal] = None
        self._signal_ema: Optional[Decimal] = None
        self._macd_values: deque = deque(maxlen=signal)
        self._fast_mult = Decimal("2") / Decimal(fast + 1)
        self._slow_mult = Decimal("2") / Decimal(slow + 1)
        self._signal_mult = Decimal("2") / Decimal(signal + 1)
        super().__init__()
    
    def update(self, price: Decimal, timestamp: datetime = None) -> IndicatorResult:
        self._bar_count += 1
        if self._fast_ema is None:
            self._fast_ema = price
        else:
            self._fast_ema = self._fast_mult * price + (Decimal("1") - self._fast_mult) * self._fast_ema
        if self._slow_ema is None:
            self._slow_ema = price
        else:
            self._slow_ema = self._slow_mult * price + (Decimal("1") - self._slow_mult) * self._slow_ema
        macd_line = self._fast_ema - self._slow_ema
        self._macd_values.append(macd_line)
        if len(self._macd_values) == 1:
            self._signal_ema = macd_line
        else:
            self._signal_ema = self._signal_mult * macd_line + (Decimal("1") - self._signal_mult) * self._signal_ema
        histogram = macd_line - self._signal_ema
        self._last_value = macd_line
        return IndicatorResult(name=self.name, value=macd_line, timestamp=timestamp or datetime.now(), period=self.slow_period, additional_values={'signal': self._signal_ema, 'histogram': histogram, 'fast_ema': self._fast_ema, 'slow_ema': self._slow_ema})
    
    def calculate(self, values: List[Decimal]) -> Decimal:
        raise IndicatorError("MACD.update() must be called sequentially")


class BollingerBands(Indicator):
    """Bollinger Bands"""
    name = "BollingerBands"
    
    def __init__(self, period: int = 20, std_dev_multiplier: Decimal = Decimal("2")):
        if period < 2:
            raise IndicatorError("Period must be >= 2")
        if std_dev_multiplier <= Decimal("0"):
            raise IndicatorError("Std dev multiplier must be positive")
        self.period = period
        self.std_dev_multiplier = std_dev_multiplier
        self.warmup_bars = period
        self._sum = Decimal("0")
        self._sum_sq = Decimal("0")
        super().__init__()
    
    def update(self, price: Decimal, timestamp: datetime = None) -> IndicatorResult:
        self._bar_count += 1
        self._buffer.append(price)
        if len(self._buffer) > self.period:
            old = list(self._buffer)[0]
            self._sum -= old
            self._sum_sq -= old ** 2
        self._sum += price
        self._sum_sq += price ** 2
        n = min(len(self._buffer), self.period)
        middle = self._sum / Decimal(n)
        variance = (self._sum_sq / Decimal(n)) - (middle ** 2)
        std_dev = Decimal(str(math.sqrt(max(0, float(variance)))))
        upper = middle + (std_dev * self.std_dev_multiplier)
        lower = middle - (std_dev * self.std_dev_multiplier)
        bandwidth = (upper - lower) / middle if middle != Decimal("0") else Decimal("0")
        pct_b = (price - lower) / (upper - lower) if upper != lower else Decimal("0.5")
        self._last_value = middle
        return IndicatorResult(name=self.name, value=middle, timestamp=timestamp or datetime.now(), period=self.period, additional_values={'upper': upper, 'lower': lower, 'std_dev': std_dev, 'bandwidth': bandwidth, 'pct_b': pct_b})
    
    def calculate(self, values: List[Decimal]) -> Decimal:
        return sum(values) / Decimal(len(values)) if values else Decimal("0")


class IndicatorFactory:
    """Factory for creating indicators by name"""
    _registry: Dict[str, Type[Indicator]] = {
        'sma': SMA, 'ema': EMA, 'atr': ATR, 'rsi': RSI, 'macd': MACD, 'bollinger': BollingerBands, 'bb': BollingerBands,
    }
    
    @classmethod
    def create(cls, name: str, **kwargs) -> Indicator:
        name_lower = name.lower()
        if name_lower not in cls._registry:
            raise IndicatorError(f"Unknown indicator: {name}. Available: {', '.join(cls._registry.keys())}")
        return cls._registry[name_lower](**kwargs)
    
    @classmethod
    def register(cls, name: str, indicator_class: Type[Indicator]):
        cls._registry[name.lower()] = indicator_class
    
    @classmethod
    def available(cls) -> List[str]:
        return list(cls._registry.keys())


class IndicatorRegistry:
    """Registry for managing multiple indicators per symbol"""
    
    def __init__(self):
        self._indicators: Dict[str, Dict[str, Indicator]] = {}
    
    def add(self, symbol: str, name: str, indicator: Indicator):
        if symbol not in self._indicators:
            self._indicators[symbol] = {}
        self._indicators[symbol][name] = indicator
    
    def get(self, symbol: str, name: str) -> Optional[Indicator]:
        return self._indicators.get(symbol, {}).get(name)
    
    def get_all(self, symbol: str) -> Dict[str, Indicator]:
        return self._indicators.get(symbol, {})
    
    def remove(self, symbol: str, name: str):
        if symbol in self._indicators and name in self._indicators[symbol]:
            del self._indicators[symbol][name]
    
    def clear(self, symbol: Optional[str] = None):
        if symbol:
            self._indicators.pop(symbol, None)
        else:
            self._indicators.clear()
    
    def symbols(self) -> List[str]:
        return list(self._indicators.keys())


__all__ = [
    'Indicator', 'IndicatorResult', 'IndicatorFactory', 'IndicatorRegistry',
    'SMA', 'EMA', 'ATR', 'RSI', 'MACD', 'BollingerBands'
]