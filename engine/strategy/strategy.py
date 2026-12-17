"""Strategy base class"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class StrategyMetadata:
    name: str = ""
    version: str = "1.0.0"
    description: str = ""

@dataclass  
class StrategyParameters:
    data: Dict[str, Any] = None

class Strategy(ABC):
    """Base strategy class"""
    metadata: StrategyMetadata = StrategyMetadata()
    parameters: StrategyParameters = None
    
    @abstractmethod
    def on_init(self): pass
    
    @abstractmethod
    def on_bar(self, bar): pass
    
    @abstractmethod
    def on_fill(self, fill): pass
    
    def on_stop(self): pass

__all__ = ['Strategy', 'StrategyMetadata', 'StrategyParameters']