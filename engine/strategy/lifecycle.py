"""Strategy Lifecycle"""
from enum import Enum

class LifecyclePhase(Enum):
    """Lifecycle phases"""
    CREATED = "created"
    INITIALIZING = "initializing"
    RUNNING = "running"
    STOPPED = "stopped"

class StrategyLifecycle:
    """Strategy lifecycle manager"""
    def __init__(self):
        self.phase = LifecyclePhase.CREATED
    
    def transition(self, phase: LifecyclePhase):
        self.phase = phase

__all__ = ['StrategyLifecycle', 'LifecyclePhase']