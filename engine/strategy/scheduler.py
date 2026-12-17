"""Scheduler module - placeholder"""
from enum import Enum
from dataclasses import dataclass

class TimeUnit(Enum):
    SECONDS = "seconds"
    MINUTES = "minutes"
    HOURS = "hours"
    BARS = "bars"

class ScheduleType(Enum):
    INTERVAL = "interval"
    CRON = "cron"
    BAR = "bar"

@dataclass
class Schedule:
    schedule_type: ScheduleType
    value: int = 1
    unit: TimeUnit = TimeUnit.BARS

class Scheduler:
    def __init__(self): pass
    def schedule(self, *args): pass
    def run(self): pass

__all__ = ['Scheduler', 'Schedule', 'TimeUnit', 'ScheduleType']