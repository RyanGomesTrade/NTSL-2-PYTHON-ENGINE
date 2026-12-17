"""Per-engine adapters: the ONLY code allowed to know a specific
engine's native trade/fill format. Each translates that format into
canonical TradeResult objects. Neither EquityCurveBuilder nor
StatisticsEngine ever import from here - they only consume
TradeResult, regardless of which adapter produced it. A future engine
needs one new adapter module here, nothing else.
"""
