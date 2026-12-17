"""NTSL Standard Library (Sprint 11.5).

Provides the complete registry of built-in NTSL functions with their
signatures, parameter types, return types, and optional default values.

This module is the single source of truth for all built-in functions.
The semantic analyzer imports :data:`STDLIB_SIGNATURES` to resolve
built-in calls; the runtime (Sprint 11.6) will import the same registry
to dispatch execution.

Every function documented in the official NTSL manual
(``manual NTSL (Nelogica)``) is represented here.

Categories:

    - Trading functions (orders, positions, execution)
    - Plotting functions (Plot, PaintBar, SetPlotStyle, etc.)
    - Math functions (Abs, Sqrt, Sin, Cos, etc.)
    - Indicator functions (RSI, MACD, BollingerBands, ATR, etc.)
    - Calendar functions (Date, Time, DayOfMonth, etc.)
    - Series reference functions (CloseD, HighW, OpenM, etc.)
    - Information functions (CurrentBar, BarCount, etc.)
    - Utility functions (ConsoleLog, BoolToString, etc.)
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .types import FunctionSignature, NTSLType, TypeKind


# ---------------------------------------------------------------------------
# Convenience type aliases
# ---------------------------------------------------------------------------

_F = NTSLType.float_type()
_I = NTSLType.integer_type()
_B = NTSLType.boolean_type()
_S = NTSLType.string_type()
_V = NTSLType.void_type()


# ---------------------------------------------------------------------------
# Standard library function entry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StdLibFunction:
    """A single built-in NTSL function definition.

    Attributes:
        name: Function name (lowercase, case-insensitive matching).
        display_name: Original display name from the manual.
        category: Function category (trading, math, indicator, etc.).
        signature: The :class:`FunctionSignature` with param/return types.
        description: Brief description from the manual.
        availability: Version availability string from the manual.
    """

    name: str
    display_name: str
    category: str
    signature: FunctionSignature
    description: str = ""
    availability: str = ""


# ---------------------------------------------------------------------------
# Registry builder
# ---------------------------------------------------------------------------

def _make(
    name: str,
    category: str,
    params: List[NTSLType],
    ret: NTSLType,
    param_names: Optional[List[str]] = None,
    description: str = "",
    availability: str = "",
    optional: int = 0,
) -> StdLibFunction:
    """Create a :class:`StdLibFunction` and its signature.

    Args:
        name: Function display name.
        category: Function category.
        params: Parameter types.
        ret: Return type.
        param_names: Parameter names.
        description: Brief description.
        availability: Version availability.
        optional: Number of trailing optional parameters.
    """
    sig = FunctionSignature(
        name=name,
        parameters=params,
        parameter_names=param_names or [],
        return_type=ret,
        is_builtin=True,
        optional_params=optional,
    )
    return StdLibFunction(
        name=name.lower(),
        display_name=name,
        category=category,
        signature=sig,
        description=description,
        availability=availability,
    )


def _build_registry() -> Dict[str, StdLibFunction]:
    """Build the complete NTSL standard library registry.

    Returns a dict keyed by lowercase function name.
    """
    registry: Dict[str, StdLibFunction] = {}
    funcs: List[StdLibFunction] = []

    # -------------------------------------------------------------------
    # Trading functions
    # -------------------------------------------------------------------
    funcs.extend([
        _make("Alert", "trading", [_I], _V, ["Color"], "Emit alarm popup"),
        _make("BuyAtMarket", "trading", [_F], _V, ["Quantity"], "Buy at market price", optional=1),
        _make("BuyLimit", "trading", [_F, _F], _V, ["Limit", "Quantity"], "Buy limit order", optional=1),
        # Limit AND Quantity are both [Opcional] (manual NTSL (Nelogica) 14.6 /
        # 14.27), so the documented one-argument form BuyStop(pStop) is
        # legal. optional=1 rejected it outright with "expects 2-3
        # arguments, got 1".
        _make("BuyStop", "trading", [_F, _F, _F], _V, ["Stop", "Limit", "Quantity"], "Buy stop order", optional=2),
        _make("BuyToCoverAtMarket", "trading", [_F], _V, ["Quantity"], "Buy to cover at market", optional=1),
        _make("BuyToCoverLimit", "trading", [_F, _F], _V, ["Limit", "Quantity"], "Buy to cover limit", optional=1),
        # Limit AND Quantity are both [Opcional] (manual NTSL (Nelogica) 14.9 -
        # the manual's own example shows the one-argument form), same
        # class of bug as BuyStop/SellShortStop above - this one was
        # missed when that fix was applied.
        _make("BuyToCoverStop", "trading", [_F, _F, _F], _V, ["Stop", "Limit", "Quantity"], "Buy to cover stop", optional=2),
        _make("SellAtMarket", "trading", [_F], _V, ["Quantity"], "Sell at market price", optional=1),
        _make("SellShortAtMarket", "trading", [_F], _V, ["Quantity"], "Sell short at market", optional=1),
        _make("SellShortLimit", "trading", [_F, _F], _V, ["Limit", "Quantity"], "Sell short limit", optional=1),
        _make("SellShortStop", "trading", [_F, _F, _F], _V, ["Stop", "Limit", "Quantity"], "Sell short stop", optional=2),
        _make("SellToCoverAtMarket", "trading", [_F], _V, ["Quantity"], "Sell to cover at market", optional=1),
        _make("SellToCoverAtLimit", "trading", [_F, _F], _V, ["Limit", "Quantity"], "Sell to cover at limit", optional=1),
        # Same fix as BuyToCoverStop above (manual NTSL (Nelogica) 14.30).
        _make("SellToCoverStop", "trading", [_F, _F, _F], _V, ["Stop", "Limit", "Quantity"], "Sell to cover stop", optional=2),
        _make("CancelPendingOrders", "trading", [], _V, description="Cancel all pending orders"),
        _make("ClosePosition", "trading", [], _V, description="Close current position"),
        _make("ReversePosition", "trading", [], _V, description="Reverse current position"),
        _make("SendOrder", "trading", [_I, _I, _F, _F, _F], _V, ["Side", "Type", "Quantity", "Limit", "Stop"], "Send custom order"),
        _make("SellPosition", "trading", [], _I, description="Sell position in lots"),
        # Position queries
        _make("BuyPosition", "trading", [], _I, description="Buy position in lots"),
        _make("BuyPositionQty", "trading", [], _F, description="Buy position quantity"),
        _make("BuyPrice", "trading", [], _F, description="Buy price of position"),
        _make("SellPositionQty", "trading", [], _F, description="Sell position quantity"),
        _make("SellPrice", "trading", [], _F, description="Sell price of position"),
        _make("Position", "trading", [], _I, description="Current position size"),
        _make("PositionQty", "trading", [], _F, description="Current position quantity"),
        _make("Price", "trading", [], _F, description="Current price"),
        _make("MyPrice", "trading", [], _F, description="My entry price"),
        # manual 14.12: o parametro (resultado aberto junto) e opcional
        _make("DailyResult", "trading", [_B], _F, ["OpenResult"], "Daily result", optional=1),
        _make("OpenResult", "trading", [], _F, description="Open result"),
        _make("IsBought", "trading", [], _B, description="Check if bought"),
        _make("IsSold", "trading", [], _B, description="Check if sold"),
        _make("HasPosition", "trading", [], _B, description="Check if has position"),
        _make("HasPendingOrders", "trading", [], _B, description="Check pending orders"),
        _make("Strike", "trading", [], _F, description="Option strike price"),
        _make("Delta", "trading", [], _F, description="Option delta"),
        _make("Theta", "trading", [], _F, description="Option theta"),
        _make("Vega", "trading", [], _F, description="Option vega"),
        _make("DaysToExpiration", "trading", [_I, _I], _I, ["ExpMonth", "ExpYear"], "Days to expiration"),
    ])

    # -------------------------------------------------------------------
    # Plotting functions
    # -------------------------------------------------------------------
    funcs.extend([
        _make("Plot", "plotting", [_F], _V, ["Valor"], "Plot value"),
        # The manual (manual NTSL (Nelogica) 18.19) documents a full
        # Plot2()..Plot99() numbered family - "up to 99 lines" - not
        # just the 3 that happened to be hand-listed before (Rodada
        # 38: a real script's Plot4()/Plot5() calls failed to compile
        # with "Undefined function" even though they're valid NTSL).
        *[
            _make(f"Plot{n}", "plotting", [_F], _V, ["Valor"], f"Plot value {n}")
            for n in range(2, 100)
        ],
        _make("PlotN", "plotting", [_I, _F], _V, ["Plot", "Valor"], "Plot value at index N"),
        _make("PlotText", "plotting", [_S, _I, _I, _I, _F], _V, ["Content", "Color", "Position", "FontSize", "Price"], "Plot text on chart", optional=3),
        _make("NoPlot", "plotting", [_I], _V, ["PlotNum"], "Disable plot"),
        _make("PaintBar", "plotting", [_I], _V, ["Cor"], "Paint candle with color"),
        _make("PaintVar", "plotting", [], _F, description="Paint variable"),
        _make("SetPlotColor", "plotting", [_I, _I], _V, ["NumeroPlot", "Cor"], "Set plot color"),
        _make("SetPlotStyle", "plotting", [_I, _I], _V, ["Number", "Style"], "Set plot style"),
        _make("SetPlotType", "plotting", [_I, _I], _V, ["Number", "Type"], "Set plot type"),
        _make("SetPlotWidth", "plotting", [_I, _I], _V, ["NumeroPlot", "Espessura"], "Set plot width"),
        _make("GetPlotColor", "plotting", [_I], _I, ["PlotNum"], "Get plot color"),
        _make("GetPlotWidth", "plotting", [_I], _I, ["PlotNum"], "Get plot width"),
        _make("HorizontalLine", "plotting", [_F, _I], _V, ["Y", "Color"], "Draw horizontal line"),
        _make("VerticalLine", "plotting", [_I, _I], _V, ["Date", "Color"], "Draw vertical line"),
        _make("VerticalLineCustom", "plotting", [_I, _I, _I, _S, _I, _I, _F, _F, _B], _V, ["Color", "LineWidth", "Style", "Text", "FontSize", "TextPosition", "PriceTop", "PriceBottom", "PaintRegion"], "Draw custom vertical line", optional=5),
        _make("RGB", "plotting", [_I, _I, _I], _I, ["Red", "Green", "Blue"], "Create RGB color"),
        _make("ConsoleLog", "plotting", [_S, _I], _V, ["Content", "Color"], "Log to console"),
    ])

    # -------------------------------------------------------------------
    # Math functions
    # -------------------------------------------------------------------
    math_1f = [
        ("Abs", "Absolute value"),
        ("Sqrt", "Square root"),
        ("Square", "Square"),
        ("Ceiling", "Ceiling"),
        ("Floor", "Floor"),
        ("Round", "Round"),
        ("Exp", "Exponential"),
        ("Log", "Natural logarithm"),
        ("Sign", "Sign of value"),
        ("Neg", "Negate"),
        ("Cos", "Cosine"),
        ("Sin", "Sine"),
        ("Tan", "Tangent"),
        ("Sine", "Sine"),
        ("Tangent", "Tangent"),
        ("Cosine", "Cosine"),
        ("Arctangent", "Arc tangent"),
        ("Cotangent", "Cotangent"),
        ("Factorial", "Factorial"),
        ("FracPortion", "Fractional portion"),
        ("IntPortion", "Integer portion"),
    ]
    for name, desc in math_1f:
        funcs.append(_make(name, "math", [_F], _F, ["Value"], desc))

    funcs.extend([
        _make("Max", "math", [_F, _F], _F, ["A", "B"], "Maximum of two values"),
        _make("Min", "math", [_F, _F], _F, ["A", "B"], "Minimum of two values"),
        _make("Power", "math", [_F, _F], _F, ["Base", "Exponent"], "Power function"),
        _make("Mod", "math", [_I, _I], _I, ["A", "B"], "Modulus"),
        _make("CompareFloat", "math", [_F, _F], _I, ["A", "B"], "Compare two floats"),
    ])

    # -------------------------------------------------------------------
    # Calendar functions
    # -------------------------------------------------------------------
    funcs.extend([
        _make("Date", "calendar", [], _I, description="Current date"),
        _make("Time", "calendar", [], _I, description="Current time"),
        _make("CurrentDate", "calendar", [], _I, description="Current date"),
        _make("CurrentTime", "calendar", [], _I, description="Current time"),
        _make("CurrentAssetDate", "calendar", [], _I, description="Current asset date"),
        _make("CurrentBar", "calendar", [], _I, description="Current bar number"),
        _make("BarCount", "calendar", [], _I, description="Total bar count"),
        _make("Today", "calendar", [], _I, description="Today date"),
        _make("Yesterday", "calendar", [], _I, description="Yesterday date"),
        _make("LastCalcDate", "calendar", [], _I, description="Last calc date"),
        _make("LastCalcTime", "calendar", [], _I, description="Last calc time"),
        _make("LastBarOnChart", "calendar", [], _B, description="Is last bar on chart"),
        _make("DayOfMonth", "calendar", [_I], _I, ["Date"], "Day of month"),
        _make("DayOfWeek", "calendar", [_I], _I, ["Date"], "Day of week"),
        _make("Month", "calendar", [_I], _I, ["Date"], "Month"),
        _make("Year", "calendar", [_I], _I, ["Date"], "Year"),
        _make("Monday", "calendar", [], _I, description="Monday constant"),
        _make("Tuesday", "calendar", [], _I, description="Tuesday constant"),
        _make("Wednesday", "calendar", [], _I, description="Wednesday constant"),
        _make("Thursday", "calendar", [], _I, description="Thursday constant"),
        _make("Friday", "calendar", [], _I, description="Friday constant"),
        _make("Saturday", "calendar", [], _I, description="Saturday constant"),
        _make("Sunday", "calendar", [], _I, description="Sunday constant"),
        _make("CalcDate", "calendar", [_I, _I], _I, ["RefDate", "DaysChange"], "Calculate date"),
        _make("CalcTime", "calendar", [_I, _I], _I, ["RefTime", "MinuteChange"], "Calculate time"),
        _make("TimeToMinutes", "calendar", [_I], _I, ["XTime"], "Time to minutes"),
        _make("MinutesIntoWeek", "calendar", [_I, _I], _I, ["XDay", "XTime"], "Minutes into week"),
        _make("ELDate", "calendar", [_I, _I, _I], _I, ["Year", "Month", "Day"], "EL date format"),
        _make("ELDate_Consol", "calendar", [_I], _I, ["Date"], "Consolidated EL date"),
        _make("FindBar", "calendar", [_I, _I], _I, ["TargetDate", "TargetTime"], "Find bar by date/time"),
        _make("LastDayOfMonth", "calendar", [_I], _I, ["Month"], "Last day of month"),
        _make("Next3rdFriday", "calendar", [_I], _I, ["Series"], "Next 3rd Friday"),
        _make("TimeExchange", "calendar", [], _I, description="Exchange time"),
        _make("RS_BarsPerDay", "calendar", [], _I, description="Bars per day"),
    ])

    # -------------------------------------------------------------------
    # Bar information functions
    # -------------------------------------------------------------------
    funcs.extend([
        _make("BarDuration", "bar_info", [], _I, description="Bar duration in minutes"),
        _make("BarDurationF", "bar_info", [], _F, description="Bar duration as float"),
        _make("BarAnnualization", "bar_info", [], _F, description="Bar annualization factor"),
        _make("Bartype", "bar_info", [], _I, description="Bar type"),
        _make("MaxBarsBack", "bar_info", [], _I, description="Max bars back"),
        _make("MaxBarsForward", "bar_info", [], _I, description="Max bars forward"),
        _make("GraphicInterval", "bar_info", [], _I, description="Graphic interval"),
        _make("GraphicOffset", "bar_info", [], _I, description="Graphic offset"),
        _make("Leader", "bar_info", [], _I, description="Leader bar info"),
        _make("Range", "bar_info", [], _F, description="Bar range"),
        _make("RangeLeader", "bar_info", [], _F, description="Range leader"),
    ])

    # -------------------------------------------------------------------
    # Price functions
    # -------------------------------------------------------------------
    funcs.extend([
        _make("AvgPrice", "price", [], _F, description="Average price"),
        _make("MedianPrice", "price", [], _F, description="Median price"),
        _make("TypicalPrice", "price", [], _F, description="Typical price"),
        _make("WeightedClose", "price", [], _F, description="Weighted close"),
        _make("TrueHigh", "price", [], _F, description="True high"),
        _make("TrueLow", "price", [], _F, description="True low"),
        _make("TrueRange", "price", [], _F, description="True range"),
        _make("TrueRangeCustom", "price", [_F, _F, _F], _F, ["Maxima", "Minima", "Fechamento"], "True range custom"),
        _make("BidPrice", "price", [], _F, description="Bid price"),
        _make("AskPrice", "price", [], _F, description="Ask price"),
        _make("BidSize", "price", [], _F, description="Bid size"),
        _make("AskSize", "price", [], _F, description="Ask size"),
        _make("BookSpread", "price", [], _F, description="Book spread"),
        _make("AvgPrice", "price", [], _F, description="Average price"),
    ])

    # -------------------------------------------------------------------
    # Series reference functions (historical data)
    # -------------------------------------------------------------------
    funcs.extend([
        _make("CloseD", "series_ref", [_I], _F, ["DaysAgo"], "Daily close N days ago"),
        _make("CloseW", "series_ref", [_I], _F, ["PeriodsAgo"], "Weekly close N periods ago"),
        _make("CloseM", "series_ref", [_I], _F, ["MonthsAgo"], "Monthly close N months ago"),
        _make("CloseY", "series_ref", [_I], _F, ["YearsAgo"], "Yearly close N years ago"),
        _make("OpenD", "series_ref", [_I], _F, ["DaysAgo"], "Daily open N days ago"),
        _make("OpenW", "series_ref", [_I], _F, ["PeriodsAgo"], "Weekly open N periods ago"),
        _make("OpenM", "series_ref", [_I], _F, ["MonthsAgo"], "Monthly open N months ago"),
        _make("OpenY", "series_ref", [_I], _F, ["YearsAgo"], "Yearly open N years ago"),
        _make("HighD", "series_ref", [_I], _F, ["DaysAgo"], "Daily high N days ago"),
        _make("HighW", "series_ref", [_I], _F, ["PeriodsAgo"], "Weekly high N periods ago"),
        _make("HighM", "series_ref", [_I], _F, ["MonthsAgo"], "Monthly high N months ago"),
        _make("HighY", "series_ref", [_I], _F, ["YearsAgo"], "Yearly high N years ago"),
        _make("LowD", "series_ref", [_I], _F, ["DaysAgo"], "Daily low N days ago"),
        _make("LowW", "series_ref", [_I], _F, ["PeriodsAgo"], "Weekly low N periods ago"),
        _make("LowM", "series_ref", [_I], _F, ["MonthsAgo"], "Monthly low N months ago"),
        _make("LowY", "series_ref", [_I], _F, ["YearsAgo"], "Yearly low N years ago"),
        _make("VolumeD", "series_ref", [_I], _F, ["DaysAgo"], "Daily volume N days ago"),
        _make("VolumeW", "series_ref", [_I], _F, ["WeeksAgo"], "Weekly volume N weeks ago"),
        _make("VolumeM", "series_ref", [_I], _F, ["MonthsAgo"], "Monthly volume N months ago"),
        _make("VolumeY", "series_ref", [_I], _F, ["YearsAgo"], "Yearly volume N years ago"),
        _make("OpenDaily", "series_ref", [_I], _F, ["DaysBack"], "Open daily N days back"),
    ])

    # -------------------------------------------------------------------
    # Indicator functions
    # -------------------------------------------------------------------
    funcs.extend([
        _make("Media", "indicator", [_I, _F], _F, ["Periodo", "Preco"], "Simple moving average"),
        _make("MediaExp", "indicator", [_I, _F], _F, ["Periodo", "Preco"], "Exponential moving average"),
        _make("MediaMovel", "indicator", [_I, _F], _F, ["Periodo", "Preco"], "Moving average"),
        _make("xAverage", "indicator", [_I, _F], _F, ["Periodo", "Preco"], "Exponential average"),
        _make("WAverage", "indicator", [_F, _I], _F, ["SerieDeDados", "Periodo"], "Weighted average"),
        _make("VWMA", "indicator", [_I], _F, ["Periodo"], "Volume weighted moving average"),
        _make("VWAP", "indicator", [_I], _F, ["Periodo"], "Volume weighted average price"),
        _make("VWAPDate", "indicator", [_I, _I], _F, ["Data", "Time"], "VWAP from a specific date/time"),
        _make("VWAPWeekly", "indicator", [], _F, description="Weekly VWAP"),
        _make("VWAPMonthly", "indicator", [], _F, description="Monthly VWAP"),
        _make("HullMovingAverage", "indicator", [_I], _F, ["Periodo"], "Hull moving average"),
        _make("Tilson", "indicator", [_F, _I], _F, ["Fator", "Media"], "Tilson T3 moving average"),
        _make("TriAverage", "indicator", [_F, _I], _F, ["SerieDados", "Periodo"], "Triangular average"),
        _make("FastWMA", "indicator", [_I], _F, ["Periodo"], "Fast weighted MA"),
        _make("AdaptiveMovingAverage", "indicator", [_I, _I, _I], _F, ["Periodo", "FastSC", "SlowSC"], "Adaptive MA (KAMA)"),
        _make("MIMA", "indicator", [_I], _F, ["Periodo"], "MIMA indicator"),
        _make("MIMAROC", "indicator", [_I], _F, ["Periodo"], "MIMA ROC"),
        _make("RSI", "indicator", [_I, _I], _F, ["Periodo", "Tipo"], "Relative Strength Index"),
        _make("IFR", "indicator", [_I], _F, ["Periodo"], "IFR (RSI Portuguese)"),
        _make("MACD", "indicator", [_I, _I, _I], _F, ["MediaLonga", "MediaCurta", "Sinal"], "MACD"),
        _make("MAGOMACD", "indicator", [], _F, description="MAGO MACD"),
        _make("BollingerBands", "indicator", [_F, _I, _I], _F, ["Desvio", "PeriodoMedia", "Tipo"], "Bollinger Bands"),
        _make("BollingerBandW", "indicator", [_F, _I, _I], _F, ["Desvio", "PeriodoMedia", "Tipo"], "Bollinger Band Width"),
        _make("BollingerBPerc", "indicator", [_F, _I, _I], _F, ["Desvio", "PeriodoMedia", "Tipo"], "Bollinger %B"),
        _make("ATR", "indicator", [_I, _I], _F, ["Periodo", "Tipo"], "Average True Range"),
        _make("AvgTrueRange", "indicator", [_I, _I], _F, ["Periodo", "Tipo"], "Average True Range"),
        _make("ADX", "indicator", [_I, _I], _F, ["Periodo", "Media"], "ADX"),
        _make("CCI", "indicator", [_I], _F, ["Periodo"], "Commodity Channel Index"),
        _make("MFI", "indicator", [], _F, description="Money Flow Index"),
        _make("MoneyFlowIndex", "indicator", [_I], _F, ["Periodo"], "Money Flow Index"),
        _make("Momentum", "indicator", [_I, _I, _I], _F, ["Periodo", "Media", "Tipo"], "Momentum"),
        _make("MOM", "indicator", [_I, _I], _F, ["Periodo", "Tipo"], "Momentum"),
        _make("ROC", "indicator", [_I, _I], _F, ["Periodo", "Tipo"], "Rate of Change"),
        _make("TRIX", "indicator", [_I, _I], _F, ["Media", "Tipo"], "TRIX"),
        _make("TRIXM", "indicator", [_I, _I], _F, ["Media", "Tipo"], "TRIX Momentum (rate of change of TRIX)"),
        _make("OBV", "indicator", [], _F, description="On Balance Volume"),
        _make("OBVAvg", "indicator", [_I, _I], _F, ["Periodo", "Tipo"], "OBV average"),
        _make("Cum", "indicator", [_F], _F, ["Value"], "Cumulative sum"),
        _make("Summation", "indicator", [_F, _I], _F, ["Value", "Periodo"], "Summation"),
        _make("StdDevs", "indicator", [_F, _I], _F, ["Value", "Periodo"], "Standard deviations"),
        _make("Highest", "indicator", [_F, _I], _F, ["Value", "Periodo"], "Highest value over period"),
        _make("Lowest", "indicator", [_F, _I], _F, ["Value", "Periodo"], "Lowest value over period"),
        _make("CrossOver", "indicator", [_S, _S], _B, ["Series1", "Series2"], "CrossOver: series1 crosses above series2"),
        _make("CrossUnder", "indicator", [_S, _S], _B, ["Series1", "Series2"], "CrossUnder: series1 crosses below series2"),
        _make("Volatility", "indicator", [_I], _F, ["Period"], "Volatility"),
        _make("HistVolatility", "indicator", [_I, _I], _F, ["Media", "Tipo"], "Historical volatility"),
        _make("ImpliedVolatility", "indicator", [_B, _B], _F, ["ModeloTeorico", "TipoOpcao"], "Implied volatility"),
        _make("RSIStochastic", "indicator", [_I], _F, ["Periodo"], "RSI Stochastic"),
        _make("RsiStochastic", "indicator", [_I], _F, ["Periodo"], "RSI Stochastic"),
        _make("Stochastic", "indicator", [_I], _F, ["Periodo"], "Stochastic"),
        # Rodada 66: FastStochastic/SlowStochastic (manual NTSL (Nelogica) 19.48
        # / 19.118) both take 3 params (Periodo required, PeriodoMedia/
        # TipoMedia optional, defaulting to 14/1) - registering them as
        # single-Periodo-only rejected the manual's own documented
        # 3-argument call shape outright. FastK/FastD/SlowK/SlowD
        # (21.13/21.12/21.37/24.14) were registered with ZERO
        # parameters even though their own dispatcher code
        # (BuiltinDispatcher.call) always reads args[0] as StochLength/
        # Periodo, and the manual's own worked examples call them with
        # one argument (e.g. "FastD(4)") - any script actually passing
        # that argument would have been rejected at compile time.
        _make("FastStochastic", "indicator", [_I, _I, _I], _F, ["Periodo", "PeriodoMedia", "TipoMedia"], "Fast Stochastic", optional=2),
        _make("SlowStochastic", "indicator", [_I, _I, _I], _F, ["Periodo", "PeriodoMedia", "TipoMedia"], "Slow Stochastic", optional=2),
        _make("FullStochastic", "indicator", [_I], _F, ["Periodo"], "Full Stochastic"),
        _make("FastK", "indicator", [_I], _F, ["StochLength"], "Fast K"),
        _make("FastD", "indicator", [_I], _F, ["StochLength"], "Fast D"),
        _make("SlowK", "indicator", [_I], _F, ["StochLength"], "Slow K"),
        _make("SlowD", "indicator", [_I], _F, ["Periodo"], "Slow D"),
        _make("FastKCustom", "indicator", [_F, _F, _F, _I], _F, ["PriceH", "PriceL", "PriceC", "Periodo"], "Custom Fast K"),
        _make("KVO", "indicator", [_I, _I, _I], _F, ["MediaLonga", "MediaCurta", "Sinal"], "Klinger Volume Oscillator"),
        _make("ForceIndex", "indicator", [_I, _I], _F, ["Periodo", "Tipo"], "Force Index"),
        _make("MoneyFlow", "indicator", [], _F, description="Money Flow"),
        _make("ChaikinMoneyFlow", "indicator", [_I], _F, ["Periodo"], "Chaikin Money Flow"),
        _make("ChaikinOsc", "indicator", [_I, _I], _F, ["MediaLonga", "MediaCurta"], "Chaikin Oscillator"),
        _make("AccuDistr", "indicator", [], _F, description="Accumulation/Distribution"),
        _make("AccuDistrW", "indicator", [], _F, description="Accumulation/Distribution W"),
        _make("BalanceOfPower", "indicator", [_I, _I], _F, ["Media", "Tipo"], "Balance of Power"),
        _make("BearPower", "indicator", [_I, _I, _I], _F, ["Periodo", "TipoMedia", "PeriodoMedia"], "Bear Power"),
        _make("BullPower", "indicator", [_I, _I, _I], _F, ["Periodo", "TipoMedia", "PeriodoMedia"], "Bull Power"),
        _make("DonchianCh", "indicator", [_I], _F, ["Periodo"], "Donchian Channel"),
        _make("DonchianCH", "indicator", [_I], _F, ["Periodo"], "Donchian Channel"),
        _make("Envelope", "indicator", [_F, _I, _I], _F, ["Desvio", "PeriodoMedia", "Tipo"], "Envelope"),
        _make("KeltnerCH", "indicator", [_F, _I, _I], _F, ["Desvio", "Periodo", "Tipo"], "Keltner Channel"),
        _make("AroonLin", "indicator", [_I], _F, ["Periodo"], "Aroon Lin"),
        _make("AroonOsc", "indicator", [_I], _F, ["Periodo"], "Aroon Oscillator"),
        _make("HiloActivator", "indicator", [_I], _F, ["Periodo"], "Hilo Activator"),
        _make("UlcerIndex", "indicator", [_F, _I], _F, ["SerieDados", "Periodo"], "Ulcer Index"),
        _make("UltimateOscillator", "indicator", [_I, _I, _I], _F, ["ShortLength", "MiddLength", "LongLength"], "Ultimate Oscillator"),
        _make("Williams", "indicator", [], _F, description="Williams %R"),
        _make("DTOscillator", "indicator", [_I, _I, _I, _I, _I], _F, ["PeriodoEstocastico", "PeriodoSK", "TipoSK", "PeriodoSD", "TipoSD"], "DT Oscillator"),
        _make("DiPDiM", "indicator", [_I], _F, ["Periodo"], "DI+ DI-"),
        _make("DiMaisDiMenos", "indicator", [_I], _F, ["Periodo"], "DI+ DI- (PT)"),
        _make("DarvasBox", "indicator", [], _F, description="Darvas Box"),
        _make("AutoFibonacci", "indicator", [_I, _I], _F, ["Periodo", "Niveis"], "Auto Fibonacci"),
        _make("AutoFibonacciCustom", "indicator", [_I, _F], _F, ["Periodo", "ValorNivel"], "Auto Fibonacci Custom"),
        _make("AllTimeHigh", "indicator", [], _F, description="All time high"),
        _make("AllTimeLow", "indicator", [], _F, description="All time low"),
        _make("StdDevConstPeriod", "indicator", [_F, _I], _F, ["Value", "Periodo"], "Std Dev constant period"),
        _make("MomentumStochastic", "indicator", [_I], _F, ["Periodo"], "Momentum Stochastic"),
        _make("SampleStochastic", "indicator", [], _F, description="Sample Stochastic"),
        _make("SampleRSI", "indicator", [], _F, description="Sample RSI"),
        _make("SampleMACD", "indicator", [], _F, description="Sample MACD"),
        _make("SampleBollinger", "indicator", [], _F, description="Sample Bollinger"),
        _make("SampleAverage", "indicator", [], _F, description="Sample Average"),
        _make("SampleVWAP", "indicator", [], _F, description="Sample VWAP"),
        _make("StopATR", "indicator", [_F, _I, _I, _I], _F, ["Desvio", "Periodo", "Tipo", "Dado"], "Stop ATR", optional=1),
        _make("HeikinAshi", "indicator", [_I, _I], _F, ["Periodo", "Tipo"], "Heikin Ashi"),
        _make("OnBalanceTR", "indicator", [], _F, description="On Balance True Range"),
        _make("LSVolatilityIndex", "indicator", [], _F, description="LS Volatility Index"),
        _make("TRPTAX", "indicator", [], _F, description="TR PTAX"),
        _make("TRPTAXFuturo", "indicator", [], _F, description="TR PTAX Futuro"),
        _make("PTAX", "indicator", [], _F, description="PTAX"),
        _make("BTCPrice", "indicator", [_I], _F, ["SignalType"], "BTC Price"),
        _make("BTCSpread", "indicator", [_I], _F, ["SignalType"], "BTC Spread"),
    ])

    # -------------------------------------------------------------------
    # Candlestick pattern functions
    # -------------------------------------------------------------------
    funcs.extend([
        _make("C_Doji", "pattern", [_I], _I, ["Percentual"], "Doji pattern"),
        _make("C_3WhSolds_3BlkCrows", "pattern", [], _I, description="3 White Soldiers / 3 Black Crows"),
        _make("C_BullEng_BearEng", "pattern", [], _I, description="Bullish/Bearish Engulfing"),
        _make("C_Hammer_HangingMan", "pattern", [], _I, description="Hammer / Hanging Man"),
        _make("C_MornDoji_EveDoji", "pattern", [], _I, description="Morning/Evening Doji Star"),
        _make("C_MornStar_EveStar", "pattern", [], _I, description="Morning/Evening Star"),
        _make("C_PierceLine_DkCloud", "pattern", [], _I, description="Pierce Line / Dark Cloud"),
        _make("C_ShootingStar", "pattern", [], _I, description="Shooting Star"),
    ])

    # -------------------------------------------------------------------
    # Volume / Aggression functions
    # -------------------------------------------------------------------
    funcs.extend([
        _make("VolumeOsc", "volume", [_I, _I], _F, ["FastLength", "SlowLength"], "Volume Oscillator"),
        _make("VolumeROC", "volume", [_I], _F, ["Periodo"], "Volume Rate of Change"),
        _make("VolumeAtPrice", "volume", [], _F, description="Volume at price"),
        _make("OpenInterest", "volume", [], _F, description="Open interest"),
        _make("Trades", "volume", [], _F, description="Number of trades"),
        _make("AgressionVolBuy", "volume", [], _F, description="Aggression volume buy"),
        _make("AgressionVolSell", "volume", [], _F, description="Aggression volume sell"),
        _make("AgressionVolBalance", "volume", [], _F, description="Aggression volume balance"),
        _make("AccAgressSaldo", "volume", [_I], _F, ["Tipo"], "Acc Agress Saldo"),
        _make("AvgAgrBuySell", "volume", [], _F, description="Avg aggression buy/sell"),
        _make("AvgAgrTotal", "volume", [], _F, description="Avg aggression total"),
        _make("TimeAgrBuySell", "volume", [], _F, description="Time aggression buy/sell"),
        _make("TimeAgrSellBuy", "volume", [], _F, description="Time aggression sell/buy"),
        _make("TimeAgrTotal", "volume", [], _F, description="Time aggression total"),
        _make("TotalBuyQtd", "volume", [], _F, description="Total buy quantity"),
        _make("TotalSellQtd", "volume", [], _F, description="Total sell quantity"),
        _make("BuyOfferCount", "volume", [], _F, description="Buy offer count"),
        _make("SellOfferCount", "volume", [], _F, description="Sell offer count"),
        _make("BuyOfferCountd", "volume", [], _F, description="Buy offer count daily"),
        _make("FinancialVol", "volume", [_B, _B], _F, ["VolumeProjetado", "SoAgressores"], "Financial volume"),
        _make("VolatilityVol", "volume", [], _F, description="Volatility volume"),
        _make("ContadorDeCandle", "volume", [], _F, description="Candle counter"),
    ])

    # -------------------------------------------------------------------
    # Utility functions
    # -------------------------------------------------------------------
    funcs.extend([
        _make("BoolToString", "utility", [_B], _S, ["Value"], "Boolean to string"),
        _make("Asset", "utility", [_S, _I], _S, ["Name", "Feed"], "Declare a multi-asset reference (ticker+feed)"),
        _make("AssetHasValue", "utility", [_S], _B, ["Asset"], "Check if the given Asset has real market data available"),
        _make("Select", "utility", [], _V, description="Select (Screening enablement, no user-facing behavior per manual)"),
        _make("ChainSetup", "utility", [], _F, description="Chain setup"),
        _make("VerticalLineCustom", "utility", [_I, _I, _I, _S, _I, _I, _F, _F, _B], _V, ["Color", "LineWidth", "Style", "Text", "FontSize", "TextPosition", "PriceTop", "PriceBottom", "PaintRegion"], "Custom vertical line", optional=5),
        _make("ContadorDeCandle", "utility", [], _F, description="Candle counter"),
    ])

    # -------------------------------------------------------------------
    # Advanced indicator functions
    # -------------------------------------------------------------------
    funcs.extend([
        _make("AvgAgent", "indicator", [_I, _I], _F, ["AgentID", "Periodo"], "Average agent"),
        _make("BalanceAgent", "indicator", [_I, _I], _F, ["AgentID", "Periodo"], "Balance agent"),
        _make("VolumeAgent", "indicator", [_I, _I], _F, ["AgentID", "Periodo"], "Volume agent"),
        _make("AvgSeparation", "indicator", [_I, _I], _F, ["Media", "Tipo"], "Average separation"),
        _make("ArmsEaseOfMov", "indicator", [_I, _I], _F, ["Media", "Tipo"], "Arms Ease of Movement"),
        _make("Averan", "indicator", [_I, _I], _F, ["Period", "nStdDevs"], "Average with std devs"),
        _make("BarAnnualization", "indicator", [], _F, description="Bar annualization"),
        _make("BTCPrice", "indicator", [_I], _F, ["SignalType"], "BTC Price"),
        _make("BTCSpread", "indicator", [_I], _F, ["SignalType"], "BTC Spread"),
        _make("COHENPRICEWAVE", "indicator", [_I], _F, ["Ticks"], "Cohen Price Wave"),
        _make("COHENWEISWAVE", "indicator", [_I], _F, ["Ticks"], "Cohen Weis Wave"),
        _make("DecisionPoints", "indicator", [_I, _I], _F, ["Tipo", "Linha"], "Decision Points"),
        _make("DiDiIndex", "indicator", [_I, _I, _I, _I, _I, _I], _F, ["PeriodoMediaR", "TipoR", "PeriodoMedia1", "Tipo1", "PeriodoMedia2", "Tipo2"], "DiDi Index"),
        _make("DivergenceDetector", "indicator", [], _F, description="Divergence Detector"),
        _make("Euroinvest", "indicator", [], _F, description="Euroinvest"),
        _make("ExtremePriceRatio", "indicator", [_I, _B], _F, ["Length", "UseLog"], "Extreme Price Ratio"),
        _make("ExtremePriceValue", "indicator", [_I, _B], _F, ["Length", "UseLog"], "Extreme Price Ratio (manual syntax typo alias)"),
        _make("FgzRobot", "indicator", [], _F, description="FGZ Robot"),
        _make("FuraChao", "indicator", [_F, _I], _F, ["Coeficiente", "Deslocamento"], "Fura Chao"),
        _make("FuraTeto", "indicator", [_F, _I], _F, ["Coeficiente", "Deslocamento"], "Fura Teto"),
        _make("MADRIDMOVINGAVERAGE", "indicator", [], _F, description="Madrid Moving Average"),
        _make("MADRIDTRENDSQUEEZE", "indicator", [_I], _F, ["Period"], "Madrid Trend Squeeze"),
        _make("NelogicaBottomFinder", "indicator", [], _F, description="Nelogica Bottom Finder"),
        _make("NelogicaPullBackFinder", "indicator", [], _F, description="Nelogica Pull Back Finder"),
        _make("NelogicaWeisWave", "indicator", [_I], _F, ["Periodo"], "Nelogica Weis Wave"),
        _make("SafeZoneDownTrend", "indicator", [_I], _F, ["Periodo"], "Safe Zone Down Trend"),
        _make("SafeZoneUpTrend", "indicator", [_I], _F, ["Periodo"], "Safe Zone Up Trend"),
        _make("Santo", "indicator", [], _F, description="Santo indicator"),
        _make("TopBottomDetector", "indicator", [_I], _F, ["Periodo"], "Detector de Topos e Fundos (manual NTSL (Nelogica) 19.135)"),
        _make("TRENDAVERAGE", "indicator", [], _F, description="Trend Average"),
        _make("TRENDCLOUD", "indicator", [], _F, description="Trend Cloud"),
        _make("TRENDDIFUSOR", "indicator", [], _F, description="Trend Difusor"),
        _make("TRENDFLOW", "indicator", [], _F, description="Trend Flow"),
        _make("TRENDSNIPER", "indicator", [], _F, description="Trend Sniper"),
        _make("TRENDSOLDIER", "indicator", [], _F, description="Trend Soldier"),
        _make("TRENDVOLAG", "indicator", [], _F, description="Trend Volag"),
        _make("TRADENCIATRENDVARIATION", "indicator", [], _F, description="Tradencia Trend Variation"),
        _make("TwoMVAggression", "indicator", [], _F, description="Two MV Aggression"),
        _make("TwoMVPower", "indicator", [], _F, description="Two MV Power"),
        _make("TWOMVVOLATILITY", "indicator", [_F, _F], _F, ["factorpos", "factorneg"], "Two MV Volatility"),
        _make("Valerie", "indicator", [], _F, description="Valerie indicator"),
        _make("VSS", "indicator", [], _F, description="VSS indicator"),
        _make("XRay", "trading", [_S, _B, _S, _F, _I, _I], _V, ["strValue", "bValue", "strGroup", "dValue", "ColorON", "ColorOF"], "Real-time monitoring panel (Raio-X)", optional=3),
        _make("TENDENCYTRACKER", "indicator", [], _F, description="Tendency Tracker"),
        _make("WellesSum", "indicator", [_I, _F, _I], _F, ["Periodo", "Dados", "Offset"], "Welles Sum"),
        _make("TOSCANABRUNELLO", "indicator", [], _F, description="Toscana Brunello"),
        _make("TOSCANAPICCOLA", "indicator", [], _F, description="Toscana Piccola"),
        _make("TOSCANAPICCOLO", "indicator", [], _F, description="Toscana Piccolo"),
        _make("TOSCANAPRODUTIVIDADE", "indicator", [], _F, description="Toscana Produtividade"),
        _make("TOSCANART", "indicator", [], _F, description="Toscana RT"),
        _make("SOMOSRENKOTRENDMPONTO", "indicator", [], _F, description="Somos Renko Trend MPonto"),
        _make("Combination", "math", [_I, _I], _I, ["Num", "NumChosen"], "Combination"),
        _make("ExpValue", "math", [_F], _F, ["Num"], "Exponential value (alias of Exp)"),
        _make("LogN", "math", [_F, _F], _F, ["Base", "Numero"], "Logarithm in base N"),
        _make("Round2Fraction", "math", [_F], _F, ["Valor"], "Round to asset minimum increment"),
        _make("Random", "math", [_I], _I, ["Limite"], "Random integer in [0,Limite]"),
        _make("MADRIDMOVINGAVERAGE", "indicator", [], _F, description="Madrid Moving Average"),

        # ----------------------------------------------------------------
        # Missing functions from manual (48 functions)
        # ----------------------------------------------------------------

        # Indicators (continued)
        _make("FrassonATR", "indicator", [_F, _I, _I], _F, ["Fator", "PeriodoMaxMin", "PeriodoATR"], "Frasson ATR indicator"),
        _make("FrassonVH", "indicator", [_F, _I, _I], _F, ["Fator", "PeriodoMaxMin", "PeriodoVH"], "Frasson VH indicator"),
        _make("HarmonicMean", "indicator", [_F, _I], _F, ["SerieDeDados", "Periodo"], "Harmonic mean of series"),
        _make("HighestBar", "indicator", [_S, _I], _F, ["SerieDeDados", "Periodo"], "Bar index of highest value"),
        _make("LowestBar", "indicator", [_S, _I], _F, ["SerieDeDados", "Periodo"], "Bar index of lowest value"),
        _make("HighestVolume", "indicator", [_I, _I, _I], _F, ["Interval", "Offset", "Type"], "Highest volume in period"),
        _make("HighestVolumePrice", "indicator", [_I, _I, _I], _F, ["Interval", "Offset", "Type"], "Price at highest volume"),
        _make("IchimokuCloud", "indicator", [_I, _I, _I], _F, ["TenkanSen", "KijunSen", "SenkouSpanB"], "Ichimoku Cloud indicator"),
        _make("LinearRegressionChannel", "indicator", [_I, _B, _F, _B, _F], _F, ["Periodo", "UsarDesvioSuperior", "DesvioSuperior", "UsarDesvioInferior", "DesvioInferior"], "Linear Regression Channel"),
        _make("MAGOMEDIAS", "indicator", [_B, _B, _B], _V, ["PlotarMediasMago", "PlotarAjuste", "PlotarVWAP"], "MAGO Medias indicator"),
        _make("MidPoint", "indicator", [_F, _I], _F, ["SerieDados", "Periodo"], "MidPoint of series"),
        _make("ParabolicSAR", "indicator", [_F, _F], _F, ["Fator", "Limite"], "Parabolic SAR indicator"),
        _make("PercentChange", "indicator", [_F, _I], _F, ["SerieDados", "Periodo"], "Percent change of series"),
        _make("PercentR", "indicator", [_I], _F, ["Length"], "Williams Percent R"),
        _make("Phibo", "indicator", [_I], _F, ["Periodo"], "Phibo indicator"),
        _make("Pivot", "indicator", [_B, _B], _F, ["Normal", "TresLinhas"], "Pivot (support/resistance levels)"),
        _make("PowerMeter", "indicator", [], _F, description="Power Meter indicator"),
        _make("PRICENERY", "indicator", [], _F, description="PriceNery indicator"),
        _make("PriceOsc", "indicator", [_I, _I, _I, _I], _F, ["Media1", "TipoMedia1", "Media2", "TipoMedia2"], "Price Oscillator (Close-based, distinct from PriceOscillator)"),
        _make("PriceOscillator", "indicator", [_F, _I, _I], _F, ["SerieDados", "ComprimentoRapido", "ComprimentoLento"], "Price Oscillator (percentage, EMA-based)"),
        _make("PriceVolumeTrend", "indicator", [], _F, description="Price Volume Trend"),
        _make("PriorCote", "indicator", [], _F, description="Prior Cote"),
        _make("PTAXFuturo", "indicator", [], _F, description="PTAX Futuro"),
        _make("QuantityVol", "indicator", [_B, _B], _F, ["VolumeProjetado", "SoAgressores"], "Quantity Volume", optional=1),
        _make("Rafi", "indicator", [], _F, description="Rafi indicator"),
        _make("RateOfChange", "indicator", [_S, _I], _F, ["SerieDados", "Periodo"], "Rate of Change"),
        _make("Ravi", "indicator", [_I, _I], _F, ["MediaLonga", "MediaCurta"], "RAVI (Range Action Verification Index)"),
        _make("RBG", "indicator", [], _F, description="RBG indicator"),
        _make("RenkoVTwo", "indicator", [_I, _F, _I, _B, _I, _I], _I, ["Periodo", "Abertura", "Deslocamento", "UseCustomDate", "CustomDate", "CustomTime"], "Renko V Two indicator", optional=3),
        _make("Rho", "indicator", [_I, _F, _F, _F], _F, ["DaysLeft", "StrikePr", "AssetPr", "Rate100"], "Rho (options Greeks)"),
        _make("Gamma", "indicator", [_I, _F, _F, _F], _F, ["DaysLeft", "StrikePr", "AssetPr", "Rate100"], "Gamma (options Greeks)"),
        _make("Santo", "indicator", [], _F, description="Santo indicator"),

        # Trading (continued)
        _make("SellToCoverLimit", "trading", [_F, _F], _V, ["Price", "Quantity"], "Sell to cover at limit price", optional=2),

        # Math (continued)
        _make("GCD", "math", [_F, _F], _F, ["Value1", "Value2"], "Greatest Common Divisor"),
        _make("Permutation", "math", [_I, _I], _I, ["Num", "NumChosen"], "Permutation"),
        _make("PowerF", "math", [_F, _F], _F, ["Base", "Exponent"], "Power (Float base)"),

        # Calendar (continued)
        _make("MinutesToTime", "calendar", [_I], _I, ["Minutes"], "Convert minutes to time"),

        # Bar info (continued)
        _make("NumUnits", "bar_info", [_I, _I], _I, ["Amnt", "MinLot"], "Number of units from amount and min lot"),

        # Price info (continued)
        _make("Lote", "price", [], _F, description="Contract lot size (no real instrument metadata available - heuristic default)"),
        _make("MinOrderIncrement", "price", [], _F, description="Minimum order increment (no real instrument metadata available - heuristic default)"),
        _make("MinOrderQty", "price", [], _F, description="Minimum order quantity (no real instrument metadata available - heuristic default)"),
        _make("MinPriceIncrement", "price", [], _F, description="Minimum price increment (no real instrument metadata available - heuristic default)"),

        # Asset info (continued)
        _make("GetAsset", "bar_info", [_S], _S, ["Asset"], "Get asset ticker (current chart's if no Asset given)", optional=1),
        _make("GetFeed", "bar_info", [_S], _S, ["Asset"], "Get asset feed (current chart's if no Asset given)", optional=1),
        _make("IsBMF", "bar_info", [], _B, description="Check if current asset is BMF"),
        _make("Pos", "math", [_F], _F, ["Valor"], "Absolute value (Pos != Position, distinct manual functions despite similar names)"),

        # Plotting (continued)
        _make("HorizontalLineCustom", "plotting", [_F, _I, _I, _I, _S, _I, _I, _I, _I, _F, _I, _I], _V, ["Price", "Color", "LineWidth", "Style", "Text", "FontSize", "TextPosition", "StartDate", "EndDate", "PriceVariation", "StartTime", "EndTime"], "Custom horizontal line", optional=7),
        _make("LineSegment", "plotting", [_F, _F, _I, _I, _B, _S, _I, _I, _I, _I, _I, _I, _I], _V, ["PriceStart", "PriceEnd", "StartDate", "EndDate", "Extrapolate", "Text", "Color", "LineWidth", "Style", "FontSize", "TextPosition", "StartTime", "EndTime"], "Line segment on chart", optional=7),

        # Utility (continued)
        _make("NomedaFun", "utility", [], _V, description="Template function (NomedaFun)"),
    ])

    # Build the registry dict
    for func in funcs:
        key = func.name.lower()
        if key not in registry:
            registry[key] = func

    return registry


# ---------------------------------------------------------------------------
# Public registry
# ---------------------------------------------------------------------------

STDLIB_REGISTRY: Dict[str, StdLibFunction] = _build_registry()

STDLIB_SIGNATURES: Dict[str, FunctionSignature] = {
    key: func.signature for key, func in STDLIB_REGISTRY.items()
}


# Argument index (0-based) documented as a price Serie for each builtin
# that takes one, transcribed from the manual's own signature lines
# (manual NTSL (Nelogica) 24.x/25.x - grep "^Funcao .*: Serie").
#
# Most take the Serie FIRST - Highest(SerieDeDados: Serie; Periodo: Integer).
# Media/MediaExp/WellesSum are the exceptions and take the Periodo first -
# Media(Periodo: Integer; TipoSerie: Serie). Getting that order backwards
# is silently wrong rather than an error at runtime (the period Input
# resolves as a "series" of its own constant value), so SemanticAnalyzer
# checks call sites against this table - see its S014 diagnostic.
#
# Canonical copy: NTSLRuntime._SERIES_ARG_INDEX aliases this dict.
SERIES_ARG_INDEX: Dict[str, object] = {
    "highest": 0, "lowest": 0, "media": 1, "mediaexp": 1, "xaverage": 1,
    "summation": 0, "stddevs": 0, "rateofchange": 0,
    "highestbar": 0, "lowestbar": 0,
    "fastkcustom": (0, 1, 2), "harmonicmean": 0, "midpoint": 0,
    "percentchange": 0, "triaverage": 0, "ulcerindex": 0,
    "waverage": 0, "wellessum": 1, "stddevconstperiod": 0,
    "priceoscillator": 0,
}

# Bare identifiers that name a built-in price series.
KNOWN_SERIES_NAMES = {
    "open", "abertura", "close", "fechamento", "high", "maxima",
    "low", "minima", "volume", "quantity", "truerange",
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fold_builtin_name(name: str) -> str:
    """Case- and diacritic-insensitive lookup key for a built-in name.

    Confirmed against real Profit Pro: a user's live strategy called
    `Média(...)` and it compiled and ran there identically to `Media`
    - the manual's own function name is unaccented
    (manual NTSL (Nelogica) 16191: "Função Media(Periodo: Integer;
    TipoSerie: Serie): Float;"; "Média" only ever appears as the
    Portuguese word for the concept, never as the callable identifier)
    but the real compiler tolerates the accented spelling as a
    synonym. South Krenak rejected it with "Undefined function: 'Média'"
    (S013) since only the unaccented key was registered.

    Strips combining diacritics (NFKD decomposition) before
    lowercasing, so "Média" and "MÉDIA" both fold to "media" - the
    same key the registry already uses, since none of the ~600
    built-in names in this module contain accented characters
    (folding an unaccented name is a no-op, so this is a drop-in
    replacement for plain `.lower()` everywhere built-in names are
    resolved).

    Deliberately scoped to BUILT-IN name resolution only - never
    applied to user-declared Var/Input/function names. There is no
    evidence the real compiler's tolerance extends to user
    identifiers, and folding there could silently collide two
    genuinely different user variables (e.g. a script that declares
    both `Preco` and `Preço` as distinct Vars, unlikely but
    unverified either way).
    """
    decomposed = unicodedata.normalize("NFKD", name)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower()


def get_function(name: str) -> Optional[StdLibFunction]:
    """Look up a built-in function by name (case-insensitive).

    Args:
        name: Function name.

    Returns:
        The :class:`StdLibFunction` if found, None otherwise.
    """
    return STDLIB_REGISTRY.get(fold_builtin_name(name))


def get_signature(name: str) -> Optional[FunctionSignature]:
    """Look up a built-in function signature by name.

    Args:
        name: Function name.

    Returns:
        The :class:`FunctionSignature` if found, None otherwise.
    """
    return STDLIB_SIGNATURES.get(fold_builtin_name(name))


def is_builtin(name: str) -> bool:
    """Check whether a function name is a built-in.

    Args:
        name: Function name.

    Returns:
        True if the function is a built-in.
    """
    return fold_builtin_name(name) in STDLIB_REGISTRY


def functions_by_category(category: str) -> List[StdLibFunction]:
    """Return all built-in functions in a given category.

    Args:
        category: Category name (trading, plotting, math, indicator,
            calendar, bar_info, price, series_ref, pattern, volume,
            utility).

    Returns:
        List of :class:`StdLibFunction` in that category.
    """
    return [
        f for f in STDLIB_REGISTRY.values()
        if f.category == category
    ]


def all_categories() -> List[str]:
    """Return all function categories."""
    return sorted({f.category for f in STDLIB_REGISTRY.values()})


def all_function_names() -> List[str]:
    """Return all built-in function display names."""
    return sorted({f.display_name for f in STDLIB_REGISTRY.values()})


def function_count() -> int:
    """Return the total number of built-in functions."""
    return len(STDLIB_REGISTRY)
