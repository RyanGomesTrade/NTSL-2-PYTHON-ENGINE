"""NTSL Compatibility Layer (Sprint 11.8).

Validates NTSL source code against the official NTSL behavior as
documented in the NTSL manual.  Provides:
    - CompatibilityMatrix: maps every NTSL feature to its support level.
    - CompatibilityValidator: validates source code against the matrix.
    - CompatibilityReport: detailed report of supported/unsupported/
      partial features with migration guidance.
    - UnsupportedFeatureError: raised when unsupported syntax is
      encountered (never silently ignored).

The compatibility layer is the bridge between the South Krenak NTSL compiler
and the official Nelogica Profit NTSL implementation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

from .diagnostics import DiagnosticCollector, DiagnosticSeverity
from .tokens import SourcePosition


# ---------------------------------------------------------------------------
# Support level
# ---------------------------------------------------------------------------

class SupportLevel(str, Enum):
    """Level of support for an NTSL feature.

    Attributes:
        FULL: Fully supported, matches official behavior.
        PARTIAL: Partially supported, with documented limitations.
        UNSUPPORTED: Not supported, will raise an error.
        PLANNED: Planned for future implementation.
        NOT_APPLICABLE: Not applicable to South Krenak context.
    """

    FULL = "full"
    PARTIAL = "partial"
    UNSUPPORTED = "unsupported"
    PLANNED = "planned"
    NOT_APPLICABLE = "not_applicable"


# ---------------------------------------------------------------------------
# Compatibility feature
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CompatibilityFeature:
    """A single NTSL feature with its support level.

    Attributes:
        name: Feature name (e.g., 'if-then-else').
        category: Feature category (syntax, types, functions, etc.).
        level: Support level.
        description: Human-readable description.
        limitations: List of known limitations (empty if FULL).
        migration_note: Guidance for migrating from official NTSL.
        manual_section: Section in the NTSL manual (e.g., '5.1').
    """

    name: str
    category: str
    level: SupportLevel
    description: str = ""
    limitations: List[str] = field(default_factory=list)
    migration_note: str = ""
    manual_section: str = ""


# ---------------------------------------------------------------------------
# Unsupported feature error
# ---------------------------------------------------------------------------

class UnsupportedFeatureError(Exception):
    """Raised when unsupported NTSL syntax is encountered.

    Never silently ignored -- always raises an error so the user
    knows exactly what is not supported.

    Attributes:
        feature: The unsupported feature name.
        message: Human-readable error message.
        position: Source position where the error occurred.
        suggestion: Suggested alternative or migration path.
    """

    def __init__(
        self,
        feature: str,
        message: str,
        position: Optional[SourcePosition] = None,
        suggestion: str = "",
    ) -> None:
        """Initialize the error.

        Args:
            feature: The unsupported feature name.
            message: Human-readable error message.
            position: Source position where the error occurred.
            suggestion: Suggested alternative or migration path.
        """
        self.feature = feature
        self.position = position or SourcePosition()
        self.suggestion = suggestion
        pos_str = f" at line {self.position.line}, col {self.position.column}"
        full_msg = f"Unsupported NTSL feature '{feature}': {message}{pos_str}"
        if suggestion:
            full_msg += f"\n  Suggestion: {suggestion}"
        super().__init__(full_msg)


# ---------------------------------------------------------------------------
# Compatibility matrix
# ---------------------------------------------------------------------------

class CompatibilityMatrix:
    """Matrix of all NTSL features and their support levels.

    This is the single source of truth for what the South Krenak NTSL
    compiler supports compared to the official Nelogica Profit NTSL.

    The matrix is organized by category:
        - syntax: Language syntax (if, for, while, repeat, etc.)
        - types: Data types (Float, Integer, Boolean, Serie, String)
        - declarations: Input, var, const, function, procedure
        - operators: Math and logical operators
        - trading: Order functions (Buy, Sell, etc.)
        - indicators: Technical indicator functions
        - plotting: Chart plotting functions
        - calendar: Date/time functions
        - series_ref: Historical data reference (CloseD, OpenW, etc.)
        - multi_asset: Multi-asset correlation (Asset())
        - execution: Backtesting execution modes
        - constants: Built-in constants (colors, order types)
    """

    def __init__(self) -> None:
        """Initialize the compatibility matrix with all features."""
        self._features: Dict[str, CompatibilityFeature] = {}
        self._build_matrix()

    def _add(self, feature: CompatibilityFeature) -> None:
        """Add a feature to the matrix.

        Args:
            feature: The feature to add.
        """
        self._features[feature.name] = feature

    def _build_matrix(self) -> None:
        """Build the complete compatibility matrix."""
        # ----------------------------------------------------------------
        # SYNTAX
        # ----------------------------------------------------------------
        self._add(CompatibilityFeature(
            name="if-then-else",
            category="syntax",
            level=SupportLevel.FULL,
            description="If-then-else conditional branching",
            manual_section="5.1",
        ))
        self._add(CompatibilityFeature(
            name="for-to-do",
            category="syntax",
            level=SupportLevel.FULL,
            description="For-to-do loop (ascending)",
            manual_section="5.2",
        ))
        self._add(CompatibilityFeature(
            name="for-downto-do",
            category="syntax",
            level=SupportLevel.FULL,
            description="For-downto-do loop (descending)",
            manual_section="5.2",
        ))
        self._add(CompatibilityFeature(
            name="while-do",
            category="syntax",
            level=SupportLevel.FULL,
            description="While-do loop",
            manual_section="5.3",
        ))
        self._add(CompatibilityFeature(
            name="repeat-until",
            category="syntax",
            level=SupportLevel.FULL,
            description="Repeat-until loop",
            manual_section="5.4",
        ))
        self._add(CompatibilityFeature(
            name="begin-end-block",
            category="syntax",
            level=SupportLevel.FULL,
            description="Begin-end block grouping",
            manual_section="2.3",
        ))
        self._add(CompatibilityFeature(
            name="assignment",
            category="syntax",
            level=SupportLevel.FULL,
            description="Variable assignment with :=",
            manual_section="4.1",
        ))
        self._add(CompatibilityFeature(
            name="semicolon-terminator",
            category="syntax",
            level=SupportLevel.FULL,
            description="Semicolon statement terminator",
            manual_section="2.3",
        ))
        self._add(CompatibilityFeature(
            name="function-call-no-parens",
            category="syntax",
            level=SupportLevel.FULL,
            description="Trading functions callable without parentheses",
            limitations=["Only for trading functions with all-optional params"],
            manual_section="14.1",
        ))
        self._add(CompatibilityFeature(
            name="comments",
            category="syntax",
            level=SupportLevel.FULL,
            description="Single-line (//) and block ({...} (*...*) comments",
            manual_section="2.3",
        ))
        self._add(CompatibilityFeature(
            name="string-concatenation",
            category="syntax",
            level=SupportLevel.PARTIAL,
            description="String concatenation with + operator",
            limitations=["Cannot concatenate with non-string types in all contexts"],
            migration_note="Use explicit type conversion for mixed-type concatenation.",
            manual_section="6.1",
        ))

        # ----------------------------------------------------------------
        # TYPES
        # ----------------------------------------------------------------
        self._add(CompatibilityFeature(
            name="type-float",
            category="types",
            level=SupportLevel.FULL,
            description="Float/Real floating-point type",
            manual_section="4.1",
        ))
        self._add(CompatibilityFeature(
            name="type-integer",
            category="types",
            level=SupportLevel.FULL,
            description="Integer type",
            manual_section="4.1",
        ))
        self._add(CompatibilityFeature(
            name="type-boolean",
            category="types",
            level=SupportLevel.FULL,
            description="Boolean type (True/False)",
            manual_section="4.1",
        ))
        self._add(CompatibilityFeature(
            name="type-serie",
            category="types",
            level=SupportLevel.FULL,
            description="Serie type for time-series data",
            manual_section="4.2",
        ))
        self._add(CompatibilityFeature(
            name="type-string",
            category="types",
            level=SupportLevel.PARTIAL,
            description="String type for text data",
            limitations=["String is used for Asset names and PlotText, limited arithmetic"],
            manual_section="4.4",
        ))
        self._add(CompatibilityFeature(
            name="type-ativo",
            category="types",
            level=SupportLevel.PARTIAL,
            description="Ativo (Asset) type for multi-asset correlation",
            limitations=["Declared as String internally; Asset() returns a handle"],
            manual_section="4.4",
        ))
        self._add(CompatibilityFeature(
            name="type-array",
            category="types",
            level=SupportLevel.PARTIAL,
            description="Static array with fixed size: array[1..N] of Tipo",
            limitations=[
                "Array declaration syntax parsed but runtime execution is limited",
                "Multi-dimensional arrays not supported",
            ],
            migration_note="Use simple variables or Serie buffers where possible.",
            manual_section="4.3",
        ))
        self._add(CompatibilityFeature(
            name="implicit-float-to-int",
            category="types",
            level=SupportLevel.FULL,
            description="Implicit Float to Integer conversion (truncation)",
            manual_section="4.1",
        ))
        self._add(CompatibilityFeature(
            name="implicit-serie-to-float",
            category="types",
            level=SupportLevel.FULL,
            description="Implicit Serie to Float conversion (current bar value)",
            manual_section="4.2",
        ))

        # ----------------------------------------------------------------
        # DECLARATIONS
        # ----------------------------------------------------------------
        self._add(CompatibilityFeature(
            name="input-declaration",
            category="declarations",
            level=SupportLevel.FULL,
            description="Input parameter declaration: Name(value)",
            manual_section="2.1",
        ))
        self._add(CompatibilityFeature(
            name="var-declaration",
            category="declarations",
            level=SupportLevel.FULL,
            description="Variable declaration: Name : Type;",
            manual_section="2.2",
        ))
        self._add(CompatibilityFeature(
            name="const-declaration",
            category="declarations",
            level=SupportLevel.FULL,
            description="Constant declaration: Name = value;",
            manual_section="4.7",
        ))
        self._add(CompatibilityFeature(
            name="function-declaration",
            category="declarations",
            level=SupportLevel.FULL,
            description="User-defined function: function Name(params): Type; begin...end;",
            manual_section="7.1",
        ))
        self._add(CompatibilityFeature(
            name="procedure-declaration",
            category="declarations",
            level=SupportLevel.FULL,
            description="User-defined procedure: procedure Name(params); begin...end;",
            manual_section="8.1",
        ))
        self._add(CompatibilityFeature(
            name="local-var-in-function",
            category="declarations",
            level=SupportLevel.FULL,
            description="Local var section inside function/procedure",
            manual_section="7.1",
        ))
        self._add(CompatibilityFeature(
            name="multiple-var-sections",
            category="declarations",
            level=SupportLevel.FULL,
            description="Multiple var sections in flexible order",
            manual_section="2.2",
        ))

        # ----------------------------------------------------------------
        # OPERATORS
        # ----------------------------------------------------------------
        self._add(CompatibilityFeature(
            name="op-addition",
            category="operators",
            level=SupportLevel.FULL,
            description="Addition operator (+)",
            manual_section="6.1",
        ))
        self._add(CompatibilityFeature(
            name="op-subtraction",
            category="operators",
            level=SupportLevel.FULL,
            description="Subtraction operator (-)",
            manual_section="6.1",
        ))
        self._add(CompatibilityFeature(
            name="op-multiplication",
            category="operators",
            level=SupportLevel.FULL,
            description="Multiplication operator (*)",
            manual_section="6.1",
        ))
        self._add(CompatibilityFeature(
            name="op-division",
            category="operators",
            level=SupportLevel.FULL,
            description="Division operator (/)",
            manual_section="6.1",
        ))
        self._add(CompatibilityFeature(
            name="op-equal",
            category="operators",
            level=SupportLevel.FULL,
            description="Equality comparison (=)",
            manual_section="6.2",
        ))
        self._add(CompatibilityFeature(
            name="op-not-equal",
            category="operators",
            level=SupportLevel.FULL,
            description="Inequality comparison (<>)",
            manual_section="6.2",
        ))
        self._add(CompatibilityFeature(
            name="op-greater",
            category="operators",
            level=SupportLevel.FULL,
            description="Greater-than comparison (>), >=, <, <=",
            manual_section="6.2",
        ))
        self._add(CompatibilityFeature(
            name="op-and",
            category="operators",
            level=SupportLevel.FULL,
            description="AND logical operator",
            manual_section="6.2",
        ))
        self._add(CompatibilityFeature(
            name="op-or",
            category="operators",
            level=SupportLevel.FULL,
            description="OR logical operator",
            manual_section="6.2",
        ))
        self._add(CompatibilityFeature(
            name="op-not",
            category="operators",
            level=SupportLevel.FULL,
            description="NOT logical operator (unary)",
            manual_section="6.2",
        ))
        self._add(CompatibilityFeature(
            name="op-unary-minus",
            category="operators",
            level=SupportLevel.FULL,
            description="Unary minus (-x)",
            manual_section="6.1",
        ))

        # ----------------------------------------------------------------
        # TRADING FUNCTIONS
        # ----------------------------------------------------------------
        self._add(CompatibilityFeature(
            name="buy-at-market",
            category="trading",
            level=SupportLevel.FULL,
            description="BuyAtMarket order",
            manual_section="14.1",
        ))
        self._add(CompatibilityFeature(
            name="buy-limit",
            category="trading",
            level=SupportLevel.FULL,
            description="BuyLimit order",
            manual_section="14.2",
        ))
        self._add(CompatibilityFeature(
            name="buy-stop",
            category="trading",
            level=SupportLevel.FULL,
            description="BuyStop order",
            manual_section="14.6",
        ))
        self._add(CompatibilityFeature(
            name="sell-at-market",
            category="trading",
            level=SupportLevel.FULL,
            description="SellAtMarket order",
            manual_section="14.28",
        ))
        self._add(CompatibilityFeature(
            name="sell-short",
            category="trading",
            level=SupportLevel.FULL,
            description="SellShortAtMarket, SellShortLimit, SellShortStop",
            manual_section="14.25-14.27",
        ))
        self._add(CompatibilityFeature(
            name="buy-to-cover",
            category="trading",
            level=SupportLevel.FULL,
            description="BuyToCoverAtMarket, BuyToCoverLimit, BuyToCoverStop",
            manual_section="14.7-14.9",
        ))
        self._add(CompatibilityFeature(
            name="sell-to-cover",
            category="trading",
            level=SupportLevel.FULL,
            description="SellToCoverAtMarket, SellToCoverLimit, SellToCoverStop",
            manual_section="14.28-14.30",
        ))
        self._add(CompatibilityFeature(
            name="close-position",
            category="trading",
            level=SupportLevel.FULL,
            description="ClosePosition function",
            manual_section="14.11",
        ))
        self._add(CompatibilityFeature(
            name="reverse-position",
            category="trading",
            level=SupportLevel.FULL,
            description="ReversePosition function",
            manual_section="14.21",
        ))
        self._add(CompatibilityFeature(
            name="position-info",
            category="trading",
            level=SupportLevel.FULL,
            description="Position, PositionQty, IsBought, IsSold, HasPosition",
            manual_section="14.14-14.19",
        ))
        self._add(CompatibilityFeature(
            name="cancel-pending",
            category="trading",
            level=SupportLevel.FULL,
            description="CancelPendingOrders",
            manual_section="14.10",
        ))
        self._add(CompatibilityFeature(
            name="send-order",
            category="trading",
            level=SupportLevel.PARTIAL,
            description="SendOrder custom order",
            limitations=["Requires custom order routing configuration"],
            migration_note="Not available: this engine only simulates orders.",
            manual_section="14.31",
        ))

        # ----------------------------------------------------------------
        # INDICATORS
        # ----------------------------------------------------------------
        self._add(CompatibilityFeature(
            name="ind-moving-average",
            category="indicators",
            level=SupportLevel.FULL,
            description="Media (SMA), MediaExp (EMA), WAverage, HullMA, Tilson",
        ))
        self._add(CompatibilityFeature(
            name="ind-rsi",
            category="indicators",
            level=SupportLevel.FULL,
            description="RSI, IFR, RSIStochastic",
        ))
        self._add(CompatibilityFeature(
            name="ind-macd",
            category="indicators",
            level=SupportLevel.FULL,
            description="MACD, MAGOMACD, PriceOsc, VolumeOsc",
        ))
        self._add(CompatibilityFeature(
            name="ind-bollinger",
            category="indicators",
            level=SupportLevel.FULL,
            description="BollingerBands, BollingerBPerc, BollingerBandW",
        ))
        self._add(CompatibilityFeature(
            name="ind-atr",
            category="indicators",
            level=SupportLevel.FULL,
            description="ATR, AvgTrueRange, TrueRange, StopATR, FrassonATR",
        ))
        self._add(CompatibilityFeature(
            name="ind-adx",
            category="indicators",
            level=SupportLevel.FULL,
            description="ADX, DiPDiM, DiDiIndex, DiMaisDiMenos",
        ))
        self._add(CompatibilityFeature(
            name="ind-stochastic",
            category="indicators",
            level=SupportLevel.FULL,
            description="FastStochastic, SlowStochastic, FullStochastic",
        ))
        self._add(CompatibilityFeature(
            name="ind-crossover",
            category="indicators",
            level=SupportLevel.FULL,
            description="CrossOver, CrossUnder",
        ))
        self._add(CompatibilityFeature(
            name="ind-highest-lowest",
            category="indicators",
            level=SupportLevel.FULL,
            description="Highest, Lowest, HighestBar, LowestBar",
        ))
        self._add(CompatibilityFeature(
            name="ind-ichimoku",
            category="indicators",
            level=SupportLevel.FULL,
            description="IchimokuCloud",
        ))
        self._add(CompatibilityFeature(
            name="ind-parabolic-sar",
            category="indicators",
            level=SupportLevel.FULL,
            description="ParabolicSAR",
        ))
        self._add(CompatibilityFeature(
            name="ind-options-greeks",
            category="indicators",
            level=SupportLevel.PARTIAL,
            description="Delta, Gamma, Theta, Vega, Rho (options Greeks)",
            limitations=["Requires options market data feed"],
            migration_note="Not available: supply the options data yourself.",
        ))
        self._add(CompatibilityFeature(
            name="ind-agression",
            category="indicators",
            level=SupportLevel.PARTIAL,
            description="AgressionVolBuy, AgressionVolSell, AgressionVolBalance",
            limitations=["Requires real-time agression data feed"],
            migration_note="Connect real-time data feed. In backtest, uses historical agression if available.",
        ))

        # ----------------------------------------------------------------
        # PLOTTING
        # ----------------------------------------------------------------
        self._add(CompatibilityFeature(
            name="plot-functions",
            category="plotting",
            level=SupportLevel.PARTIAL,
            description="Plot, Plot2, Plot3, Plot99, PlotN, PlotText",
            limitations=[
                "In backtest mode, plot values are stored but not rendered",
                "Chart rendering requires Profit Pro integration",
            ],
            migration_note="Plot data is available in backtest results. For chart rendering, use South Krenak API.",
        ))
        self._add(CompatibilityFeature(
            name="paint-bar",
            category="plotting",
            level=SupportLevel.PARTIAL,
            description="PaintBar, PaintVar",
            limitations=["Stored as metadata, not rendered in backtest"],
        ))
        self._add(CompatibilityFeature(
            name="plot-style",
            category="plotting",
            level=SupportLevel.PARTIAL,
            description="SetPlotColor, SetPlotWidth, SetPlotStyle, SetPlotType",
            limitations=["Stored as metadata, applied only in Profit Pro"],
        ))
        self._add(CompatibilityFeature(
            name="horizontal-vertical-lines",
            category="plotting",
            level=SupportLevel.PARTIAL,
            description="HorizontalLine, VerticalLine, LineSegment",
            limitations=["Stored as metadata, not rendered in backtest"],
        ))

        # ----------------------------------------------------------------
        # CALENDAR
        # ----------------------------------------------------------------
        self._add(CompatibilityFeature(
            name="calendar-functions",
            category="calendar",
            level=SupportLevel.FULL,
            description="Date, Time, DayOfWeek, DayOfMonth, Month, Year, etc.",
        ))
        self._add(CompatibilityFeature(
            name="day-of-week-checks",
            category="calendar",
            level=SupportLevel.FULL,
            description="Monday..Sunday boolean checks",
        ))
        self._add(CompatibilityFeature(
            name="series-reference-functions",
            category="series_ref",
            level=SupportLevel.FULL,
            description="CloseD, OpenW, HighM, LowY, VolumeD, etc.",
        ))
        self._add(CompatibilityFeature(
            name="historical-access",
            category="series_ref",
            level=SupportLevel.FULL,
            description="Series[N] access to N bars back (0 = current)",
            manual_section="4.5",
        ))

        # ----------------------------------------------------------------
        # MULTI-ASSET
        # ----------------------------------------------------------------
        self._add(CompatibilityFeature(
            name="asset-declaration",
            category="multi_asset",
            level=SupportLevel.PARTIAL,
            description="Asset('ticker', feed) declaration for multi-asset",
            limitations=[
                "Asset is declared as a String constant internally",
                "Requires market data subscription for each asset",
                "Maximum 30 assets per strategy (manual limit enforced)",
            ],
            migration_note="Only the loaded symbol has data in this engine.",
            manual_section="4.4",
        ))
        self._add(CompatibilityFeature(
            name="asset-member-access",
            category="multi_asset",
            level=SupportLevel.PARTIAL,
            description="Asset.close, Asset.open, Asset.high, Asset.low access",
            limitations=["Requires real-time or historical data for that asset"],
            manual_section="4.4",
        ))
        self._add(CompatibilityFeature(
            name="asset-limit-30",
            category="multi_asset",
            level=SupportLevel.FULL,
            description="Maximum 30 distinct assets per strategy (enforced)",
            manual_section="4.4",
        ))

        # ----------------------------------------------------------------
        # EXECUTION
        # ----------------------------------------------------------------
        self._add(CompatibilityFeature(
            name="backtest-ohlc",
            category="execution",
            level=SupportLevel.FULL,
            description="OHLC backtest execution mode (bar-by-bar)",
            manual_section="9.1",
        ))
        self._add(CompatibilityFeature(
            name="backtest-tick-to-tick",
            category="execution",
            level=SupportLevel.PARTIAL,
            description="Tick-to-tick backtest execution mode",
            limitations=[
                "Requires tick-level historical data",
                "Slower execution compared to OHLC mode",
            ],
            migration_note="Use OHLC mode for faster backtesting. Tick mode requires tick data subscription.",
            manual_section="9.1",
        ))
        self._add(CompatibilityFeature(
            name="bar-reprocessing",
            category="execution",
            level=SupportLevel.PARTIAL,
            description="Same candle may be processed multiple times (real-time)",
            limitations=[
                "In backtest, each candle is processed once",
                "Real-time reprocessing requires live market data feed",
            ],
            manual_section="3",
        ))

        # ----------------------------------------------------------------
        # CONSTANTS
        # ----------------------------------------------------------------
        self._add(CompatibilityFeature(
            name="color-constants",
            category="constants",
            level=SupportLevel.FULL,
            description="clRed, clGreen, clBlue, clAqua, clYellow, etc.",
            manual_section="4.7",
        ))
        self._add(CompatibilityFeature(
            name="order-side-constants",
            category="constants",
            level=SupportLevel.FULL,
            description="osCompra, osVenda (order side)",
            manual_section="4.7",
        ))
        self._add(CompatibilityFeature(
            name="order-type-constants",
            category="constants",
            level=SupportLevel.FULL,
            description="otLimit, otMarket, otStopLimit (order type)",
            manual_section="4.7",
        ))
        self._add(CompatibilityFeature(
            name="option-constants",
            category="constants",
            level=SupportLevel.FULL,
            description="optCall, optPut (option type)",
            manual_section="4.7",
        ))
        self._add(CompatibilityFeature(
            name="feed-constants",
            category="constants",
            level=SupportLevel.FULL,
            description="feedBMF, feedBovespa, feedCME, feedNyse, etc.",
            manual_section="4.4",
        ))
        self._add(CompatibilityFeature(
            name="math-constants",
            category="constants",
            level=SupportLevel.FULL,
            description="Math_PI, Math_Euler, Math_Sqrt2, etc.",
            manual_section="4.7",
        ))

        # ----------------------------------------------------------------
        # FEATURES NOT SUPPORTED
        # ----------------------------------------------------------------
        self._add(CompatibilityFeature(
            name="block-builder",
            category="syntax",
            level=SupportLevel.UNSUPPORTED,
            description="Block Builder visual strategy builder",
            limitations=["Visual block builder is a Profit Pro GUI feature"],
            migration_note="Write equivalent NTSL code manually. All Block Builder strategies have NTSL equivalents.",
            manual_section="12",
        ))
        self._add(CompatibilityFeature(
            name="screening",
            category="execution",
            level=SupportLevel.UNSUPPORTED,
            description="Screening mode for stock filtering",
            limitations=["Requires Profit Pro GUI integration"],
            migration_note="Not available: run the strategy once per symbol.",
            manual_section="11.4",
        ))
        self._add(CompatibilityFeature(
            name="strategy-color-rules",
            category="plotting",
            level=SupportLevel.PARTIAL,
            description="Color rules (PaintBar) for chart coloring",
            limitations=["Color rules stored as metadata, not rendered in backtest"],
            manual_section="11.5",
        ))
        self._add(CompatibilityFeature(
            name="x-ray-function",
            category="trading",
            level=SupportLevel.PARTIAL,
            description="XRay diagnostic function",
            limitations=["Returns metadata, not rendered in backtest"],
            manual_section="14.33",
        ))
        self._add(CompatibilityFeature(
            name="automation-execution",
            category="execution",
            level=SupportLevel.PARTIAL,
            description="Real-time automated execution",
            limitations=[
                "Requires broker adapter configuration",
                "Requires real-time market data feed",
            ],
            migration_note="Not available: this engine does not trade live.",
            manual_section="10",
        ))

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def get(self, name: str) -> Optional[CompatibilityFeature]:
        """Get a feature by name.

        Args:
            name: Feature name.

        Returns:
            The :class:`CompatibilityFeature` or None.
        """
        return self._features.get(name)

    def features_by_category(self, category: str) -> List[CompatibilityFeature]:
        """Get all features in a category.

        Args:
            category: Category name.

        Returns:
            List of features in that category.
        """
        return [f for f in self._features.values() if f.category == category]

    def all_features(self) -> List[CompatibilityFeature]:
        """Get all features.

        Returns:
            List of all features.
        """
        return list(self._features.values())

    def all_categories(self) -> List[str]:
        """Get all category names.

        Returns:
            Sorted list of category names.
        """
        return sorted({f.category for f in self._features.values()})

    def supported_features(self) -> List[CompatibilityFeature]:
        """Get all fully supported features.

        Returns:
            List of features with level == FULL.
        """
        return [f for f in self._features.values() if f.level == SupportLevel.FULL]

    def partial_features(self) -> List[CompatibilityFeature]:
        """Get all partially supported features.

        Returns:
            List of features with level == PARTIAL.
        """
        return [f for f in self._features.values() if f.level == SupportLevel.PARTIAL]

    def unsupported_features(self) -> List[CompatibilityFeature]:
        """Get all unsupported features.

        Returns:
            List of features with level == UNSUPPORTED.
        """
        return [f for f in self._features.values() if f.level == SupportLevel.UNSUPPORTED]

    def summary(self) -> Dict[str, int]:
        """Get a summary of support levels.

        Returns:
            Dict mapping support level name to count.
        """
        counts: Dict[str, int] = {}
        for f in self._features.values():
            counts[f.level.value] = counts.get(f.level.value, 0) + 1
        return counts


# ---------------------------------------------------------------------------
# Compatibility validator
# ---------------------------------------------------------------------------

class CompatibilityValidator:
    """Validates NTSL source against the compatibility matrix.

    Checks source code for known unsupported patterns and reports
    them with clear error messages and migration guidance.

    Example::

        from engine.ntsl.compatibility import CompatibilityValidator

        validator = CompatibilityValidator()
        report = validator.validate(source)
        if report.has_errors:
            for err in report.errors:
                print(err)
    """

    # Patterns that indicate potentially unsupported features
    _UNSUPPORTED_PATTERNS: List[Tuple[str, str, str]] = [
        ("BlockBuilder", "block-builder", "Block Builder is a Profit Pro GUI feature"),
        ("Screening", "screening", "Screening mode requires Profit Pro GUI"),
    ]

    def __init__(self) -> None:
        """Initialize the validator."""
        self.matrix: CompatibilityMatrix = CompatibilityMatrix()

    def validate(
        self,
        source: str,
        collector: Optional[DiagnosticCollector] = None,
    ) -> "CompatibilityReport":
        """Validate source code against the compatibility matrix.

        Args:
            source: NTSL source code.
            collector: Optional diagnostic collector. If None, a fresh
                one is created.

        Returns:
            A :class:`CompatibilityReport`.
        """
        if collector is None:
            collector = DiagnosticCollector()

        issues: List[CompatibilityIssue] = []

        # Check for unsupported string patterns
        for pattern, feature_name, message in self._UNSUPPORTED_PATTERNS:
            if pattern.lower() in source.lower():
                feature = self.matrix.get(feature_name)
                if feature is not None:
                    issues.append(CompatibilityIssue(
                        feature=feature,
                        message=message,
                        suggestion=feature.migration_note,
                        is_error=feature.level == SupportLevel.UNSUPPORTED,
                    ))
                    if feature.level == SupportLevel.UNSUPPORTED:
                        collector.error(
                            f"Unsupported feature '{feature.name}': {message}. "
                            f"Suggestion: {feature.migration_note}",
                            SourcePosition(),
                            code="C001",
                            source="compatibility",
                        )

        # Validate feature coverage
        for feature in self.matrix.all_features():
            if feature.level == SupportLevel.UNSUPPORTED:
                # Already checked via patterns above for known ones
                pass

        return CompatibilityReport(
            issues=issues,
            feature_count=len(self.matrix.all_features()),
            supported_count=len(self.matrix.supported_features()),
            partial_count=len(self.matrix.partial_features()),
            unsupported_count=len(self.matrix.unsupported_features()),
        )


# ---------------------------------------------------------------------------
# Compatibility issue
# ---------------------------------------------------------------------------

@dataclass
class CompatibilityIssue:
    """A compatibility issue found during validation.

    Attributes:
        feature: The :class:`CompatibilityFeature` that caused the issue.
        message: Human-readable issue description.
        suggestion: Migration suggestion.
        is_error: True if this is an error (unsupported), False if warning (partial).
    """

    feature: CompatibilityFeature
    message: str
    suggestion: str = ""
    is_error: bool = False


# ---------------------------------------------------------------------------
# Compatibility report
# ---------------------------------------------------------------------------

@dataclass
class CompatibilityReport:
    """Report from compatibility validation.

    Attributes:
        issues: List of :class:`CompatibilityIssue` found.
        feature_count: Total features in the matrix.
        supported_count: Number of fully supported features.
        partial_count: Number of partially supported features.
        unsupported_count: Number of unsupported features.
    """

    issues: List[CompatibilityIssue] = field(default_factory=list)
    feature_count: int = 0
    supported_count: int = 0
    partial_count: int = 0
    unsupported_count: int = 0

    @property
    def has_errors(self) -> bool:
        """True if there are any error-level issues."""
        return any(i.is_error for i in self.issues)

    @property
    def has_warnings(self) -> bool:
        """True if there are any warning-level issues."""
        return any(not i.is_error for i in self.issues)

    @property
    def errors(self) -> List[CompatibilityIssue]:
        """Error-level issues only."""
        return [i for i in self.issues if i.is_error]

    @property
    def warnings(self) -> List[CompatibilityIssue]:
        """Warning-level issues only."""
        return [i for i in self.issues if not i.is_error]

    @property
    def coverage_percent(self) -> float:
        """Percentage of features that are fully or partially supported."""
        if self.feature_count == 0:
            return 0.0
        supported = self.supported_count + self.partial_count
        return (supported / self.feature_count) * 100.0

    def format(self) -> str:
        """Format the report as a human-readable string.

        Returns:
            Formatted string.
        """
        lines: List[str] = []
        lines.append("=" * 60)
        lines.append("NTSL Compatibility Report")
        lines.append("=" * 60)
        lines.append("")
        lines.append(f"Total features: {self.feature_count}")
        lines.append(f"Fully supported: {self.supported_count}")
        lines.append(f"Partially supported: {self.partial_count}")
        lines.append(f"Unsupported: {self.unsupported_count}")
        lines.append(f"Coverage: {self.coverage_percent:.1f}%")
        lines.append("")

        if self.issues:
            lines.append("Issues found:")
            for issue in self.issues:
                level = "ERROR" if issue.is_error else "WARNING"
                lines.append(f"  [{level}] {issue.feature.name}: {issue.message}")
                if issue.suggestion:
                    lines.append(f"    Suggestion: {issue.suggestion}")
        else:
            lines.append("No compatibility issues found.")

        lines.append("")
        lines.append("=" * 60)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_GLOBAL_MATRIX: Optional[CompatibilityMatrix] = None


def get_matrix() -> CompatibilityMatrix:
    """Get the global compatibility matrix singleton.

    Returns:
        The :class:`CompatibilityMatrix`.
    """
    global _GLOBAL_MATRIX
    if _GLOBAL_MATRIX is None:
        _GLOBAL_MATRIX = CompatibilityMatrix()
    return _GLOBAL_MATRIX
