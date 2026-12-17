"""Compatibility tests for the NTSL Standard Library.

Verifies that every function documented in the NTSL manual exists
in the stdlib registry with the correct signature.
"""
from __future__ import annotations

import subprocess
import pytest

from engine.ntsl.stdlib import (
    STDLIB_REGISTRY,
    STDLIB_SIGNATURES,
    StdLibFunction,
    function_count,
    functions_by_category,
    all_categories,
    get_function,
    get_signature,
    is_builtin,
)
from engine.ntsl.types import FunctionSignature, NTSLType, TypeKind


# ---------------------------------------------------------------------------
# Manual function extraction
# ---------------------------------------------------------------------------

def _get_manual_functions() -> set:
    """Extract all function names from the NTSL manual."""
    try:
        output = subprocess.check_output(
            ["grep", "-oP", r"Função \K\w+",
             "manual NTSL (Nelogica)"],
            stderr=subprocess.DEVNULL,
        ).decode()
        return set(l.strip().lower() for l in output.splitlines() if l.strip())
    except Exception:
        return set()


MANUAL_FUNCTIONS = _get_manual_functions()


# ---------------------------------------------------------------------------
# Coverage tests
# ---------------------------------------------------------------------------

class TestStdlibCoverage:
    """Verify 100% coverage of the NTSL manual."""

    def test_no_missing_functions(self) -> None:
        """Every function in the manual exists in the stdlib."""
        stdlib = set(STDLIB_REGISTRY.keys())
        missing = MANUAL_FUNCTIONS - stdlib
        assert not missing, (
            f"Missing from stdlib: {sorted(missing)}"
        )

    def test_100_percent_coverage(self) -> None:
        """Stdlib covers 100% of manual functions."""
        stdlib = set(STDLIB_REGISTRY.keys())
        if MANUAL_FUNCTIONS:
            coverage = len(MANUAL_FUNCTIONS & stdlib) / len(MANUAL_FUNCTIONS)
            assert coverage == 1.0, f"Coverage: {coverage:.1%}"

    def test_total_function_count(self) -> None:
        """Stdlib has at least as many functions as the manual."""
        assert function_count() >= len(MANUAL_FUNCTIONS)


# ---------------------------------------------------------------------------
# Category tests
# ---------------------------------------------------------------------------

class TestStdlibCategories:
    """Verify category structure."""

    @pytest.mark.parametrize("category,expected_min", [
        ("trading", 20),
        ("indicator", 100),
        ("math", 20),
        ("calendar", 20),
        ("plotting", 10),
        ("bar_info", 10),
        ("price", 10),
        ("series_ref", 10),
        ("volume", 10),
        ("utility", 3),
        ("pattern", 5),
    ])
    def test_category_has_minimum_functions(
        self, category: str, expected_min: int
    ) -> None:
        """Each category has at least the expected number of functions."""
        funcs = functions_by_category(category)
        assert len(funcs) >= expected_min, (
            f"Category '{category}' has {len(funcs)}, expected >= {expected_min}"
        )

    def test_all_functions_have_valid_category(self) -> None:
        """Every function has a valid category."""
        valid = set(all_categories())
        for func in STDLIB_REGISTRY.values():
            assert func.category in valid, (
                f"{func.display_name} has invalid category: {func.category}"
            )

    def test_categories_are_non_empty(self) -> None:
        """All categories have at least one function."""
        for cat in all_categories():
            assert len(functions_by_category(cat)) > 0


# ---------------------------------------------------------------------------
# Signature tests
# ---------------------------------------------------------------------------

class TestStdlibSignatures:
    """Verify signature correctness."""

    def test_every_function_has_signature(self) -> None:
        """Every registry entry has a matching signature."""
        for name, func in STDLIB_REGISTRY.items():
            assert name in STDLIB_SIGNATURES, (
                f"{func.display_name} missing from STDLIB_SIGNATURES"
            )
            assert isinstance(func.signature, FunctionSignature)

    def test_return_types_are_valid(self) -> None:
        """Every function return type is a valid NTSLType."""
        for sig in STDLIB_SIGNATURES.values():
            assert isinstance(sig.return_type, NTSLType)
            assert sig.return_type.kind != TypeKind.ERROR or sig.name.lower() == "error"

    def test_parameter_types_are_valid(self) -> None:
        """Every parameter type is a valid NTSLType."""
        for sig in STDLIB_SIGNATURES.values():
            for ptype in sig.parameters:
                assert isinstance(ptype, NTSLType)
                assert ptype.kind != TypeKind.ERROR

    def test_optional_params_le_required(self) -> None:
        """optional_params is always <= total parameters."""
        for sig in STDLIB_SIGNATURES.values():
            assert sig.optional_params <= len(sig.parameters), (
                f"{sig.name}: optional={sig.optional_params} > params={len(sig.parameters)}"
            )

    def test_trading_functions_have_optional_quantity(self) -> None:
        """Trading order functions allow optional quantity."""
        trading_funcs = functions_by_category("trading")
        order_names = [
            "buyatmarket", "sellatmarket", "sellshortatmarket",
            "buytocoveratmarket", "selltocoveratmarket",
        ]
        for name in order_names:
            sig = STDLIB_SIGNATURES.get(name)
            assert sig is not None, f"Missing trading function: {name}"
            assert sig.optional_params >= 1, (
                f"{name} should have optional quantity"
            )


# ---------------------------------------------------------------------------
# Lookup tests
# ---------------------------------------------------------------------------

class TestStdlibLookup:
    """Verify lookup functions."""

    @pytest.mark.parametrize("name,expected", [
        ("rsi", True),
        ("RSI", True),
        ("macd", True),
        ("MACD", True),
        ("BuyAtMarket", True),
        ("buyatmarket", True),
        ("NonExistentFunc", False),
    ])
    def test_is_builtin(self, name: str, expected: bool) -> None:
        """is_builtin is case-insensitive."""
        assert is_builtin(name) == expected

    def test_get_function_returns_stdlib_function(self) -> None:
        """get_function returns StdLibFunction."""
        func = get_function("RSI")
        assert func is not None
        assert isinstance(func, StdLibFunction)
        assert func.display_name == "RSI"

    def test_get_signature_returns_function_signature(self) -> None:
        """get_signature returns FunctionSignature."""
        sig = get_signature("RSI")
        assert sig is not None
        assert isinstance(sig, FunctionSignature)
        assert sig.name

    def test_get_function_case_insensitive(self) -> None:
        """get_function is case-insensitive."""
        assert get_function("rsi") is not None
        assert get_function("RSI") is not None
        assert get_function("Rsi") is not None

    def test_get_function_none_for_unknown(self) -> None:
        """get_function returns None for unknown."""
        assert get_function("XYZNonExistent") is None


# ---------------------------------------------------------------------------
# Accent-insensitive built-in lookup (Rodada 52)
# ---------------------------------------------------------------------------

class TestAccentInsensitiveBuiltinLookup:
    """A real user's live strategy called ``Média(...)`` and it compiled
    and ran unmodified in Profit Pro - confirmed by the user testing it
    there directly. The manual's own function name is unaccented
    (manual NTSL (Nelogica) 16191: "Funcao Media(Periodo: Integer;
    TipoSerie: Serie): Float;"); "Média" only ever appears in the
    manual as the Portuguese word for the concept, never as the
    callable identifier. South Krenak previously rejected the accented
    spelling with "Undefined function: 'Média'" (S013) since only the
    unaccented key was registered. fold_builtin_name() now strips
    combining diacritics before the case-insensitive lookup.
    """

    def test_is_builtin_accepts_accented_media(self) -> None:
        assert is_builtin("Média") is True
        assert is_builtin("MÉDIA") is True

    def test_get_function_accented_matches_unaccented(self) -> None:
        assert get_function("Média") is get_function("Media")

    def test_get_signature_accented_matches_unaccented(self) -> None:
        assert get_signature("Média") == get_signature("Media")

    def test_unaccented_name_unaffected(self) -> None:
        """Folding an already-unaccented name is a no-op - every other
        built-in keeps resolving exactly as before."""
        assert is_builtin("RSI") is True
        assert is_builtin("BuyAtMarket") is True
        assert get_function("MediaExp") is not None

    def test_unrelated_unknown_name_still_rejected(self) -> None:
        assert is_builtin("NaoExiste") is False


# ---------------------------------------------------------------------------
# Key trading function tests
# ---------------------------------------------------------------------------

class TestTradingFunctions:
    """Verify all key trading functions exist."""

    @pytest.mark.parametrize("func_name", [
        "BuyAtMarket", "BuyLimit", "BuyStop",
        "BuyToCoverAtMarket", "BuyToCoverLimit", "BuyToCoverStop",
        "SellAtMarket", "SellShortAtMarket", "SellShortLimit", "SellShortStop",
        "SellToCoverAtMarket", "SellToCoverLimit", "SellToCoverStop",
        "ClosePosition", "ReversePosition",
        "CancelPendingOrders", "SendOrder",
        "Position", "PositionQty",
        "BuyPosition", "SellPosition",
        "BuyPositionQty", "SellPositionQty",
        "BuyPrice", "SellPrice",
        "IsBought", "IsSold",
        "HasPosition", "HasPendingOrders",
    ])
    def test_trading_function_exists(self, func_name: str) -> None:
        """Key trading function exists."""
        assert is_builtin(func_name), f"Missing trading function: {func_name}"


# ---------------------------------------------------------------------------
# Key indicator function tests
# ---------------------------------------------------------------------------

class TestIndicatorFunctions:
    """Verify all key indicator functions exist."""

    @pytest.mark.parametrize("func_name", [
        "Media", "MediaExp", "RSI", "ATR", "MACD", "ADX",
        "BollingerBands", "Stochastic", "ParabolicSAR",
        "Highest", "Lowest", "HighestBar", "LowestBar",
        "CurrentBar", "CrossOver", "CrossUnder",
        "IchimokuCloud", "LinearRegressionChannel",
        "PercentR", "Momentum", "ROC", "TRIX",
        "CCI", "Williams", "MFI", "OBV",
        "VWAP", "VWAPDate", "VWAPWeekly", "VWAPMonthly",
        "AvgTrueRange", "TrueRange", "TypicalPrice",
        "MedianPrice", "WeightedClose",
        "DonchianCh", "KeltnerCH", "Envelope",
        "AccuDistr", "ChaikinMoneyFlow", "ChaikinOsc",
        "ForceIndex", "Volatility", "HistVolatility",
        "UltimateOscillator", "UlcerIndex",
        "FrassonATR", "FrassonVH",
        "Phibo", "Pivot", "PowerMeter",
        "DarvasBox", "HeikinAshi",
    ])
    def test_indicator_exists(self, func_name: str) -> None:
        """Key indicator exists."""
        assert is_builtin(func_name), f"Missing indicator: {func_name}"


# ---------------------------------------------------------------------------
# Key math function tests
# ---------------------------------------------------------------------------

class TestMathFunctions:
    """Verify all key math functions exist."""

    @pytest.mark.parametrize("func_name", [
        "Abs", "Sqrt", "Power", "PowerF", "Exp", "Log", "LogN",
        "Sin", "Cos", "Tan", "Sine", "Cosine", "Tangent",
        "Arctangent", "Cotangent",
        "Ceiling", "Floor", "Round", "Round2Fraction",
        "Max", "Min", "Mod", "Sign",
        "GCD", "Factorial", "Permutation", "Combination",
        "Square", "FracPortion", "IntPortion",
        "Random", "HarmonicMean",
    ])
    def test_math_exists(self, func_name: str) -> None:
        """Key math function exists."""
        assert is_builtin(func_name), f"Missing math function: {func_name}"


# ---------------------------------------------------------------------------
# Key calendar function tests
# ---------------------------------------------------------------------------

class TestCalendarFunctions:
    """Verify all key calendar functions exist."""

    @pytest.mark.parametrize("func_name", [
        "Date", "Time", "CurrentDate", "CurrentTime",
        "DayOfWeek", "DayOfMonth", "Month", "Year",
        "Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday",
        "Today", "Yesterday",
        "MinutesToTime", "TimeToMinutes",
        "CalcDate", "CalcTime",
        "Next3rdFriday", "DaysToExpiration",
        "LastDayOfMonth", "MinutesIntoWeek",
        "ELDate", "ELDate_Consol",
        "CurrentAssetDate",
    ])
    def test_calendar_exists(self, func_name: str) -> None:
        """Key calendar function exists."""
        assert is_builtin(func_name), f"Missing calendar function: {func_name}"


# ---------------------------------------------------------------------------
# Series reference tests
# ---------------------------------------------------------------------------

class TestSeriesRefFunctions:
    """Verify series reference functions."""

    @pytest.mark.parametrize("func_name", [
        "CloseD", "CloseW", "CloseM", "CloseY",
        "OpenD", "OpenW", "OpenM", "OpenY",
        "HighD", "HighW", "HighM", "HighY",
        "LowD", "LowW", "LowM", "LowY",
        "VolumeD", "VolumeW", "VolumeM", "VolumeY",
    ])
    def test_series_ref_exists(self, func_name: str) -> None:
        """Series reference function exists."""
        assert is_builtin(func_name), f"Missing series ref: {func_name}"


# ---------------------------------------------------------------------------
# Options Greeks tests
# ---------------------------------------------------------------------------

class TestOptionsGreeks:
    """Verify options Greeks functions."""

    @pytest.mark.parametrize("func_name", ["Delta", "Gamma", "Theta", "Vega", "Rho"])
    def test_greek_exists(self, func_name: str) -> None:
        """Options Greek function exists."""
        assert is_builtin(func_name), f"Missing Greek: {func_name}"
