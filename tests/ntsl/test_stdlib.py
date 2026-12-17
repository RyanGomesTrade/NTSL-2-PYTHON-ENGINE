"""Tests for the NTSL Standard Library (Sprint 11.5).

Covers function registry completeness, category coverage, signature
correctness, lookup functions, and integration with the semantic
analyzer.
"""
from __future__ import annotations

import pytest

from engine.ntsl import (
    FunctionSignature,
    Lexer,
    NTSLType,
    Parser,
    SemanticAnalyzer,
    STDLIB_REGISTRY,
    STDLIB_SIGNATURES,
    StdLibFunction,
    TypeKind,
    function_count,
    functions_by_category,
    get_function,
    get_signature,
    is_builtin,
)


# ---------------------------------------------------------------------------
# Registry completeness tests
# ---------------------------------------------------------------------------

class TestRegistryCompleteness:
    """Tests for the standard library registry."""

    @pytest.mark.parametrize("name", [
        "buyatmarket", "sellatmarket", "buytocoveratmarket",
        "selltocoveratmarket", "buylimit", "sellshortlimit",
        "buystop", "selltocoverstop", "cancel pending orders",
        "closeposition", "reverseposition", "alert",
        "isbought", "issold", "hasposition", "haspending orders",
        "buyposition", "buyprice", "myprice",
    ])
    def test_trading_functions_registered(self, name: str) -> None:
        """Key trading functions are registered."""
        cleaned = name.replace(" ", "")
        assert cleaned in STDLIB_REGISTRY, f"'{cleaned}' not in registry"

    @pytest.mark.parametrize("name", [
        "plot", "plot2", "plot3", "plotn", "noplot",
        "paintbar", "paintvar", "setplotcolor", "setplotstyle",
        "setplottype", "setplotwidth", "getplotcolor",
        "horizontalline", "verticalline", "rgb", "consolelog",
    ])
    def test_plotting_functions_registered(self, name: str) -> None:
        """Key plotting functions are registered."""
        assert name in STDLIB_REGISTRY, f"'{name}' not in registry"

    @pytest.mark.parametrize("name", [
        "abs", "sqrt", "square", "ceiling", "floor", "round",
        "exp", "expvalue", "log", "logn", "sign", "neg",
        "cos", "sin", "sine", "tangent", "cosine", "arctangent",
        "cotangent", "factorial", "fracportion", "intportion",
    ])
    def test_math_functions_registered(self, name: str) -> None:
        """Key math functions are registered."""
        assert name in STDLIB_REGISTRY, f"'{name}' not in registry"

    @pytest.mark.parametrize("name", [
        "media", "mediaexp", "xaverage", "waverage", "vwma", "vwap",
        "rsi", "ifr", "macd", "bollingerbands", "atr", "avgtruerange",
        "adx", "cci", "mfi", "obv", "highest", "lowest",
        "cum", "summation", "stddevs", "volatility",
        "momentum", "mom", "roc", "trix", "stochastic",
    ])
    def test_indicator_functions_registered(self, name: str) -> None:
        """Key indicator functions are registered."""
        assert name in STDLIB_REGISTRY, f"'{name}' not in registry"

    @pytest.mark.parametrize("name", [
        "date", "time", "currentdate", "currenttime", "currentbar",
        "today", "yesterday", "dayofmonth", "dayofweek", "month", "year",
        "monday", "tuesday", "wednesday", "thursday", "friday",
        "saturday", "sunday", "calcdate", "calctime",
    ])
    def test_calendar_functions_registered(self, name: str) -> None:
        """Key calendar functions are registered."""
        assert name in STDLIB_REGISTRY, f"'{name}' not in registry"

    def test_at_least_100_functions_registered(self) -> None:
        """At least 100 built-in functions are registered."""
        assert function_count() >= 100

    def test_registry_has_all_expected_categories(self) -> None:
        """All expected function categories are present."""
        from engine.ntsl import all_categories
        cats = all_categories()
        assert "trading" in cats
        assert "plotting" in cats
        assert "math" in cats
        assert "indicator" in cats
        assert "calendar" in cats


# ---------------------------------------------------------------------------
# Signature correctness tests
# ---------------------------------------------------------------------------

class TestSignatureCorrectness:
    """Tests for function signature correctness."""

    def test_buyatmarket_signature(self) -> None:
        """BuyAtMarket has Float param, Void return."""
        sig = get_signature("BuyAtMarket")
        assert sig is not None
        assert sig.return_type.kind == TypeKind.VOID
        assert len(sig.parameters) == 1
        assert sig.parameters[0].kind == TypeKind.FLOAT

    def test_isbought_signature(self) -> None:
        """IsBought has no params, Boolean return."""
        sig = get_signature("IsBought")
        assert sig is not None
        assert sig.return_type.kind == TypeKind.BOOLEAN
        assert len(sig.parameters) == 0

    def test_media_signature(self) -> None:
        """Media has (Integer, Float) params, Float return."""
        sig = get_signature("Media")
        assert sig is not None
        assert sig.return_type.kind == TypeKind.FLOAT
        assert len(sig.parameters) == 2
        assert sig.parameters[0].kind == TypeKind.INTEGER
        assert sig.parameters[1].kind == TypeKind.FLOAT

    def test_rsi_signature(self) -> None:
        """RSI has (Integer, Integer) params, Float return."""
        sig = get_signature("RSI")
        assert sig is not None
        assert sig.return_type.kind == TypeKind.FLOAT
        assert len(sig.parameters) == 2

    def test_plot_signature(self) -> None:
        """Plot has (Float) param, Void return."""
        sig = get_signature("Plot")
        assert sig is not None
        assert sig.return_type.kind == TypeKind.VOID
        assert len(sig.parameters) == 1
        assert sig.parameters[0].kind == TypeKind.FLOAT

    def test_consolelog_signature(self) -> None:
        """ConsoleLog has (String, Integer) params, Void return."""
        sig = get_signature("ConsoleLog")
        assert sig is not None
        assert sig.return_type.kind == TypeKind.VOID
        assert len(sig.parameters) == 2
        assert sig.parameters[0].kind == TypeKind.STRING

    def test_buyposition_signature(self) -> None:
        """BuyPosition has no params, Integer return."""
        sig = get_signature("BuyPosition")
        assert sig is not None
        assert sig.return_type.kind == TypeKind.INTEGER

    def test_asset_signature(self) -> None:
        """Asset(Name,Feed) builds a multi-asset reference (
        manual NTSL (Nelogica) 4.4, e.g. ``const WDO = Asset("WDOFUT",
        feedBMF);``) - a String ticker+feed handle, not a bare Integer
        (fixed: the runtime returns a real AssetRef object usable via
        GetAsset/GetFeed/WDO.close, so String is the closest declared
        type, matching how CrossOver's Serie params already use String
        as a stand-in for a non-primitive runtime value)."""
        sig = get_signature("Asset")
        assert sig is not None
        assert sig.return_type.kind == TypeKind.STRING
        assert sig.parameters[0].kind == TypeKind.STRING

    def test_all_builtins_are_builtin(self) -> None:
        """All signatures in the registry have is_builtin=True."""
        for sig in STDLIB_SIGNATURES.values():
            assert sig.is_builtin


# ---------------------------------------------------------------------------
# Lookup function tests
# ---------------------------------------------------------------------------

class TestLookupFunctions:
    """Tests for stdlib lookup functions."""

    def test_get_function_case_insensitive(self) -> None:
        """get_function is case-insensitive."""
        assert get_function("RSI") is not None
        assert get_function("rsi") is not None
        assert get_function("Rsi") is not None

    def test_get_function_returns_none(self) -> None:
        """get_function returns None for unknown functions."""
        assert get_function("NonExistentFunction") is None

    def test_get_signature_case_insensitive(self) -> None:
        """get_signature is case-insensitive."""
        assert get_signature("PLOT") is not None
        assert get_signature("plot") is not None

    def test_is_builtin_true(self) -> None:
        """is_builtin returns True for known functions."""
        assert is_builtin("Plot")
        assert is_builtin("RSI")
        assert is_builtin("BuyAtMarket")

    def test_is_builtin_false(self) -> None:
        """is_builtin returns False for unknown functions."""
        assert not is_builtin("MyCustomFunc")
        assert not is_builtin("FooBar123")

    def test_functions_by_category(self) -> None:
        """functions_by_category returns functions in that category."""
        trading = functions_by_category("trading")
        assert len(trading) > 5
        for f in trading:
            assert f.category == "trading"

    def test_function_count_positive(self) -> None:
        """function_count returns a positive number."""
        assert function_count() > 0


# ---------------------------------------------------------------------------
# StdLibFunction dataclass tests
# ---------------------------------------------------------------------------

class TestStdLibFunction:
    """Tests for the StdLibFunction dataclass."""

    def test_stdlib_function_fields(self) -> None:
        """StdLibFunction has expected fields."""
        func = get_function("Plot")
        assert func is not None
        assert hasattr(func, "name")
        assert hasattr(func, "display_name")
        assert hasattr(func, "category")
        assert hasattr(func, "signature")
        assert hasattr(func, "description")

    def test_stdlib_function_is_frozen(self) -> None:
        """StdLibFunction is a frozen dataclass."""
        func = get_function("Plot")
        assert func is not None
        with pytest.raises((AttributeError, Exception)):
            func.name = "modified"  # type: ignore[misc]

    def test_display_name_preserves_case(self) -> None:
        """Display name preserves original casing."""
        # BuyAtMarket should have display_name with mixed case
        found = False
        for func in STDLIB_REGISTRY.values():
            if func.display_name == "BuyAtMarket":
                found = True
                break
        assert found, "BuyAtMarket display_name not found with correct case"


# ---------------------------------------------------------------------------
# Integration with semantic analyzer tests
# ---------------------------------------------------------------------------

class TestSemanticIntegration:
    """Tests for stdlib integration with the semantic analyzer."""

    def _analyze(self, source: str):
        """Analyze source and return diagnostics."""
        lexer = Lexer(source)
        tokens = lexer.tokenize()
        parser = Parser(tokens, lexer.diagnostics)
        ast = parser.parse_program()
        analyzer = SemanticAnalyzer(lexer.diagnostics)
        analyzer.analyze(ast)
        return analyzer.diagnostics

    def test_rsi_call_no_errors(self) -> None:
        """RSI call is resolved by the semantic analyzer via stdlib."""
        source = "var x : Float; begin x := RSI(9, 0); end"
        diags = self._analyze(source)
        assert not diags.has_errors()

    def test_media_call_no_errors(self) -> None:
        """Media call is resolved via stdlib."""
        source = "var x : Float; begin x := Media(20, Close); end"
        diags = self._analyze(source)
        assert not diags.has_errors()

    def test_atr_call_no_errors(self) -> None:
        """ATR call is resolved via stdlib."""
        source = "var x : Float; begin x := ATR(14, 0); end"
        diags = self._analyze(source)
        assert not diags.has_errors()

    def test_macd_call_no_errors(self) -> None:
        """MACD call is resolved via stdlib."""
        source = "var x : Float; begin x := MACD(26, 12, 9); end"
        diags = self._analyze(source)
        assert not diags.has_errors()

    def test_plot_call_no_errors(self) -> None:
        """Plot call is resolved via stdlib."""
        source = "var x : Float; begin x := 1.5; Plot(x); end"
        diags = self._analyze(source)
        assert not diags.has_errors()

    def test_bollingerbands_call_no_errors(self) -> None:
        """BollingerBands call is resolved via stdlib."""
        source = "var x : Float; begin x := BollingerBands(2.0, 20, 0); end"
        diags = self._analyze(source)
        assert not diags.has_errors()
