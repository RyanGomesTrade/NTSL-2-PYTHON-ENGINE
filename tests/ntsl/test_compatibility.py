"""Tests for the NTSL Compatibility Layer (Sprint 11.8)."""
from __future__ import annotations

import pytest

from engine.ntsl.compatibility import (
    CompatibilityFeature,
    CompatibilityIssue,
    CompatibilityMatrix,
    CompatibilityReport,
    CompatibilityValidator,
    SupportLevel,
    UnsupportedFeatureError,
    get_matrix,
)
from engine.ntsl.tokens import SourcePosition


# ---------------------------------------------------------------------------
# SupportLevel tests
# ---------------------------------------------------------------------------

class TestSupportLevel:
    """Tests for the SupportLevel enum."""

    def test_values(self) -> None:
        """SupportLevel has expected values."""
        assert SupportLevel.FULL.value == "full"
        assert SupportLevel.PARTIAL.value == "partial"
        assert SupportLevel.UNSUPPORTED.value == "unsupported"

    def test_all_levels(self) -> None:
        """All expected levels exist."""
        levels = {SupportLevel.FULL, SupportLevel.PARTIAL,
                  SupportLevel.UNSUPPORTED, SupportLevel.PLANNED,
                  SupportLevel.NOT_APPLICABLE}
        assert len(levels) == 5


# ---------------------------------------------------------------------------
# CompatibilityMatrix tests
# ---------------------------------------------------------------------------

class TestCompatibilityMatrix:
    """Tests for the compatibility matrix."""

    def test_matrix_has_features(self) -> None:
        """Matrix contains features."""
        matrix = CompatibilityMatrix()
        assert len(matrix.all_features()) > 50

    def test_matrix_has_categories(self) -> None:
        """Matrix contains expected categories."""
        matrix = CompatibilityMatrix()
        cats = set(matrix.all_categories())
        expected = {"syntax", "types", "declarations", "operators",
                    "trading", "indicators", "plotting", "calendar",
                    "series_ref", "multi_asset", "execution", "constants"}
        assert expected.issubset(cats)

    def test_get_feature(self) -> None:
        """get returns a feature by name."""
        matrix = CompatibilityMatrix()
        feat = matrix.get("if-then-else")
        assert feat is not None
        assert feat.name == "if-then-else"
        assert feat.level == SupportLevel.FULL

    def test_get_nonexistent_feature(self) -> None:
        """get returns None for unknown feature."""
        matrix = CompatibilityMatrix()
        assert matrix.get("nonexistent") is None

    def test_features_by_category(self) -> None:
        """features_by_category returns features in a category."""
        matrix = CompatibilityMatrix()
        syntax = matrix.features_by_category("syntax")
        assert len(syntax) > 5
        assert all(f.category == "syntax" for f in syntax)

    def test_supported_features(self) -> None:
        """supported_features returns FULL features."""
        matrix = CompatibilityMatrix()
        supported = matrix.supported_features()
        assert len(supported) > 30
        assert all(f.level == SupportLevel.FULL for f in supported)

    def test_partial_features(self) -> None:
        """partial_features returns PARTIAL features."""
        matrix = CompatibilityMatrix()
        partial = matrix.partial_features()
        assert len(partial) > 0
        assert all(f.level == SupportLevel.PARTIAL for f in partial)

    def test_unsupported_features(self) -> None:
        """unsupported_features returns UNSUPPORTED features."""
        matrix = CompatibilityMatrix()
        unsupported = matrix.unsupported_features()
        assert len(unsupported) > 0
        assert all(f.level == SupportLevel.UNSUPPORTED for f in unsupported)

    def test_summary(self) -> None:
        """summary returns counts by support level."""
        matrix = CompatibilityMatrix()
        summary = matrix.summary()
        assert "full" in summary
        assert "partial" in summary
        assert "unsupported" in summary
        assert summary["full"] > 30

    def test_key_syntax_features_full(self) -> None:
        """Key syntax features are fully supported."""
        matrix = CompatibilityMatrix()
        for name in ["if-then-else", "for-to-do", "for-downto-do",
                      "while-do", "repeat-until", "begin-end-block",
                      "assignment", "comments"]:
            feat = matrix.get(name)
            assert feat is not None, f"Missing feature: {name}"
            assert feat.level == SupportLevel.FULL, f"{name} is {feat.level}, expected FULL"

    def test_key_type_features(self) -> None:
        """Key types are fully supported."""
        matrix = CompatibilityMatrix()
        for name in ["type-float", "type-integer", "type-boolean", "type-serie"]:
            feat = matrix.get(name)
            assert feat is not None
            assert feat.level == SupportLevel.FULL

    def test_key_trading_features_full(self) -> None:
        """Key trading features are fully supported."""
        matrix = CompatibilityMatrix()
        for name in ["buy-at-market", "sell-at-market", "sell-short",
                      "buy-to-cover", "sell-to-cover", "close-position",
                      "reverse-position", "position-info"]:
            feat = matrix.get(name)
            assert feat is not None
            assert feat.level == SupportLevel.FULL

    def test_key_indicator_features_full(self) -> None:
        """Key indicators are fully supported."""
        matrix = CompatibilityMatrix()
        for name in ["ind-moving-average", "ind-rsi", "ind-macd",
                      "ind-bollinger", "ind-atr", "ind-adx",
                      "ind-stochastic", "ind-crossover",
                      "ind-highest-lowest", "ind-ichimoku",
                      "ind-parabolic-sar"]:
            feat = matrix.get(name)
            assert feat is not None
            assert feat.level == SupportLevel.FULL

    def test_block_builder_unsupported(self) -> None:
        """Block Builder is unsupported."""
        matrix = CompatibilityMatrix()
        feat = matrix.get("block-builder")
        assert feat is not None
        assert feat.level == SupportLevel.UNSUPPORTED

    def test_screening_unsupported(self) -> None:
        """Screening is unsupported."""
        matrix = CompatibilityMatrix()
        feat = matrix.get("screening")
        assert feat is not None
        assert feat.level == SupportLevel.UNSUPPORTED

    def test_multi_asset_partial(self) -> None:
        """Multi-asset is partially supported."""
        matrix = CompatibilityMatrix()
        feat = matrix.get("asset-declaration")
        assert feat is not None
        assert feat.level == SupportLevel.PARTIAL

    def test_partial_features_have_limitations(self) -> None:
        """Partial features document their limitations."""
        matrix = CompatibilityMatrix()
        for feat in matrix.partial_features():
            assert len(feat.limitations) > 0, f"{feat.name} has no limitations documented"

    def test_unsupported_have_migration_notes(self) -> None:
        """Unsupported features have migration notes."""
        matrix = CompatibilityMatrix()
        for feat in matrix.unsupported_features():
            assert feat.migration_note, f"{feat.name} has no migration note"


# ---------------------------------------------------------------------------
# UnsupportedFeatureError tests
# ---------------------------------------------------------------------------

class TestUnsupportedFeatureError:
    """Tests for UnsupportedFeatureError."""

    def test_error_message(self) -> None:
        """Error message includes feature name."""
        err = UnsupportedFeatureError(
            feature="block-builder",
            message="Block Builder is a GUI feature",
        )
        assert "block-builder" in str(err)
        assert "Block Builder is a GUI feature" in str(err)

    def test_error_with_suggestion(self) -> None:
        """Error includes suggestion."""
        err = UnsupportedFeatureError(
            feature="screening",
            message="Screening requires GUI",
            suggestion="Use South Krenak REST API",
        )
        assert "Use South Krenak REST API" in str(err)

    def test_error_with_position(self) -> None:
        """Error includes position info."""
        err = UnsupportedFeatureError(
            feature="test",
            message="msg",
            position=SourcePosition(line=5, column=10),
        )
        assert "line 5" in str(err)
        assert "col 10" in str(err)


# ---------------------------------------------------------------------------
# CompatibilityValidator tests
# ---------------------------------------------------------------------------

class TestCompatibilityValidator:
    """Tests for the compatibility validator."""

    def test_validate_clean_source(self) -> None:
        """Clean source has no issues."""
        validator = CompatibilityValidator()
        report = validator.validate("var x : Float; begin x := 1; end")
        assert not report.has_errors

    def test_validate_unsupported_pattern(self) -> None:
        """Source with BlockBuilder triggers error."""
        validator = CompatibilityValidator()
        report = validator.validate("// BlockBuilder strategy\nbegin end")
        assert report.has_errors
        assert any("block-builder" in i.feature.name for i in report.errors)

    def test_validate_returns_report(self) -> None:
        """validate returns a CompatibilityReport."""
        validator = CompatibilityValidator()
        report = validator.validate("begin end")
        assert isinstance(report, CompatibilityReport)

    def test_report_has_feature_count(self) -> None:
        """Report has non-zero feature count."""
        validator = CompatibilityValidator()
        report = validator.validate("begin end")
        assert report.feature_count > 50

    def test_report_coverage_percent(self) -> None:
        """Report coverage is > 90%."""
        validator = CompatibilityValidator()
        report = validator.validate("begin end")
        assert report.coverage_percent > 90.0


# ---------------------------------------------------------------------------
# CompatibilityReport tests
# ---------------------------------------------------------------------------

class TestCompatibilityReport:
    """Tests for CompatibilityReport."""

    def test_empty_report(self) -> None:
        """Empty report has no errors."""
        report = CompatibilityReport()
        assert not report.has_errors
        assert not report.has_warnings

    def test_coverage_zero_when_no_features(self) -> None:
        """Coverage is 0 when no features."""
        report = CompatibilityReport()
        assert report.coverage_percent == 0.0

    def test_format_output(self) -> None:
        """Format produces readable output."""
        report = CompatibilityReport(
            feature_count=60,
            supported_count=50,
            partial_count=10,
            unsupported_count=3,
        )
        formatted = report.format()
        assert "NTSL Compatibility Report" in formatted
        assert "60" in formatted
        assert "Coverage" in formatted


# ---------------------------------------------------------------------------
# Module-level singleton tests
# ---------------------------------------------------------------------------

class TestGetMatrix:
    """Tests for the get_matrix singleton."""

    def test_returns_matrix(self) -> None:
        """get_matrix returns a CompatibilityMatrix."""
        matrix = get_matrix()
        assert isinstance(matrix, CompatibilityMatrix)

    def test_singleton(self) -> None:
        """get_matrix returns the same instance."""
        m1 = get_matrix()
        m2 = get_matrix()
        assert m1 is m2
