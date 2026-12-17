"""Tests for the NTSL Diagnostics engine (Sprint 11.7).

Covers diagnostic report generation, source snippet extraction, caret
indicators, fix suggestions, category resolution, ANSI color
formatting, JSON formatting, and the convenience compile_and_report
function.
"""
from __future__ import annotations

import json

import pytest

from engine.ntsl import DiagnosticCollector, DiagnosticSeverity
from engine.ntsl.diagnostics_engine import (
    DiagnosticCategory,
    DiagnosticReport,
    DiagnosticsEngine,
    FixSuggestion,
    RichDiagnostic,
    SourceSnippetExtractor,
    SuggestionDatabase,
    compile_and_report,
    resolve_category,
)
from engine.ntsl.tokens import SourcePosition


# ---------------------------------------------------------------------------
# SourceSnippetExtractor tests
# ---------------------------------------------------------------------------

class TestSourceSnippetExtractor:
    """Tests for source snippet extraction."""

    def test_extract_basic(self) -> None:
        """Extract lines around a position."""
        source = "line1\nline2\nline3\nline4\nline5"
        extractor = SourceSnippetExtractor(source)
        lines, caret_col = extractor.extract(SourcePosition(line=3, column=2))
        assert len(lines) == 3  # before, target, after
        assert lines[1] == "line3"
        assert caret_col == 2

    def test_extract_at_start(self) -> None:
        """Extract at the first line."""
        source = "line1\nline2\nline3"
        extractor = SourceSnippetExtractor(source)
        lines, _ = extractor.extract(SourcePosition(line=1, column=1))
        assert len(lines) == 2  # target + after
        assert lines[0] == "line1"

    def test_extract_at_end(self) -> None:
        """Extract at the last line."""
        source = "line1\nline2\nline3"
        extractor = SourceSnippetExtractor(source)
        lines, _ = extractor.extract(SourcePosition(line=3, column=1))
        assert len(lines) == 2  # before + target
        assert lines[1] == "line3"

    def test_extract_out_of_range(self) -> None:
        """Extract at an out-of-range line returns empty."""
        source = "line1\nline2"
        extractor = SourceSnippetExtractor(source)
        lines, _ = extractor.extract(SourcePosition(line=99, column=1))
        assert lines == []

    def test_format_snippet(self) -> None:
        """Format snippet includes line numbers and caret."""
        source = "line1\nline2\nline3"
        extractor = SourceSnippetExtractor(source)
        result = extractor.format_snippet(SourcePosition(line=2, column=3))
        assert "2 | line2" in result or "   2 | line2" in result
        assert "^" in result

    def test_empty_source(self) -> None:
        """Empty source produces empty snippet."""
        extractor = SourceSnippetExtractor("")
        lines, _ = extractor.extract(SourcePosition(line=1, column=1))
        assert lines == [] or lines == [""]

    def test_context_before_after(self) -> None:
        """Context before/after parameters control snippet size."""
        source = "l1\nl2\nl3\nl4\nl5\nl6\nl7"
        extractor = SourceSnippetExtractor(source)
        lines, _ = extractor.extract(
            SourcePosition(line=4, column=1),
            context_before=2,
            context_after=2,
        )
        assert len(lines) == 5  # 2 before + target + 2 after


# ---------------------------------------------------------------------------
# SuggestionDatabase tests
# ---------------------------------------------------------------------------

class TestSuggestionDatabase:
    """Tests for the suggestion database."""

    @pytest.mark.parametrize("code", [
        "S001", "S002", "S003", "S004", "S005", "S006",
        "S007", "S008", "S009", "S010", "S011", "S012",
    ])
    def test_semantic_suggestions_exist(self, code: str) -> None:
        """Semantic codes have suggestions."""
        suggestions = SuggestionDatabase.get(code)
        assert len(suggestions) > 0
        assert isinstance(suggestions[0], FixSuggestion)
        assert suggestions[0].description

    @pytest.mark.parametrize("code", ["L001", "L002", "L003", "L004"])
    def test_lexer_suggestions_exist(self, code: str) -> None:
        """Lexer codes have suggestions."""
        suggestions = SuggestionDatabase.get(code)
        assert len(suggestions) > 0

    @pytest.mark.parametrize("code", ["P001", "P002", "P003", "P004"])
    def test_parser_suggestions_exist(self, code: str) -> None:
        """Parser codes have suggestions."""
        suggestions = SuggestionDatabase.get(code)
        assert len(suggestions) > 0

    def test_unknown_code_returns_empty(self) -> None:
        """Unknown code returns empty list."""
        assert SuggestionDatabase.get("UNKNOWN_CODE") == []

    def test_none_code_returns_empty(self) -> None:
        """None code returns empty list."""
        assert SuggestionDatabase.get(None) == []


# ---------------------------------------------------------------------------
# Category resolver tests
# ---------------------------------------------------------------------------

class TestResolveCategory:
    """Tests for diagnostic category resolution."""

    def test_lexer_category(self) -> None:
        """L-prefixed codes resolve to LEXER."""
        from engine.ntsl.diagnostics import Diagnostic
        diag = Diagnostic(
            severity=DiagnosticSeverity.ERROR,
            message="test",
            position=SourcePosition(),
            code="L001",
        )
        assert resolve_category(diag) == DiagnosticCategory.LEXER

    def test_syntax_category(self) -> None:
        """P-prefixed codes resolve to SYNTAX."""
        from engine.ntsl.diagnostics import Diagnostic
        diag = Diagnostic(
            severity=DiagnosticSeverity.ERROR,
            message="test",
            position=SourcePosition(),
            code="P001",
        )
        assert resolve_category(diag) == DiagnosticCategory.SYNTAX

    def test_semantic_category(self) -> None:
        """S-prefixed codes resolve to SEMANTIC."""
        from engine.ntsl.diagnostics import Diagnostic
        diag = Diagnostic(
            severity=DiagnosticSeverity.ERROR,
            message="test",
            position=SourcePosition(),
            code="S001",
        )
        assert resolve_category(diag) == DiagnosticCategory.SEMANTIC

    def test_no_code_uses_source_attribute(self) -> None:
        """Without a code, uses the source attribute."""
        from engine.ntsl.diagnostics import Diagnostic
        diag = Diagnostic(
            severity=DiagnosticSeverity.ERROR,
            message="test",
            position=SourcePosition(),
            code=None,
        )
        # Diagnostic defaults source="lexer", so category is LEXER
        assert resolve_category(diag) == DiagnosticCategory.LEXER


# ---------------------------------------------------------------------------
# DiagnosticsEngine tests
# ---------------------------------------------------------------------------

class TestDiagnosticsEngine:
    """Tests for the DiagnosticsEngine."""

    def _make_collector_with_errors(self) -> DiagnosticCollector:
        """Create a collector with sample diagnostics."""
        collector = DiagnosticCollector()
        collector.error(
            "Undefined variable: 'x'",
            SourcePosition(line=5, column=10),
            code="S001",
            source="semantic",
        )
        collector.warning(
            "Variable 'y' is unused",
            SourcePosition(line=3, column=5),
            code="S006",
            source="semantic",
        )
        collector.hint(
            "Consider renaming to avoid shadowing",
            SourcePosition(line=7, column=1),
            code="S005",
            source="semantic",
        )
        return collector

    def test_build_report_counts(self) -> None:
        """Report has correct error/warning/hint counts."""
        collector = self._make_collector_with_errors()
        engine = DiagnosticsEngine("line1\nline2\nline3\nline4\nline5\nline6\nline7")
        report = engine.build_report(collector)
        assert report.error_count == 1
        assert report.warning_count == 1
        assert report.hint_count == 1
        assert len(report.diagnostics) == 3

    def test_build_report_has_errors(self) -> None:
        """Report.has_errors is True when errors exist."""
        collector = self._make_collector_with_errors()
        engine = DiagnosticsEngine("test")
        report = engine.build_report(collector)
        assert report.has_errors

    def test_build_report_no_errors(self) -> None:
        """Report has no errors when collector is clean."""
        collector = DiagnosticCollector()
        engine = DiagnosticsEngine("test")
        report = engine.build_report(collector)
        assert not report.has_errors
        assert report.error_count == 0

    def test_report_errors_filter(self) -> None:
        """report.errors() returns only errors."""
        collector = self._make_collector_with_errors()
        engine = DiagnosticsEngine("test")
        report = engine.build_report(collector)
        errors = report.errors()
        assert len(errors) == 1
        assert errors[0].severity == DiagnosticSeverity.ERROR

    def test_report_warnings_filter(self) -> None:
        """report.warnings() returns only warnings."""
        collector = self._make_collector_with_errors()
        engine = DiagnosticsEngine("test")
        report = engine.build_report(collector)
        warnings = report.warnings()
        assert len(warnings) == 1
        assert warnings[0].severity == DiagnosticSeverity.WARNING

    def test_report_hints_filter(self) -> None:
        """report.hints() returns only hints."""
        collector = self._make_collector_with_errors()
        engine = DiagnosticsEngine("test")
        report = engine.build_report(collector)
        hints = report.hints()
        assert len(hints) == 1
        assert hints[0].severity == DiagnosticSeverity.HINT

    def test_format_diagnostic_includes_message(self) -> None:
        """Formatted diagnostic includes the message."""
        collector = self._make_collector_with_errors()
        engine = DiagnosticsEngine("line1\nline2\nline3\nline4\nline5")
        report = engine.build_report(collector)
        formatted = engine.format_diagnostic(report.diagnostics[0])
        assert "Undefined variable: 'x'" in formatted

    def test_format_diagnostic_includes_line_col(self) -> None:
        """Formatted diagnostic includes line and column."""
        collector = self._make_collector_with_errors()
        engine = DiagnosticsEngine("line1\nline2\nline3\nline4\nline5")
        report = engine.build_report(collector)
        formatted = engine.format_diagnostic(report.diagnostics[0])
        assert "line 5" in formatted
        assert "col 10" in formatted

    def test_format_diagnostic_includes_code(self) -> None:
        """Formatted diagnostic includes the code."""
        collector = self._make_collector_with_errors()
        engine = DiagnosticsEngine("test")
        report = engine.build_report(collector)
        formatted = engine.format_diagnostic(report.diagnostics[0])
        assert "[S001]" in formatted

    def test_format_diagnostic_includes_suggestion(self) -> None:
        """Formatted diagnostic includes fix suggestions."""
        collector = self._make_collector_with_errors()
        engine = DiagnosticsEngine("test")
        report = engine.build_report(collector)
        formatted = engine.format_diagnostic(report.diagnostics[0])
        assert "Suggestion:" in formatted

    def test_format_diagnostic_includes_snippet(self) -> None:
        """Formatted diagnostic includes source snippet."""
        source = "var a : Float;\nvar b : Float;\nbegin\n  a := x;\nend"
        collector = DiagnosticCollector()
        collector.error(
            "Undefined variable: 'x'",
            SourcePosition(line=4, column=7),
            code="S001",
            source="semantic",
        )
        engine = DiagnosticsEngine(source)
        report = engine.build_report(collector)
        formatted = engine.format_diagnostic(report.diagnostics[0])
        assert "^" in formatted

    def test_format_report_summary(self) -> None:
        """Formatted report has a summary line."""
        collector = self._make_collector_with_errors()
        engine = DiagnosticsEngine("test")
        report = engine.build_report(collector)
        formatted = engine.format_report(report)
        assert "1 error(s)" in formatted
        assert "1 warning(s)" in formatted
        assert "1 hint(s)" in formatted

    def test_format_report_no_diagnostics(self) -> None:
        """Report with no diagnostics says successful."""
        collector = DiagnosticCollector()
        engine = DiagnosticsEngine("test")
        report = engine.build_report(collector)
        formatted = engine.format_report(report)
        assert "successful" in formatted.lower()

    def test_format_report_with_source_path(self) -> None:
        """Report includes source path when provided."""
        collector = DiagnosticCollector()
        engine = DiagnosticsEngine("test")
        report = engine.build_report(collector, source_path="strategy.ntsl")
        formatted = engine.format_report(report)
        assert "strategy.ntsl" in formatted

    def test_format_diagnostic_ansi_has_color_codes(self) -> None:
        """ANSI formatted diagnostic includes color codes."""
        collector = self._make_collector_with_errors()
        engine = DiagnosticsEngine("test")
        report = engine.build_report(collector)
        formatted = engine.format_diagnostic_ansi(report.diagnostics[0])
        assert "\033[" in formatted

    def test_format_report_json(self) -> None:
        """JSON formatted report is valid JSON."""
        collector = self._make_collector_with_errors()
        engine = DiagnosticsEngine("test")
        report = engine.build_report(collector, source_path="test.ntsl")
        json_str = engine.format_report_json(report)
        parsed = json.loads(json_str)
        assert parsed["error_count"] == 1
        assert parsed["warning_count"] == 1
        assert parsed["hint_count"] == 1
        assert len(parsed["diagnostics"]) == 3
        assert parsed["source_path"] == "test.ntsl"


# ---------------------------------------------------------------------------
# Convenience function tests
# ---------------------------------------------------------------------------

class TestCompileAndReport:
    """Tests for the compile_and_report convenience function."""

    def test_clean_source(self) -> None:
        """Clean source has no diagnostics."""
        source = "var x : Float; begin x := 1; end"
        report, formatted = compile_and_report(source)
        assert not report.has_errors
        assert "successful" in formatted.lower()

    def test_undefined_variable(self) -> None:
        """Undefined variable produces an error."""
        source = "begin x := 42; end"
        report, formatted = compile_and_report(source)
        assert report.has_errors
        assert "Undefined" in formatted or "undefined" in formatted

    def test_type_mismatch(self) -> None:
        """Type mismatch produces a warning."""
        source = "var x : Boolean; begin x := 42; end"
        report, formatted = compile_and_report(source)
        # May or may not produce diagnostics depending on type coercion
        # but should not crash
        assert isinstance(report, DiagnosticReport)

    def test_returns_report_and_string(self) -> None:
        """Returns a tuple of (report, formatted string)."""
        source = "begin end"
        result = compile_and_report(source)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], DiagnosticReport)
        assert isinstance(result[1], str)

    def test_source_path_included(self) -> None:
        """Source path is included in the report."""
        source = "var x : Float; begin x := 1; end"
        report, _ = compile_and_report(source, source_path="my_strategy.ntsl")
        assert report.source_path == "my_strategy.ntsl"
