"""NTSL Diagnostics engine (Sprint 11.7).

Aggregates, formats, and renders compiler diagnostics from all
compilation stages (lexer, parser, semantic analyzer).  Produces
human-readable error messages with source snippets, line/column
information, caret indicators, and optional fix suggestions.

The diagnostics engine is the final reporting layer.  It takes a
:class:`DiagnosticCollector` populated by the earlier stages and
produces a structured :class:`DiagnosticReport` that can be rendered
as plain text, ANSI color, or JSON.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

from .diagnostics import Diagnostic, DiagnosticCollector, DiagnosticSeverity
from .tokens import SourcePosition


# ---------------------------------------------------------------------------
# Diagnostic categories
# ---------------------------------------------------------------------------

class DiagnosticCategory(str, Enum):
    """Broad category of a diagnostic.

    Attributes:
        LEXER: Tokenizer errors (invalid characters, malformed strings).
        SYNTAX: Parser errors (unexpected tokens, missing delimiters).
        SEMANTIC: Type/Scope errors (undefined symbols, type mismatches).
        STYLE: Style/convention warnings (naming, formatting).
        PERFORMANCE: Performance-related hints.
        COMPATIBILITY: Cross-version compatibility warnings.
    """

    LEXER = "lexer"
    SYNTAX = "syntax"
    SEMANTIC = "semantic"
    STYLE = "style"
    PERFORMANCE = "performance"
    COMPATIBILITY = "compatibility"


# ---------------------------------------------------------------------------
# Fix suggestion
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FixSuggestion:
    """A suggested fix for a diagnostic.

    Attributes:
        description: Human-readable description of the fix.
        replacement: Optional replacement text.
        start_line: Start line of the region to replace (1-based).
        start_col: Start column of the region to replace (1-based).
        end_line: End line of the region (1-based).
        end_col: End column of the region (1-based).
    """

    description: str
    replacement: str = ""
    start_line: int = 0
    start_col: int = 0
    end_line: int = 0
    end_col: int = 0


# ---------------------------------------------------------------------------
# Rich diagnostic
# ---------------------------------------------------------------------------

@dataclass
class RichDiagnostic:
    """A diagnostic enriched with source context and fix suggestions.

    Attributes:
        base: The original :class:`Diagnostic`.
        category: The :class:`DiagnosticCategory`.
        source_lines: Surrounding source lines for context.
        caret_col: Column position of the caret indicator (1-based).
        suggestions: List of :class:`FixSuggestion`.
    """

    base: Diagnostic
    category: DiagnosticCategory
    source_lines: List[str] = field(default_factory=list)
    caret_col: int = 1
    suggestions: List[FixSuggestion] = field(default_factory=list)

    @property
    def severity(self) -> DiagnosticSeverity:
        """The severity of this diagnostic."""
        return self.base.severity

    @property
    def message(self) -> str:
        """The diagnostic message."""
        return self.base.message

    @property
    def position(self) -> SourcePosition:
        """The source position."""
        return self.base.position

    @property
    def code(self) -> Optional[str]:
        """The diagnostic code (e.g., 'L001', 'P012', 'S005')."""
        return self.base.code


# ---------------------------------------------------------------------------
# Diagnostic report
# ---------------------------------------------------------------------------

@dataclass
class DiagnosticReport:
    """A complete diagnostic report for a compilation.

    Attributes:
        diagnostics: List of :class:`RichDiagnostic`.
        error_count: Number of error-severity diagnostics.
        warning_count: Number of warning-severity diagnostics.
        hint_count: Number of hint-severity diagnostics.
        source_path: Optional source file path.
    """

    diagnostics: List[RichDiagnostic] = field(default_factory=list)
    error_count: int = 0
    warning_count: int = 0
    hint_count: int = 0
    source_path: Optional[str] = None

    @property
    def has_errors(self) -> bool:
        """True if there are any error-severity diagnostics."""
        return self.error_count > 0

    @property
    def has_warnings(self) -> bool:
        """True if there are any warnings."""
        return self.warning_count > 0

    def errors(self) -> List[RichDiagnostic]:
        """Return only error-severity diagnostics."""
        return [d for d in self.diagnostics if d.severity == DiagnosticSeverity.ERROR]

    def warnings(self) -> List[RichDiagnostic]:
        """Return only warning-severity diagnostics."""
        return [d for d in self.diagnostics if d.severity == DiagnosticSeverity.WARNING]

    def hints(self) -> List[RichDiagnostic]:
        """Return only hint-severity diagnostics."""
        return [d for d in self.diagnostics if d.severity == DiagnosticSeverity.HINT]


# ---------------------------------------------------------------------------
# Source snippet extractor
# ---------------------------------------------------------------------------

class SourceSnippetExtractor:
    """Extracts source code snippets around a position.

    Given the full source text and a position, extracts surrounding
    lines and computes the caret column for rendering.

    Attributes:
        source: The full source text.
        lines: The source split into lines.
    """

    def __init__(self, source: str) -> None:
        """Initialize the extractor with source text.

        Args:
            source: The full source code text.
        """
        self.source: str = source
        self.lines: List[str] = source.split("\n") if source else []

    def extract(
        self,
        position: SourcePosition,
        context_before: int = 1,
        context_after: int = 1,
    ) -> Tuple[List[str], int]:
        """Extract source lines around a position.

        Args:
            position: The source position to center on.
            context_before: Number of lines before the target line.
            context_after: Number of lines after the target line.

        Returns:
            A tuple of (list of source lines, caret column 1-based).
        """
        line_idx = position.line - 1  # 0-based
        if line_idx < 0 or line_idx >= len(self.lines):
            return [], position.column

        start = max(0, line_idx - context_before)
        end = min(len(self.lines), line_idx + context_after + 1)

        snippet = self.lines[start:end]
        return snippet, position.column

    def format_snippet(
        self,
        position: SourcePosition,
        context_before: int = 1,
        context_after: int = 1,
    ) -> str:
        """Format a source snippet with a caret indicator.

        Args:
            position: The source position.
            context_before: Lines before the target.
            context_after: Lines after the target.

        Returns:
            Formatted multi-line string with line numbers and caret.
        """
        lines, caret_col = self.extract(position, context_before, context_after)
        if not lines:
            return ""

        result: List[str] = []
        line_idx = position.line - 1
        start_line = max(0, line_idx - context_before)

        for i, line in enumerate(lines):
            line_num = start_line + i + 1
            prefix = f"{line_num:4d} | "
            result.append(f"{prefix}{line}")

            # Add caret on the target line
            if line_num == position.line:
                caret_prefix = "      " + " " * (caret_col - 1) + "^"
                result.append(caret_prefix)

        return "\n".join(result)


# ---------------------------------------------------------------------------
# Fix suggestion database
# ---------------------------------------------------------------------------

class SuggestionDatabase:
    """Database of common fix suggestions for NTSL diagnostics.

    Maps diagnostic codes to human-readable suggestions.  This is
    a static database of common errors and their fixes.
    """

    _suggestions: Dict[str, List[FixSuggestion]] = {
        "L001": [FixSuggestion(description="Remove the invalid character or replace with a valid NTSL character.")],
        "L002": [FixSuggestion(description="Close the string literal with a matching double-quote (\").")],
        "L003": [FixSuggestion(description="Close the comment with */ or } or *) depending on the comment style.")],
        "L004": [FixSuggestion(description="Add a digit after the decimal point, e.g., 1.0 instead of 1.")],
        "P001": [FixSuggestion(description="Check for missing semicolons (;) at the end of the previous statement.")],
        "P002": [FixSuggestion(description="Ensure all begin statements have a matching end.")],
        "P003": [FixSuggestion(description="Add the missing colon (:) between variable name and type.")],
        "P004": [FixSuggestion(description="Check for missing parentheses in the expression.")],
        "S001": [FixSuggestion(description="Declare the variable before using it.  Example: var x : Float;")],
        "S002": [FixSuggestion(description="Check the variable name spelling.  NTSL is case-insensitive but the name must match a declaration.")],
        "S003": [FixSuggestion(description="Convert between types using implicit casts.  Integer can be assigned to Float, but not vice versa.")],
        "S004": [FixSuggestion(description="Check the function name and number of arguments.  Use the NTSL manual for reference.")],
        "S005": [FixSuggestion(description="Rename one of the variables to avoid shadowing.  Shadowing can lead to subtle bugs.")],
        "S006": [FixSuggestion(description="Remove the unused variable, or prefix with underscore if intentional: _myVar.")],
        "S007": [FixSuggestion(description="Add a return statement or assignment to the function name inside the function body.")],
        "S008": [FixSuggestion(description="Use ':=' for assignment instead of '='.  '=' is the equality comparison operator.")],
        "S009": [FixSuggestion(description="Use '=' for equality comparison instead of ':='.  ':=' is the assignment operator.")],
        "S010": [FixSuggestion(description="Provide an argument of the correct type.  See the function signature for expected types.")],
        "S011": [FixSuggestion(description="Declare the input before using it.  Example: input Periodo(14);")],
        "S012": [FixSuggestion(description="Check the number of arguments.  Some trading functions accept optional quantity argument.")],
    }

    @classmethod
    def get(cls, code: Optional[str]) -> List[FixSuggestion]:
        """Get suggestions for a diagnostic code.

        Args:
            code: The diagnostic code (e.g., 'S001').

        Returns:
            List of :class:`FixSuggestion`, possibly empty.
        """
        if code is None:
            return []
        return cls._suggestions.get(code, [])


# ---------------------------------------------------------------------------
# Category resolver
# ---------------------------------------------------------------------------

def resolve_category(
    diagnostic: Diagnostic,
) -> DiagnosticCategory:
    """Resolve the category of a diagnostic based on its code and source.

    Args:
        diagnostic: The :class:`Diagnostic`.

    Returns:
        The :class:`DiagnosticCategory`.
    """
    code = diagnostic.code or ""
    source = getattr(diagnostic, "source", "")

    # Code prefix determines category
    if code.startswith("L"):
        return DiagnosticCategory.LEXER
    if code.startswith("P"):
        return DiagnosticCategory.SYNTAX
    if code.startswith("S"):
        return DiagnosticCategory.SEMANTIC

    # Source attribute fallback
    if source == "lexer":
        return DiagnosticCategory.LEXER
    if source == "parser":
        return DiagnosticCategory.SYNTAX
    if source == "semantic":
        return DiagnosticCategory.SEMANTIC

    return DiagnosticCategory.SEMANTIC


# ---------------------------------------------------------------------------
# Diagnostics engine
# ---------------------------------------------------------------------------

class DiagnosticsEngine:
    """Aggregates and formats NTSL compiler diagnostics.

    Takes a :class:`DiagnosticCollector` and a source string, produces
    a :class:`DiagnosticReport` with enriched diagnostics including
    source snippets, caret indicators, and fix suggestions.

    Example::

        from engine.ntsl import Lexer, Parser, SemanticAnalyzer
        from engine.ntsl.diagnostics_engine import DiagnosticsEngine

        lexer = Lexer(source)
        tokens = lexer.tokenize()
        parser = Parser(tokens, lexer.diagnostics)
        ast = parser.parse_program()
        SemanticAnalyzer(lexer.diagnostics).analyze(ast)

        engine = DiagnosticsEngine(source)
        report = engine.build_report(lexer.diagnostics)
        print(engine.format_report(report))
    """

    def __init__(self, source: str = "") -> None:
        """Initialize the diagnostics engine.

        Args:
            source: The full source code text (for snippet extraction).
        """
        self.source: str = source
        self.extractor: SourceSnippetExtractor = SourceSnippetExtractor(source)

    def build_report(
        self,
        collector: DiagnosticCollector,
        source_path: Optional[str] = None,
    ) -> DiagnosticReport:
        """Build a :class:`DiagnosticReport` from a collector.

        Args:
            collector: The :class:`DiagnosticCollector` populated by
                lexer, parser, and semantic analyzer.
            source_path: Optional source file path for the report.

        Returns:
            The :class:`DiagnosticReport`.
        """
        diagnostics: List[RichDiagnostic] = []
        error_count = 0
        warning_count = 0
        hint_count = 0

        for diag in collector.diagnostics:
            category = resolve_category(diag)
            suggestions = SuggestionDatabase.get(diag.code)
            source_lines, caret_col = self.extractor.extract(diag.position)

            rich = RichDiagnostic(
                base=diag,
                category=category,
                source_lines=source_lines,
                caret_col=caret_col,
                suggestions=suggestions,
            )
            diagnostics.append(rich)

            if diag.severity == DiagnosticSeverity.ERROR:
                error_count += 1
            elif diag.severity == DiagnosticSeverity.WARNING:
                warning_count += 1
            elif diag.severity == DiagnosticSeverity.HINT:
                hint_count += 1

        return DiagnosticReport(
            diagnostics=diagnostics,
            error_count=error_count,
            warning_count=warning_count,
            hint_count=hint_count,
            source_path=source_path,
        )

    # -----------------------------------------------------------------
    # Formatting
    # -----------------------------------------------------------------

    def format_diagnostic(self, diag: RichDiagnostic) -> str:
        """Format a single diagnostic as a human-readable string.

        Args:
            diag: The :class:`RichDiagnostic`.

        Returns:
            Formatted string with snippet, caret, and suggestions.
        """
        severity_name = diag.severity.name.upper()
        pos = diag.position
        code_str = f" [{diag.code}]" if diag.code else ""
        category_str = f" ({diag.category.value})" if diag.category else ""

        lines: List[str] = []
        header = f"{severity_name}{code_str}{category_str} line {pos.line}, col {pos.column}: {diag.message}"
        lines.append(header)

        # Source snippet
        snippet = self.extractor.format_snippet(pos)
        if snippet:
            lines.append(snippet)

        # Fix suggestions
        for suggestion in diag.suggestions:
            lines.append(f"  Suggestion: {suggestion.description}")

        return "\n".join(lines)

    def format_diagnostic_ansi(self, diag: RichDiagnostic) -> str:
        """Format a single diagnostic with ANSI color codes.

        Args:
            diag: The :class:`RichDiagnostic`.

        Returns:
            Formatted string with ANSI colors.
        """
        # ANSI color codes
        RED = "\033[91m"
        YELLOW = "\033[93m"
        CYAN = "\033[96m"
        GREEN = "\033[92m"
        BOLD = "\033[1m"
        RESET = "\033[0m"

        severity_name = diag.severity.name.upper()
        pos = diag.position
        code_str = f" [{diag.code}]" if diag.code else ""
        category_str = f" ({diag.category.value})" if diag.category else ""

        if diag.severity == DiagnosticSeverity.ERROR:
            color = RED
        elif diag.severity == DiagnosticSeverity.WARNING:
            color = YELLOW
        else:
            color = CYAN

        lines: List[str] = []
        header = f"{color}{BOLD}{severity_name}{code_str}{category_str}{RESET} line {pos.line}, col {pos.column}: {diag.message}"
        lines.append(header)

        snippet = self.extractor.format_snippet(pos)
        if snippet:
            lines.append(f"{CYAN}{snippet}{RESET}")

        for suggestion in diag.suggestions:
            lines.append(f"  {GREEN}Suggestion:{RESET} {suggestion.description}")

        return "\n".join(lines)

    def format_report(
        self,
        report: DiagnosticReport,
        use_color: bool = False,
    ) -> str:
        """Format a complete diagnostic report.

        Args:
            report: The :class:`DiagnosticReport`.
            use_color: Whether to use ANSI color codes.

        Returns:
            Formatted multi-line string.
        """
        fmt = self.format_diagnostic_ansi if use_color else self.format_diagnostic

        lines: List[str] = []

        if report.source_path:
            lines.append(f"File: {report.source_path}")
            lines.append("")

        for diag in report.diagnostics:
            lines.append(fmt(diag))
            lines.append("")

        # Summary
        summary_parts: List[str] = []
        if report.error_count:
            summary_parts.append(f"{report.error_count} error(s)")
        if report.warning_count:
            summary_parts.append(f"{report.warning_count} warning(s)")
        if report.hint_count:
            summary_parts.append(f"{report.hint_count} hint(s)")

        if summary_parts:
            lines.append(f"Total: {', '.join(summary_parts)}")
        else:
            lines.append("No diagnostics. Compilation successful.")

        return "\n".join(lines)

    def format_report_json(self, report: DiagnosticReport) -> str:
        """Format a diagnostic report as JSON.

        Args:
            report: The :class:`DiagnosticReport`.

        Returns:
            JSON string.
        """
        import json

        items: List[Dict] = []
        for diag in report.diagnostics:
            items.append({
                "severity": diag.severity.name.lower(),
                "code": diag.code,
                "category": diag.category.value,
                "line": diag.position.line,
                "column": diag.position.column,
                "message": diag.message,
                "suggestions": [
                    {"description": s.description}
                    for s in diag.suggestions
                ],
            })

        return json.dumps({
            "source_path": report.source_path,
            "error_count": report.error_count,
            "warning_count": report.warning_count,
            "hint_count": report.hint_count,
            "diagnostics": items,
        }, indent=2)


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def compile_and_report(
    source: str,
    source_path: Optional[str] = None,
    use_color: bool = False,
) -> Tuple[DiagnosticReport, str]:
    """Compile NTSL source and produce a diagnostic report.

    Runs lexer, parser, and semantic analyzer, then builds and
    formats a diagnostic report.

    Args:
        source: NTSL source code.
        source_path: Optional source file path.
        use_color: Whether to use ANSI colors.

    Returns:
        Tuple of (DiagnosticReport, formatted string).
    """
    from .lexer import Lexer
    from .parser import Parser
    from .semantic import SemanticAnalyzer

    collector = DiagnosticCollector()

    # Lex
    lexer = Lexer(source, collector)
    tokens = lexer.tokenize()

    # Parse
    parser = Parser(tokens, collector)
    ast = parser.parse_program()

    # Semantic analysis
    analyzer = SemanticAnalyzer(collector)
    analyzer.analyze(ast)

    # Build report
    engine = DiagnosticsEngine(source)
    report = engine.build_report(collector, source_path)
    formatted = engine.format_report(report, use_color=use_color)

    return report, formatted
