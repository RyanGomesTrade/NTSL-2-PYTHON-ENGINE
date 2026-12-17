"""Compiler diagnostics for the NTSL lexer.

Defines diagnostic severity levels, the :class:`Diagnostic` data class,
and the :class:`DiagnosticCollector` that accumulates diagnostics during
lexing for later reporting.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Optional

from .tokens import SourcePosition


class DiagnosticSeverity(Enum):
    """Severity level for a compiler diagnostic.

    - ERROR: A fatal error that prevents further processing.
    - WARNING: A potential problem that does not prevent processing.
    - HINT: A suggestion for improvement.
    - INFO: Informational message.
    """

    ERROR = auto()
    WARNING = auto()
    HINT = auto()
    INFO = auto()


@dataclass
class Diagnostic:
    """A single compiler diagnostic message.

    Attributes:
        severity: The :class:`DiagnosticSeverity` (ERROR, WARNING, etc.).
        message: Human-readable description of the issue.
        position: Where in the source the issue was detected.
        end_position: Optional end position for highlighting.
        code: Optional diagnostic code (e.g., "L001" for lexer error 1).
        source: Origin of the diagnostic (e.g., "lexer", "parser").
        context: Optional source line text for context.
    """

    severity: DiagnosticSeverity
    message: str
    position: SourcePosition
    end_position: Optional[SourcePosition] = None
    code: Optional[str] = None
    source: str = "lexer"
    context: Optional[str] = None

    def __str__(self) -> str:
        """Format as a readable string with position and severity."""
        prefix = f"[{self.severity.name}]"
        location = f"line {self.position.line}, col {self.position.column}"
        code_str = f" ({self.code})" if self.code else ""
        return f"{prefix} {location}: {self.message}{code_str}"

    def __repr__(self) -> str:
        """Developer-friendly representation."""
        return (
            f"Diagnostic(severity={self.severity.name}, "
            f"message={self.message!r}, position={self.position})"
        )


class DiagnosticCollector:
    """Collects and manages compiler diagnostics.

    Acts as an accumulator for all diagnostics produced during lexing
    (and later parsing/analysis).  Provides query methods to check
    for errors and retrieve diagnostics by severity.

    Example::

        collector = DiagnosticCollector()
        collector.add(Diagnostic(
            severity=DiagnosticSeverity.ERROR,
            message="Unexpected character '@'",
            position=SourcePosition(line=5, column=10),
            code="L001",
        ))

        if collector.has_errors():
            for d in collector.errors():
                print(d)
    """

    def __init__(self) -> None:
        """Initialize an empty diagnostic collector."""
        self._diagnostics: List[Diagnostic] = []

    def add(
        self,
        severity: DiagnosticSeverity,
        message: str,
        position: SourcePosition,
        end_position: Optional[SourcePosition] = None,
        code: Optional[str] = None,
        source: str = "lexer",
        context: Optional[str] = None,
    ) -> Diagnostic:
        """Add a diagnostic and return it.

        Args:
            severity: The severity level.
            message: The diagnostic message.
            position: The source position of the issue.
            end_position: Optional end position for highlighting.
            code: Optional diagnostic code.
            source: The component that produced the diagnostic.
            context: Optional source line text for context.

        Returns:
            The created :class:`Diagnostic`.
        """
        diag = Diagnostic(
            severity=severity,
            message=message,
            position=position,
            end_position=end_position,
            code=code,
            source=source,
            context=context,
        )
        self._diagnostics.append(diag)
        return diag

    def error(
        self,
        message: str,
        position: SourcePosition,
        code: Optional[str] = None,
        context: Optional[str] = None,
        source: str = "lexer",
    ) -> Diagnostic:
        """Add an error diagnostic."""
        return self.add(
            DiagnosticSeverity.ERROR, message, position,
            code=code, context=context, source=source,
        )

    def warning(
        self,
        message: str,
        position: SourcePosition,
        code: Optional[str] = None,
        context: Optional[str] = None,
        source: str = "lexer",
    ) -> Diagnostic:
        """Add a warning diagnostic."""
        return self.add(
            DiagnosticSeverity.WARNING, message, position,
            code=code, context=context, source=source,
        )

    def hint(
        self,
        message: str,
        position: SourcePosition,
        code: Optional[str] = None,
        context: Optional[str] = None,
        source: str = "lexer",
    ) -> Diagnostic:
        """Add a hint diagnostic."""
        return self.add(
            DiagnosticSeverity.HINT, message, position,
            code=code, context=context, source=source,
        )

    @property
    def diagnostics(self) -> List[Diagnostic]:
        """Return all diagnostics in insertion order."""
        return list(self._diagnostics)

    def has_errors(self) -> bool:
        """Check if any error-severity diagnostics exist."""
        return any(
            d.severity == DiagnosticSeverity.ERROR
            for d in self._diagnostics
        )

    def has_warnings(self) -> bool:
        """Check if any warning-severity diagnostics exist."""
        return any(
            d.severity == DiagnosticSeverity.WARNING
            for d in self._diagnostics
        )

    def errors(self) -> List[Diagnostic]:
        """Return only error-severity diagnostics."""
        return [
            d for d in self._diagnostics
            if d.severity == DiagnosticSeverity.ERROR
        ]

    def warnings(self) -> List[Diagnostic]:
        """Return only warning-severity diagnostics."""
        return [
            d for d in self._diagnostics
            if d.severity == DiagnosticSeverity.WARNING
        ]

    def __len__(self) -> int:
        """Return the total number of diagnostics."""
        return len(self._diagnostics)

    def clear(self) -> None:
        """Remove all diagnostics."""
        self._diagnostics.clear()
