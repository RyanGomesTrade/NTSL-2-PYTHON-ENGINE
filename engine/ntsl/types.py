"""Strongly-typed dataclasses for every NTSL language construct.

Defines typed wrappers for AST nodes that carry type information,
symbol table entries, scope information, and function signatures.

These dataclasses complement the AST nodes in :mod:`ast_nodes.py` by
adding type safety and semantic context that the parser cannot
determine during parsing.

Key types::

    NTSLType           -- union of all NTSL type kinds
    TypeKind           -- enum of type categories
    TypedValue         -- a value with its associated type
    SymbolKind         -- enum of symbol categories
    SymbolEntry        -- a symbol table entry
    ScopeKind          -- enum of scope categories
    Scope              -- a lexical scope with symbols
    SymbolTable        -- multi-level symbol table
    FunctionSignature  -- function/procedure signature
    TypeCheckerResult  -- result of a type check (ok/error)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Union

from .tokens import SourcePosition


# ---------------------------------------------------------------------------
# Type system
# ---------------------------------------------------------------------------

class NTSLExecutionMode(Enum):
    """Execution mode for NTSL runtime."""
    BACKTEST = auto()      # Backtest / simulation mode
    PAPER = auto()         # Paper trading (live simulation)
    LIVE = auto()          # Live trading
    MANUAL = auto()        # Manual order placement

class TypeKind(Enum):
    """Enumeration of all NTSL type kinds.

    Attributes:
        FLOAT: 64-bit floating-point (Float, Real).
        INTEGER: 64-bit integer (Integer, Inteiro).
        BOOLEAN: Boolean (Boolean, Booleano).
        SERIE: Data series (Serie).
        STRING: String type.
        ARRAY: Array of a specific element type.
        VOID: No return type (procedures).
        UNKNOWN: Not yet determined (during inference).
        ERROR: Type error sentinel (for error recovery).
    """

    FLOAT = auto()
    INTEGER = auto()
    BOOLEAN = auto()
    SERIE = auto()
    STRING = auto()
    ARRAY = auto()
    VOID = auto()
    UNKNOWN = auto()
    ERROR = auto()

    def __str__(self) -> str:
        """Return a human-readable type name."""
        names = {
            TypeKind.FLOAT: "Float",
            TypeKind.INTEGER: "Integer",
            TypeKind.BOOLEAN: "Boolean",
            TypeKind.SERIE: "Serie",
            TypeKind.STRING: "String",
            TypeKind.ARRAY: "Array",
            TypeKind.VOID: "Void",
            TypeKind.UNKNOWN: "Unknown",
            TypeKind.ERROR: "Error",
        }
        return names.get(self, self.name)


@dataclass(frozen=True)
class NTSLType:
    """Represents a complete NTSL type with all its attributes.

    A type is identified by its :attr:`kind`.  For arrays, the
    :attr:`element_type` and :attr:`array_size` are populated.  For
    series, :attr:`element_type` describes the series element (default
    Float).

    Attributes:
        kind: The :class:`TypeKind`.
        element_type: For arrays and series, the element type.
        array_size: For arrays, the fixed size (None if dynamic).
        is_nullable: Whether the value can be null/zero (always False
            in NTSL -- included for future extensibility).
    """

    kind: TypeKind
    element_type: Optional["NTSLType"] = None
    array_size: Optional[int] = None
    is_nullable: bool = False

    # -----------------------------------------------------------------
    # Convenience constructors
    # -----------------------------------------------------------------

    @classmethod
    def float_type(cls) -> "NTSLType":
        """Create a Float type."""
        return cls(kind=TypeKind.FLOAT)

    @classmethod
    def integer_type(cls) -> "NTSLType":
        """Create an Integer type."""
        return cls(kind=TypeKind.INTEGER)

    @classmethod
    def boolean_type(cls) -> "NTSLType":
        """Create a Boolean type."""
        return cls(kind=TypeKind.BOOLEAN)

    @classmethod
    def string_type(cls) -> "NTSLType":
        """Create a String type."""
        return cls(kind=TypeKind.STRING)

    @classmethod
    def serie_type(
        cls,
        element_type: Optional["NTSLType"] = None,
    ) -> "NTSLType":
        """Create a Serie type with an element type (default Float)."""
        return cls(
            kind=TypeKind.SERIE,
            element_type=element_type or cls.float_type(),
        )

    @classmethod
    def array_type(
        cls,
        element_type: "NTSLType",
        size: Optional[int] = None,
    ) -> "NTSLType":
        """Create an Array type with an element type and optional size."""
        return cls(
            kind=TypeKind.ARRAY,
            element_type=element_type,
            array_size=size,
        )

    @classmethod
    def void_type(cls) -> "NTSLType":
        """Create a Void type (for procedures)."""
        return cls(kind=TypeKind.VOID)

    @classmethod
    def unknown_type(cls) -> "NTSLType":
        """Create an Unknown type (for inference)."""
        return cls(kind=TypeKind.UNKNOWN)

    @classmethod
    def error_type(cls) -> "NTSLType":
        """Create an Error type sentinel (for error recovery)."""
        return cls(kind=TypeKind.ERROR)

    # -----------------------------------------------------------------
    # Type queries
    # -----------------------------------------------------------------

    @property
    def is_numeric(self) -> bool:
        """True if the type is Float or Integer."""
        return self.kind in (TypeKind.FLOAT, TypeKind.INTEGER)

    @property
    def is_array(self) -> bool:
        """True if the type is an array."""
        return self.kind == TypeKind.ARRAY

    @property
    def is_series(self) -> bool:
        """True if the type is a data series."""
        return self.kind == TypeKind.SERIE

    @property
    def is_void(self) -> bool:
        """True if the type is void (procedure return)."""
        return self.kind == TypeKind.VOID

    @property
    def is_error(self) -> bool:
        """True if the type is the error sentinel."""
        return self.kind == TypeKind.ERROR

    @property
    def is_unknown(self) -> bool:
        """True if the type is unknown (inference pending)."""
        return self.kind == TypeKind.UNKNOWN

    def can_assign_from(self, other: "NTSLType") -> bool:
        """Check whether a value of type ``other`` can be assigned to a
        variable of this type.

        NTSL allows implicit Float-to-Integer conversion (the integer
        part is kept).  All other conversions require explicit casts.

        Args:
            other: The source type.

        Returns:
            True if assignment is allowed.
        """
        if self.kind == TypeKind.ERROR or other.kind == TypeKind.ERROR:
            return True  # Error recovery: don't cascade errors

        if self.kind == other.kind:
            # For arrays, element types must also match
            if self.is_array and other.is_array:
                if self.element_type and other.element_type:
                    return self.element_type.can_assign_from(
                        other.element_type
                    )
            return True

        # Implicit Float -> Integer (truncate decimals)
        if self.kind == TypeKind.INTEGER and other.kind == TypeKind.FLOAT:
            return True

        # Integer -> Float is always safe
        if self.kind == TypeKind.FLOAT and other.kind == TypeKind.INTEGER:
            return True

        # Serie -> Float/Integer: accessing a series yields its current
        # bar value, which is a numeric scalar.  This is the standard NTSL
        # implicit conversion (e.g., ``x := Close;`` where x is Float).
        if self.kind in (TypeKind.FLOAT, TypeKind.INTEGER) and other.kind == TypeKind.SERIE:
            return True

        # Serie -> Boolean: some series return Boolean values.
        if self.kind == TypeKind.BOOLEAN and other.kind == TypeKind.SERIE:
            return True

        return False

    def __str__(self) -> str:
        """Return a string representation of the type."""
        if self.is_array and self.element_type:
            size_str = str(self.array_size) if self.array_size else ""
            return f"Array[{size_str}] of {self.element_type}"
        return str(self.kind)


def type_from_name(name: str) -> NTSLType:
    """Convert a type name string to an :class:`NTSLType`.

    Args:
        name: The type name (e.g., "Float", "Integer", "Boolean",
              "Serie", "String").  Case-insensitive.

    Returns:
        The corresponding :class:`NTSLType`, or
        :meth:`NTSLType.unknown_type` if the name is unrecognized.
    """
    lower = name.lower()
    mapping: Dict[str, NTSLType] = {
        "float": NTSLType.float_type(),
        "real": NTSLType.float_type(),
        "integer": NTSLType.integer_type(),
        "inteiro": NTSLType.integer_type(),
        "boolean": NTSLType.boolean_type(),
        "booleano": NTSLType.boolean_type(),
        "serie": NTSLType.serie_type(),
        "string": NTSLType.string_type(),
        "void": NTSLType.void_type(),
    }
    return mapping.get(lower, NTSLType.unknown_type())


# ---------------------------------------------------------------------------
# Typed value
# ---------------------------------------------------------------------------

@dataclass
class TypedValue:
    """A value with its associated NTSL type.

    Used during semantic analysis and runtime execution to carry
    both the value and its type.

    Attributes:
        value: The actual value (float, int, bool, str, or None).
        ntsl_type: The :class:`NTSLType` of the value.
        position: Source position where the value was produced.
    """

    value: Union[float, int, bool, str, None]
    ntsl_type: NTSLType
    position: Optional[SourcePosition] = None

    @property
    def is_numeric(self) -> bool:
        """True if the typed value is numeric (Float or Integer)."""
        return self.ntsl_type.is_numeric

    def __str__(self) -> str:
        """Return a readable representation."""
        return f"{self.value}:{self.ntsl_type}"


# ---------------------------------------------------------------------------
# Symbol table
# ---------------------------------------------------------------------------

class SymbolKind(Enum):
    """Enumeration of symbol categories in the symbol table.

    - VARIABLE: A user-declared variable.
    - INPUT: An input parameter.
    - CONSTANT: A const declaration.
    - FUNCTION: A user-defined function.
    - PROCEDURE: A user-defined procedure.
    - BUILTIN_FUNCTION: A built-in NTSL function.
    - SERIES: A built-in series reference (Close, Open, etc.).
    - ASSET: A declared asset.
    - PARAMETER: A function/procedure parameter.
    """

    VARIABLE = auto()
    INPUT = auto()
    CONSTANT = auto()
    FUNCTION = auto()
    PROCEDURE = auto()
    BUILTIN_FUNCTION = auto()
    SERIES = auto()
    ASSET = auto()
    PARAMETER = auto()


@dataclass
class FunctionSignature:
    """Type signature for a function or procedure.

    Attributes:
        name: Function or procedure name.
        parameters: List of parameter types (positional).
        parameter_names: List of parameter names (parallel to parameters).
        return_type: The return type (:meth:`NTSLType.void_type` for
            procedures).
        is_builtin: Whether this is a built-in function.
        optional_params: Number of trailing optional parameters (default 0).
    """

    name: str
    parameters: List[NTSLType] = field(default_factory=list)
    parameter_names: List[str] = field(default_factory=list)
    return_type: NTSLType = field(default_factory=lambda: NTSLType.void_type())
    is_builtin: bool = False
    optional_params: int = 0

    def match_arguments(self, arg_types: List[NTSLType]) -> bool:
        """Check whether the given argument types match the signature.

        Uses :meth:`NTSLType.can_assign_from` for implicit conversions.
        Accepts fewer arguments than parameters when optional_params > 0.

        Args:
            arg_types: The argument types to check.

        Returns:
            True if the arguments are compatible.
        """
        min_params = len(self.parameters) - self.optional_params
        if len(arg_types) < min_params or len(arg_types) > len(self.parameters):
            return False
        for param_type, arg_type in zip(self.parameters, arg_types):
            if not param_type.can_assign_from(arg_type):
                return False
        return True

    def __str__(self) -> str:
        """Return a signature string like ``f(Float, Integer): Float``."""
        params = ", ".join(str(p) for p in self.parameters)
        return f"{self.name}({params}): {self.return_type}"


@dataclass
class SymbolEntry:
    """A single entry in the symbol table.

    Attributes:
        name: The symbol name (as it appears in source).
        kind: The :class:`SymbolKind`.
        ntsl_type: The :class:`NTSLType` of the symbol.
        position: Where the symbol was declared.
        signature: For functions/procedures, the :class:`FunctionSignature`.
        is_used: Whether the symbol has been referenced (for unused warnings).
        is_initialized: Whether the symbol has been assigned a value.
        shadowed_by: Name of the symbol that shadows this one, if any.
        is_builtin: Whether this entry was auto-registered by the
            analyzer itself (e.g. the Open/Close/.../Quantidade series
            names) rather than declared by the strategy's own source.
            A user Input/Var/Const with the same name is allowed to
            shadow it - see :meth:`Scope.declare`.
    """

    name: str
    kind: SymbolKind
    ntsl_type: NTSLType
    position: Optional[SourcePosition] = None
    signature: Optional[FunctionSignature] = None
    is_used: bool = False
    is_initialized: bool = False
    shadowed_by: Optional[str] = None
    is_builtin: bool = False

    @property
    def is_function(self) -> bool:
        """True if this symbol is a function or procedure."""
        return self.kind in (
            SymbolKind.FUNCTION,
            SymbolKind.PROCEDURE,
            SymbolKind.BUILTIN_FUNCTION,
        )

    @property
    def is_callable(self) -> bool:
        """True if this symbol can be called as a function."""
        return self.is_function

    def __str__(self) -> str:
        """Return a readable representation."""
        return f"{self.name} ({self.kind.name}): {self.ntsl_type}"


class ScopeKind(Enum):
    """Enumeration of scope categories.

    - GLOBAL: The top-level strategy scope.
    - FUNCTION: A function body scope.
    - PROCEDURE: A procedure body scope.
    - BLOCK: A nested block scope (if, for, while, repeat).
    """

    GLOBAL = auto()
    FUNCTION = auto()
    PROCEDURE = auto()
    BLOCK = auto()


@dataclass
class Scope:
    """A lexical scope containing symbols.

    Scopes form a tree: each scope has a parent (except the global
    scope).  Symbol lookup traverses the scope chain from innermost
    to outermost.

    Attributes:
        kind: The :class:`ScopeKind`.
        name: A human-readable scope name.
        parent: The parent scope (None for global).
        symbols: Dictionary of symbol entries keyed by lowercased name.
        children: Child scopes (for hierarchical traversal).
    """

    kind: ScopeKind
    name: str = ""
    parent: Optional["Scope"] = None
    symbols: Dict[str, SymbolEntry] = field(default_factory=dict)
    children: List["Scope"] = field(default_factory=list)

    def declare(self, entry: SymbolEntry) -> bool:
        """Declare a symbol in this scope.

        Args:
            entry: The symbol entry to declare.

        Returns:
            True if the symbol was newly declared, False if a symbol
            with the same name already exists in this scope (shadowing
            a parent scope is allowed).

        A name that collides with an auto-registered built-in (e.g. a
        strategy declaring ``Input Quantidade(1);``, which collides
        with the built-in ``Quantidade`` series) is allowed to replace
        it rather than being rejected as a duplicate - Profit Pro
        permits this shadowing, so a script that compiles there should
        compile here too.
        """
        key = entry.name.lower()
        existing = self.symbols.get(key)
        if existing is not None and not existing.is_builtin:
            return False  # Already declared in this scope
        self.symbols[key] = entry
        return True

    def lookup(self, name: str) -> Optional[SymbolEntry]:
        """Look up a symbol by name, traversing the scope chain.

        Args:
            name: The symbol name (case-insensitive).

        Returns:
            The :class:`SymbolEntry` if found, None otherwise.
        """
        key = name.lower()
        # Check this scope
        if key in self.symbols:
            return self.symbols[key]
        # Check parent scopes
        if self.parent is not None:
            return self.parent.lookup(name)
        return None

    def lookup_local(self, name: str) -> Optional[SymbolEntry]:
        """Look up a symbol in this scope only (no parent traversal).

        Args:
            name: The symbol name (case-insensitive).

        Returns:
            The :class:`SymbolEntry` if found in this scope, None otherwise.
        """
        return self.symbols.get(name.lower())

    def all_symbols(self) -> List[SymbolEntry]:
        """Return all symbols declared in this scope."""
        return list(self.symbols.values())

    def unused_symbols(self) -> List[SymbolEntry]:
        """Return all symbols that were declared but never used."""
        return [s for s in self.symbols.values() if not s.is_used]

    def __str__(self) -> str:
        """Return a readable representation."""
        return f"Scope({self.kind.name}, {self.name}, {len(self.symbols)} symbols)"


class SymbolTable:
    """Multi-level symbol table for the NTSL compiler.

    Manages a stack of scopes.  Symbol resolution traverses from the
    innermost (current) scope outward to the global scope.

    Example::

        table = SymbolTable()
        table.enter_scope(ScopeKind.GLOBAL, "global")

        table.declare(SymbolEntry(
            name="x",
            kind=SymbolKind.VARIABLE,
            ntsl_type=NTSLType.float_type(),
        ))

        entry = table.lookup("x")
        assert entry is not None
        assert entry.ntsl_type.kind == TypeKind.FLOAT
    """

    def __init__(self) -> None:
        """Initialize an empty symbol table with no active scope."""
        self._scopes: List[Scope] = []
        self._global_scope: Optional[Scope] = None

    @property
    def current_scope(self) -> Optional[Scope]:
        """Return the innermost active scope."""
        return self._scopes[-1] if self._scopes else None

    @property
    def global_scope(self) -> Optional[Scope]:
        """Return the global scope."""
        return self._global_scope

    def enter_scope(
        self,
        kind: ScopeKind,
        name: str = "",
    ) -> Scope:
        """Enter a new scope.

        Args:
            kind: The scope kind.
            name: A human-readable scope name.

        Returns:
            The newly created :class:`Scope`.
        """
        parent = self.current_scope
        scope = Scope(kind=kind, name=name, parent=parent)
        if parent is not None:
            parent.children.append(scope)
        self._scopes.append(scope)
        if kind == ScopeKind.GLOBAL and self._global_scope is None:
            self._global_scope = scope
        return scope

    def exit_scope(self) -> Optional[Scope]:
        """Exit the current scope, returning it.

        Returns:
            The scope that was exited, or None if there is no scope.
        """
        if not self._scopes:
            return None
        return self._scopes.pop()

    def declare(self, entry: SymbolEntry) -> bool:
        """Declare a symbol in the current scope.

        Args:
            entry: The symbol entry to declare.

        Returns:
            True if newly declared, False if already exists.
        """
        if self.current_scope is None:
            self.enter_scope(ScopeKind.GLOBAL, "global")
        return self.current_scope.declare(entry)

    def lookup(self, name: str) -> Optional[SymbolEntry]:
        """Look up a symbol from the current scope outward.

        Args:
            name: Symbol name (case-insensitive).

        Returns:
            The :class:`SymbolEntry` if found, None otherwise.
        """
        if self.current_scope is None:
            return None
        entry = self.current_scope.lookup(name)
        if entry is not None:
            # Mark as used
            entry.is_used = True
        return entry

    def peek(self, name: str) -> Optional[SymbolEntry]:
        """Look up a symbol without marking it as used.

        Args:
            name: Symbol name (case-insensitive).

        Returns:
            The :class:`SymbolEntry` if found, None otherwise.
        """
        if self.current_scope is None:
            return None
        return self.current_scope.lookup(name)

    def all_scopes(self) -> List[Scope]:
        """Return all scopes in the table."""
        return list(self._scopes)

    def depth(self) -> int:
        """Return the current scope nesting depth."""
        return len(self._scopes)


# ---------------------------------------------------------------------------
# Type checking result
# ---------------------------------------------------------------------------

@dataclass
class TypeCheckResult:
    """Result of a type check operation.

    Attributes:
        result_type: The inferred :class:`NTSLType`.
        is_valid: Whether the type check succeeded.
        error_message: Optional error message if the check failed.
        position: Where the type check was performed.
    """

    result_type: NTSLType
    is_valid: bool = True
    error_message: Optional[str] = None
    position: Optional[SourcePosition] = None

    @classmethod
    def ok(
        cls,
        ntsl_type: NTSLType,
        position: Optional[SourcePosition] = None,
    ) -> "TypeCheckResult":
        """Create a successful type check result.

        Args:
            ntsl_type: The resulting type.
            position: The source position.

        Returns:
            A valid :class:`TypeCheckResult`.
        """
        return cls(result_type=ntsl_type, is_valid=True, position=position)

    @classmethod
    def error(
        cls,
        message: str,
        position: Optional[SourcePosition] = None,
        result_type: Optional[NTSLType] = None,
    ) -> "TypeCheckResult":
        """Create a failed type check result.

        Args:
            message: The error message.
            position: The source position.
            result_type: Optional fallback type (defaults to Error).

        Returns:
            An invalid :class:`TypeCheckResult`.
        """
        return cls(
            result_type=result_type or NTSLType.error_type(),
            is_valid=False,
            error_message=message,
            position=position,
        )

    def __str__(self) -> str:
        """Return a readable representation."""
        if self.is_valid:
            return f"OK({self.result_type})"
        return f"ERROR({self.error_message})"