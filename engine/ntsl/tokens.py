"""Token types and token classes for the NTSL lexer.

Defines every token type that the NTSL language recognizes, the
:class:`Token` data class with source position tracking, and the
keyword/constant tables.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional, Union


class TokenType(Enum):
    """Enumeration of all NTSL token types.

    Categories:
        - Keywords: reserved words (input, var, begin, end, if, ...)
        - Types: data type names (Float, Integer, Boolean, ...)
        - Operators: arithmetic, relational, logical, assignment
        - Delimiters: punctuation and grouping
        - Literals: integer, float, string, boolean
        - Identifiers: user-defined names and built-in series
        - Constants: built-in constants (colors, feeds, math)
        - Special: EOF, NEWLINE, COMMENT
    """

    # Keywords
    INPUT = auto()
    VAR = auto()
    CONST = auto()
    BEGIN = auto()
    END = auto()
    IF = auto()
    THEN = auto()
    ELSE = auto()
    FOR = auto()
    TO = auto()
    DOWNTO = auto()
    DO = auto()
    WHILE = auto()
    REPEAT = auto()
    UNTIL = auto()
    FUNCTION = auto()
    PROCEDURE = auto()
    AND = auto()
    OR = auto()
    NOT = auto()
    ARRAY = auto()
    OF = auto()
    ASSET = auto()

    # Type keywords
    FLOAT_TYPE = auto()
    REAL_TYPE = auto()
    INTEGER_TYPE = auto()
    INTEIRO_TYPE = auto()
    BOOLEAN_TYPE = auto()
    BOOLEANO_TYPE = auto()
    SERIE_TYPE = auto()
    STRING_TYPE = auto()

    # Boolean literals
    TRUE = auto()
    FALSE = auto()
    VERDADEIRO = auto()
    FALSO = auto()

    # Operators
    PLUS = auto()       # +
    MINUS = auto()      # -
    STAR = auto()       # *
    SLASH = auto()      # /
    ASSIGN = auto()     # :=
    EQUAL = auto()      # =
    NOT_EQUAL = auto()  # <>
    LESS = auto()       # <
    GREATER = auto()    # >
    LESS_EQUAL = auto() # <=
    GREATER_EQUAL = auto() # >=

    # Delimiters
    LPAREN = auto()     # (
    RPAREN = auto()     # )
    LBRACKET = auto()   # [
    RBRACKET = auto()   # ]
    PIPE = auto()       # | (multi-line indicator output selector, e.g. MACD(...)|1|)
    SEMICOLON = auto()  # ;
    COMMA = auto()      # ,
    COLON = auto()      # :
    DOT = auto()        # .
    DOT_DOT = auto()    # ..  (for array ranges like 1..10)

    # Literals
    INTEGER_LITERAL = auto()
    FLOAT_LITERAL = auto()
    STRING_LITERAL = auto()

    # Identifiers
    IDENTIFIER = auto()
    SERIES_REF = auto()     # Open, Close, High, Low, Volume, etc.

    # Built-in constants
    COLOR_CONST = auto()    # clRed, clBlue, etc.
    FEED_CONST = auto()     # feedBMF, feedBovespa, etc.
    ORDER_SIDE_CONST = auto()  # osCompra, osVenda
    OPTION_TYPE_CONST = auto() # optCall, optPut
    ORDER_TYPE_CONST = auto()  # otLimit, otMarket, otStopLimit
    MATH_CONST = auto()    # Math_PI, Math_Euler, etc.
    TEXT_POSITION_CONST = auto()  # tpTopLeft, tpTopRight, tpBottomLeft, tpBottomRight

    # Special
    EOF = auto()
    NEWLINE = auto()
    LINE_COMMENT = auto()  # // comment
    BLOCK_COMMENT = auto() # { comment } or (* comment *)

    def __str__(self) -> str:
        """Return a human-readable string representation."""
        return self.name


# ---------------------------------------------------------------------------
# Keyword tables
# ---------------------------------------------------------------------------

# Reserved words that map to keyword tokens.
#
# Portuguese variants map onto the SAME TokenType as their English
# counterpart (not a separate enum member) - unlike TYPE_KEYWORDS/
# BOOLEAN_LITERALS below, which do give Portuguese forms their own
# TokenType (BOOLEANO_TYPE, VERDADEIRO, ...) because the parser needs
# to tell them apart in a few places. Nothing downstream needs to
# distinguish "se" from "if" - the parser only ever checks
# TokenType.IF - so aliasing to the same token type covers real NTSL's
# bilingual keywords (confirmed against a real user script mixing
# Parametro/Inicio/Fim/Se/entao/senao/e with English built-in function
# names in the same file) without touching a single parser call site.
KEYWORDS: dict[str, TokenType] = {
    "input": TokenType.INPUT,
    "parametro": TokenType.INPUT,
    "parametros": TokenType.INPUT,
    "var": TokenType.VAR,
    "const": TokenType.CONST,
    "begin": TokenType.BEGIN,
    "inicio": TokenType.BEGIN,
    "início": TokenType.BEGIN,
    "end": TokenType.END,
    "fim": TokenType.END,
    "if": TokenType.IF,
    "se": TokenType.IF,
    "then": TokenType.THEN,
    "entao": TokenType.THEN,
    "então": TokenType.THEN,
    "else": TokenType.ELSE,
    "senao": TokenType.ELSE,
    "senão": TokenType.ELSE,
    "for": TokenType.FOR,
    "para": TokenType.FOR,
    "to": TokenType.TO,
    "ate": TokenType.TO,
    "até": TokenType.TO,
    "downto": TokenType.DOWNTO,
    "do": TokenType.DO,
    "faca": TokenType.DO,
    "faça": TokenType.DO,
    "while": TokenType.WHILE,
    "repeat": TokenType.REPEAT,
    "until": TokenType.UNTIL,
    "function": TokenType.FUNCTION,
    "procedure": TokenType.PROCEDURE,
    "and": TokenType.AND,
    "e": TokenType.AND,
    "or": TokenType.OR,
    "ou": TokenType.OR,
    "not": TokenType.NOT,
    "nao": TokenType.NOT,
    "não": TokenType.NOT,
    "array": TokenType.ARRAY,
    "of": TokenType.OF,
    "asset": TokenType.ASSET,
}

# Type keywords
TYPE_KEYWORDS: dict[str, TokenType] = {
    "float": TokenType.FLOAT_TYPE,
    "real": TokenType.REAL_TYPE,
    "integer": TokenType.INTEGER_TYPE,
    "inteiro": TokenType.INTEIRO_TYPE,
    "boolean": TokenType.BOOLEAN_TYPE,
    "booleano": TokenType.BOOLEANO_TYPE,
    "serie": TokenType.SERIE_TYPE,
    "string": TokenType.STRING_TYPE,
}

# Boolean literals
BOOLEAN_LITERALS: dict[str, TokenType] = {
    "true": TokenType.TRUE,
    "false": TokenType.FALSE,
    "verdadeiro": TokenType.VERDADEIRO,
    "falso": TokenType.FALSO,
}

# Built-in data series references
# ------------------------------------------------------------------
# Price/volume series (per-bar values, indexable with Close[1], etc.).
# Calendar series (Date, Time, etc.) are also indexable in Profit Pro
# (e.g., Date[1] = previous bar's date) and must be declared here so
# the lexer classifies them as SERIES_REF and the parser treats them
# correctly in series-access expressions.
# ------------------------------------------------------------------
SERIES_REFERENCES: frozenset[str] = frozenset({
    "open", "abertura",
    "close", "fechamento",
    "high", "maxima",
    "low", "minima",
    "volume",
    "quantity", "quantidade",
    "trades",
    # Calendar/historical series — indexable in Profit Pro
    "date", "time",
    "currentdate", "currenttime",
    "dayofmonth", "dayofweek",
    "currentbar", "barcount",
    "today", "yesterday",
    "lastcalcdate", "lastcalctime",
    "lastbaronchart",
})

# Color constants (cl prefix)
COLOR_CONSTANTS: frozenset[str] = frozenset({
    "claqua", "clazulclaro", "clblack", "clpreto",
    "clazul", "clcreme", "clcizescuro", "clfucsia",
    "clciza", "clverde", "clverdelimao",
    "clcizclaro", "clmarrom", "clcizaomedio",
    "clverdeclaro", "clazulmarinho", "clverdeoliva",
    "clpurpura", "clvermelho", "clprata",
    "clteal", "clbranco", "clamarelo",
    "clcinzaescuro", "clcizesclaro", "clcizaoclaro",
    "clcinza", "clcizaoclaro", "clcinzaclaro",
    "clcinzamedio", "cllime", "clgreen", "clred",
    "clblue", "clwhite", "clblack", "clyellow",
    "claqua", "clsilver", "clteal", "clnavy",
    "clolive", "clpurple", "clmaroon", "clgray",
    "clfuchsia", "claqua",
    "clorange", "clpink",
})

# Feed constants (feed prefix)
FEED_CONSTANTS: frozenset[str] = frozenset({
    "feedbcb", "feedbmf", "feedbmfsynthetic",
    "feedbovespa", "feedcme", "feeddowjones",
    "feedeconomic", "feedmetrics", "feednasdaq",
    "feednyse", "feedoxr", "feedvector",
    "feedactivtrades",
})

# Order side constants. osCompra/osVenda are the canonical names (manual
# 4.7); osBuy/osSell are aliases seen in the manual's own worked examples
# for SendOrder (14.31) and PowerMeter (19.95) - included for compatibility
# with real scripts that use the English spelling.
ORDER_SIDE_CONSTANTS: frozenset[str] = frozenset({
    "oscompra", "osvenda", "osbuy", "ossell",
})

# Option type constants
OPTION_TYPE_CONSTANTS: frozenset[str] = frozenset({
    "optcall", "optput",
})

# Order type constants
ORDER_TYPE_CONSTANTS: frozenset[str] = frozenset({
    "otlimit", "otmarket", "otstoplimit",
})

# Text position constants - TextPosition argument of HorizontalLineCustom
# (manual NTSL (Nelogica) 18.10), also used by LineSegment (18.13).
TEXT_POSITION_CONSTANTS: frozenset[str] = frozenset({
    "tptopleft", "tptopright", "tpbottomleft", "tpbottomright",
})

# Math constants (Math_ prefix)
MATH_CONSTANTS: frozenset[str] = frozenset({
    "math_pi", "math_sqrt2", "math_euler",
    "math_log2e", "math_log10e", "math_ln2", "math_ln10",
    "math_pi_div2", "math_pi_div4",
    "math_1divpi", "math_2divpi", "math_2divsqrtpi",
    "math_1divsqrt2", "math_sqrtpi",
    "math_eulermascheroni", "math_phi",
    "math_embreetrefethen", "math_feigenbaumdelta",
    "math_feigenbaumalpha", "math_twinprime",
    "math_meisselmertens", "math_bbruntwinprimes",
    "math_brunquadruples", "math_bruijnnewman",
    "math_catalan", "math_landauramanujan",
    "math_viswanath", "math_legendre",
    "math_ramanujansoldner", "math_erdosborwein",
    "math_liouville", "math_minint", "math_maxint",
})


@dataclass(frozen=True)
class SourcePosition:
    """Represents a position in the source code.

    Attributes:
        line: 1-based line number.
        column: 1-based column number.
        offset: 0-based byte offset into the source.
    """

    line: int = 1
    column: int = 1
    offset: int = 0

    def __str__(self) -> str:
        """Return a human-readable position string (line:column)."""
        return f"{self.line}:{self.column}"


@dataclass
class Token:
    """A lexed token with type, value, and source position.

    Attributes:
        type: The :class:`TokenType` of this token.
        value: The raw string value as it appears in the source.
        position: The :class:`SourcePosition` where the token starts.
        end_position: The position after the last char of the token.
    """

    type: TokenType
    value: str
    position: SourcePosition
    end_position: Optional[SourcePosition] = None

    def __post_init__(self) -> None:
        """Compute end_position if not provided."""
        if self.end_position is None:
            length = len(self.value)
            self.end_position = SourcePosition(
                line=self.position.line,
                column=self.position.column + length,
                offset=self.position.offset + length,
            )

    def __repr__(self) -> str:
        """Return a developer-friendly representation."""
        return (
            f"Token({self.type.name}, {self.value!r}, "
            f"{self.position})"
        )

    def __str__(self) -> str:
        """Return a user-readable string."""
        return f"{self.type.name}({self.value!r}) at {self.position}"

    @property
    def is_keyword(self) -> bool:
        """True if this token is a reserved keyword."""
        return self.type in KEYWORDS.values()

    @property
    def is_operator(self) -> bool:
        """True if this token is an operator."""
        ops = {
            TokenType.PLUS, TokenType.MINUS, TokenType.STAR, TokenType.SLASH,
            TokenType.ASSIGN, TokenType.EQUAL, TokenType.NOT_EQUAL,
            TokenType.LESS, TokenType.GREATER,
            TokenType.LESS_EQUAL, TokenType.GREATER_EQUAL,
        }
        return self.type in ops

    @property
    def is_literal(self) -> bool:
        """True if this token is a literal value."""
        lits = {
            TokenType.INTEGER_LITERAL, TokenType.FLOAT_LITERAL,
            TokenType.STRING_LITERAL,
            TokenType.TRUE, TokenType.FALSE,
            TokenType.VERDADEIRO, TokenType.FALSO,
        }
        return self.type in lits

    @property
    def is_constant(self) -> bool:
        """True if this token is a built-in constant."""
        consts = {
            TokenType.COLOR_CONST, TokenType.FEED_CONST,
            TokenType.ORDER_SIDE_CONST, TokenType.OPTION_TYPE_CONST,
            TokenType.ORDER_TYPE_CONST, TokenType.MATH_CONST,
            TokenType.TEXT_POSITION_CONST,
        }
        return self.type in consts


# ---------------------------------------------------------------------------
# Token classification helpers
# ---------------------------------------------------------------------------

def classify_identifier(name: str) -> TokenType:
    """Classify an identifier into a specific token type.

    If the identifier matches a keyword, type, boolean literal, or
    built-in constant, return the corresponding token type.  Otherwise
    return :pyattr:`TokenType.IDENTIFIER` or :pyattr:`TokenType.SERIES_REF`
    for built-in series names.

    Args:
        name: The identifier name (lowercased for case-insensitive match).

    Returns:
        The appropriate :class:`TokenType`.
    """
    lower = name.lower()

    if lower in KEYWORDS:
        return KEYWORDS[lower]
    if lower in TYPE_KEYWORDS:
        return TYPE_KEYWORDS[lower]
    if lower in BOOLEAN_LITERALS:
        return BOOLEAN_LITERALS[lower]
    if lower in SERIES_REFERENCES:
        return TokenType.SERIES_REF
    if lower in COLOR_CONSTANTS:
        return TokenType.COLOR_CONST
    if lower in FEED_CONSTANTS:
        return TokenType.FEED_CONST
    if lower in ORDER_SIDE_CONSTANTS:
        return TokenType.ORDER_SIDE_CONST
    if lower in OPTION_TYPE_CONSTANTS:
        return TokenType.OPTION_TYPE_CONST
    if lower in ORDER_TYPE_CONSTANTS:
        return TokenType.ORDER_TYPE_CONST
    if lower in TEXT_POSITION_CONSTANTS:
        return TokenType.TEXT_POSITION_CONST
    if lower in MATH_CONSTANTS:
        return TokenType.MATH_CONST

    return TokenType.IDENTIFIER
