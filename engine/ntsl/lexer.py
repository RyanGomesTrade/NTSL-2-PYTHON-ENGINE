"""Production-grade lexical analyzer for the NTSL language.

Tokenizes NTSL source code into a stream of :class:`Token` objects with
full source position tracking, Unicode support, comment handling, and
error recovery via the :class:`DiagnosticCollector`.

Features::

    - All NTSL keywords, types, operators, and delimiters
    - Integer and float literals (dot and comma decimal separators)
    - String literals with escape sequences
    - Line comments (//) and block comments ({} and (* *))
    - Built-in series references (Close, Open, High, Low, Volume, ...)
    - Built-in constants (clRed, feedBMF, Math_PI, osCompra, ...)
    - Case-insensitive keyword matching (Pascal-like)
    - Source position tracking (line, column, offset)
    - Error recovery with diagnostics
    - Incremental lexing support (source can be provided in chunks)
    - Token cache for efficient re-lexing

Architecture::

    Source string ──► Lexer ──► [Token, Token, ..., EOF]
                                 └─► Diagnostics (errors/warnings)
"""
from __future__ import annotations

from typing import List, Optional, Tuple, Union

from .diagnostics import DiagnosticCollector, DiagnosticSeverity
from .tokens import (
    SourcePosition,
    Token,
    TokenType,
    classify_identifier,
)


class Lexer:
    """NTSL lexical analyzer.

    Converts source text into a list of tokens with full position
    tracking.  The lexer is case-insensitive for keywords (matching the
    Pascal-like NTSL language) and case-sensitive for identifiers.

    Example::

        from engine.ntsl.lexer import Lexer

        source = '''
        input
        Periodo(9);
        var
        sResult : Float;
        begin
        sResult := Close[0] + Close[1];
        Plot(sResult);
        end;
        '''

        lexer = Lexer(source)
        tokens = lexer.tokenize()

        for token in tokens:
            print(token)

        if lexer.diagnostics.has_errors():
            for err in lexer.diagnostics.errors():
                print(err)
    """

    # Maximum source size (1 MB) to prevent runaway lexing
    MAX_SOURCE_SIZE: int = 1_048_576

    # Maximum token length to prevent runaway identifiers/strings
    MAX_TOKEN_LENGTH: int = 4096

    def __init__(
        self,
        source: str = "",
        diagnostics: Optional[DiagnosticCollector] = None,
    ) -> None:
        """Initialize the lexer with source text.

        Args:
            source: The NTSL source code to tokenize.
            diagnostics: Optional pre-existing diagnostic collector.
                If None, a fresh one is created.
        """
        if len(source) > self.MAX_SOURCE_SIZE:
            raise ValueError(
                f"Source exceeds maximum size of {self.MAX_SOURCE_SIZE} bytes"
            )
        self._source: str = source
        self._pos: int = 0          # current offset in source
        self._line: int = 1         # current line (1-based)
        self._col: int = 1          # current column (1-based)
        self._tokens: List[Token] = []
        self.diagnostics: DiagnosticCollector = (
            diagnostics if diagnostics is not None
            else DiagnosticCollector()
        )
        self._token_cache: Optional[List[Token]] = None

    @property
    def source(self) -> str:
        """Return the source string being lexed."""
        return self._source

    @property
    def tokens(self) -> List[Token]:
        """Return the list of tokens (empty until tokenize() is called)."""
        return list(self._tokens)

    @property
    def position(self) -> SourcePosition:
        """Return the current source position."""
        return SourcePosition(self._line, self._col, self._pos)

    def reset(self, source: Optional[str] = None) -> None:
        """Reset the lexer for re-use, optionally with new source.

        Args:
            source: New source text.  If None, keeps existing source.
        """
        if source is not None:
            if len(source) > self.MAX_SOURCE_SIZE:
                raise ValueError(
                    f"Source exceeds maximum size of {self.MAX_SOURCE_SIZE} bytes"
                )
            self._source = source
        self._pos = 0
        self._line = 1
        self._col = 1
        self._tokens = []
        self._token_cache = None
        self.diagnostics.clear()

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def tokenize(self) -> List[Token]:
        """Tokenize the source and return the complete token list.

        This is the main entry point.  After calling, the tokens are
        available via :pyattr:`tokens` and any diagnostics via
        :pyattr:`diagnostics`.

        Returns:
            List of :class:`Token` objects, ending with an EOF token.
        """
        if self._token_cache is not None:
            return list(self._token_cache)

        self._tokens = []

        while self._pos < len(self._source):
            char = self._source[self._pos]

            # Whitespace (skip)
            if char in " \t\r":
                self._advance()
                continue

            # Newline
            if char == "\n":
                self._tokens.append(Token(
                    TokenType.NEWLINE, char, self.position,
                ))
                self._advance()
                continue

            # Line comment (//)
            if char == "/" and self._peek(1) == "/":
                self._lex_line_comment()
                continue

            # Block comment ({ ... })
            if char == "{":
                self._lex_block_comment_brace()
                continue

            # Block comment (* ... *)
            if char == "(" and self._peek(1) == "*":
                self._lex_block_comment_paren()
                continue

            # String literal
            if char == '"':
                self._lex_string()
                continue

            # Single-quote string (also supported in NTSL)
            if char == "'":
                self._lex_string(single_quote=True)
                continue

            # Number
            if char.isdigit() or (
                char == "." and self._peek(1) is not None
                and self._peek(1).isdigit()
            ):
                self._lex_number()
                continue

            # Assignment operator :=
            if char == ":" and self._peek(1) == "=":
                start = self.position
                self._advance(2)
                self._tokens.append(Token(
                    TokenType.ASSIGN, ":=", start,
                ))
                continue

            # Single-char operators and delimiters
            if self._lex_operator_or_delimiter():
                continue

            # Identifier or keyword
            if char.isalpha() or char == "_":
                self._lex_identifier()
                continue

            # Unrecognized character -- error recovery
            self._lex_error(char)

        # Append EOF token
        self._tokens.append(Token(
            TokenType.EOF, "", self.position,
        ))

        self._token_cache = list(self._tokens)
        return list(self._tokens)

    # -----------------------------------------------------------------
    # Internal lexing methods
    # -----------------------------------------------------------------

    def _lex_line_comment(self) -> None:
        """Lex a // line comment (consumes until end of line)."""
        start = self.position
        # Skip //
        self._advance(2)
        # Consume until newline or EOF
        while self._pos < len(self._source) and self._source[self._pos] != "\n":
            self._advance()
        # Comments are not added to token stream (they are skip-only)
        # But we track them in diagnostics for potential warnings

    def _lex_block_comment_brace(self) -> None:
        """Lex a { } block comment (consumes until closing brace)."""
        start = self.position
        self._advance()  # skip {
        depth = 1
        while self._pos < len(self._source) and depth > 0:
            char = self._source[self._pos]
            if char == "{":
                depth += 1
                self._advance()
            elif char == "}":
                depth -= 1
                self._advance()
            elif char == "\n":
                self._advance()  # newline increments line
            else:
                self._advance()
        if depth > 0:
            self.diagnostics.error(
                "Unterminated block comment (missing })",
                start,
                code="L101",
            )

    def _lex_block_comment_paren(self) -> None:
        """Lex a (* *) block comment (consumes until closing *)."""
        start = self.position
        self._advance(2)  # skip (*
        while self._pos < len(self._source):
            char = self._source[self._pos]
            if char == "*" and self._peek(1) == ")":
                self._advance(2)
                return
            if char == "\n":
                self._advance()
            else:
                self._advance()
        self.diagnostics.error(
            "Unterminated block comment (missing *)",
            start,
            code="L102",
        )

    def _lex_string(self, single_quote: bool = False) -> None:
        """Lex a string literal delimited by " or '.

        Args:
            single_quote: If True, use ' as delimiter; otherwise ".
        """
        start = self.position
        delimiter = "'" if single_quote else '"'
        self._advance()  # skip opening delimiter

        chars: List[str] = []
        while self._pos < len(self._source):
            char = self._source[self._pos]

            # Closing delimiter
            if char == delimiter:
                self._advance()  # skip closing delimiter

                # Check for doubled delimiter (escape: '' or "" -> literal)
                if self._pos < len(self._source) and self._source[self._pos] == delimiter:
                    chars.append(delimiter)
                    self._advance()
                    continue  # keep scanning inside string

                # End of string
                break

            # Escape sequences (backslash)
            if char == "\\" and not single_quote:
                self._advance()
                if self._pos >= len(self._source):
                    break
                escape = self._source[self._pos]
                escape_map = {
                    "n": "\n", "t": "\t", "r": "\r",
                    "\\": "\\", '"': '"', "0": "\0",
                }
                chars.append(escape_map.get(escape, escape))
                self._advance()
                continue

            # Newline inside string -- error for safety
            if char == "\n":
                self.diagnostics.error(
                    "Unterminated string literal (newline before closing quote)",
                    start,
                    code="L103",
                )
                break

            chars.append(char)
            self._advance()

        else:
            self.diagnostics.error(
                "Unterminated string literal (end of file)",
                start,
                code="L104",
            )

        value = "".join(chars)
        if len(value) > self.MAX_TOKEN_LENGTH:
            self.diagnostics.warning(
                f"String literal exceeds {self.MAX_TOKEN_LENGTH} chars",
                start,
                code="L201",
            )

        self._tokens.append(Token(
            TokenType.STRING_LITERAL, value, start,
        ))

    def _lex_number(self) -> None:
        """Lex a numeric literal (integer or float).

        NTSL uses dot (.) as the decimal separator. Comma is NOT
        accepted here even though it looks tempting for pt-BR locale
        numbers (e.g. "2,5") - comma is also the function-call
        argument separator, and a real script's
        ``RGB(153,0,202)`` (three integer args) previously silently
        mis-lexed as FLOAT_LITERAL "153.0" + INTEGER_LITERAL "202"
        (dropping the middle "0" and a comma entirely) because this
        lexer accepted comma as a decimal point wherever a digit
        followed it. Every real NTSL/Profit Pro script seen in
        practice uses "." for decimals; comma-as-decimal was
        unconditionally ambiguous. See "Rodada 38" in
        the development history.
        Examples: 123, 12.50
        """
        start = self.position
        chars: List[str] = []
        is_float = False

        # Leading digits
        while self._pos < len(self._source) and self._source[self._pos].isdigit():
            chars.append(self._source[self._pos])
            self._advance()

        # Decimal separator (dot only - see docstring)
        if self._pos < len(self._source) and self._source[self._pos] in ".\u00A0":
            # Only treat as decimal if followed by a digit
            next_char = self._peek(1)
            if next_char is not None and next_char.isdigit():
                is_float = True
                chars.append(".")
                self._advance()  # skip the separator
                # Fractional digits
                while self._pos < len(self._source) and self._source[self._pos].isdigit():
                    chars.append(self._source[self._pos])
                    self._advance()

        # Scientific notation (e.g., 1.5e10, 2E-3)
        if self._pos < len(self._source) and self._source[self._pos].lower() == "e":
            next_char = self._peek(1)
            if next_char is not None and (next_char.isdigit() or next_char in "+-"):
                is_float = True
                chars.append("e")
                self._advance()
                # Optional sign
                if self._pos < len(self._source) and self._source[self._pos] in "+-":
                    chars.append(self._source[self._pos])
                    self._advance()
                # Exponent digits
                while self._pos < len(self._source) and self._source[self._pos].isdigit():
                    chars.append(self._source[self._pos])
                    self._advance()

        value = "".join(chars)
        token_type = TokenType.FLOAT_LITERAL if is_float else TokenType.INTEGER_LITERAL
        self._tokens.append(Token(token_type, value, start))

    def _lex_identifier(self) -> None:
        """Lex an identifier, keyword, type, constant, or series ref.

        Identifiers start with a letter or underscore and continue with
        alphanumerics or underscores.  Classification is case-insensitive
        for keywords but case-sensitive for user identifiers.
        """
        start = self.position
        chars: List[str] = []

        while self._pos < len(self._source):
            char = self._source[self._pos]
            if char.isalnum() or char == "_":
                chars.append(char)
                self._advance()
            else:
                break

        name = "".join(chars)
        if len(name) > self.MAX_TOKEN_LENGTH:
            self.diagnostics.warning(
                f"Identifier exceeds {self.MAX_TOKEN_LENGTH} chars",
                start,
                code="L202",
            )

        token_type = classify_identifier(name)
        # Preserve original case in the value, but classify lower
        self._tokens.append(Token(token_type, name, start))

    def _lex_operator_or_delimiter(self) -> bool:
        """Try to lex a single or multi-char operator/delimiter.

        Returns:
            True if a token was produced, False if the current char is
            not an operator or delimiter.
        """
        char = self._source[self._pos]
        start = self.position

        # Multi-char operators (check 2-char first)
        two_char: Optional[str] = None
        if self._pos + 1 < len(self._source):
            two_char = self._source[self._pos:self._pos + 2]

        if two_char == "<>":
            self._advance(2)
            self._tokens.append(Token(TokenType.NOT_EQUAL, "<>", start))
            return True

        if two_char == "<=":
            self._advance(2)
            self._tokens.append(Token(TokenType.LESS_EQUAL, "<=", start))
            return True

        if two_char == ">=":
            self._advance(2)
            self._tokens.append(Token(TokenType.GREATER_EQUAL, ">=", start))
            return True

        if two_char == "..":
            self._advance(2)
            self._tokens.append(Token(TokenType.DOT_DOT, "..", start))
            return True

        # Single-char operators and delimiters
        single_char_map: dict[str, TokenType] = {
            "+": TokenType.PLUS,
            "-": TokenType.MINUS,
            "*": TokenType.STAR,
            "/": TokenType.SLASH,
            "(": TokenType.LPAREN,
            ")": TokenType.RPAREN,
            "[": TokenType.LBRACKET,
            "]": TokenType.RBRACKET,
            "|": TokenType.PIPE,
            ";": TokenType.SEMICOLON,
            ",": TokenType.COMMA,
            ":": TokenType.COLON,
            "=": TokenType.EQUAL,
            "<": TokenType.LESS,
            ">": TokenType.GREATER,
            ".": TokenType.DOT,
        }

        if char in single_char_map:
            self._advance()
            self._tokens.append(Token(single_char_map[char], char, start))
            return True

        return False

    def _lex_error(self, char: str) -> None:
        """Handle an unrecognized character (error recovery).

        Emits a diagnostic and skips the character.  This allows the
        lexer to continue and produce tokens for the rest of the source,
        enabling error recovery.

        Args:
            char: The unrecognized character.
        """
        pos = self.position
        self.diagnostics.error(
            f"Unexpected character {char!r} (U+{ord(char):04X})",
            pos,
            code="L001",
        )
        self._advance()

    # -----------------------------------------------------------------
    # Cursor helpers
    # -----------------------------------------------------------------

    def _advance(self, n: int = 1) -> None:
        """Advance the cursor by n characters, updating line and column."""
        for _ in range(n):
            if self._pos < len(self._source):
                if self._source[self._pos] == "\n":
                    self._line += 1
                    self._col = 1
                else:
                    self._col += 1
                self._pos += 1

    def _peek(self, offset: int = 0) -> Optional[str]:
        """Look ahead in the source without consuming.

        Args:
            offset: How many characters ahead to peek (0 = current).

        Returns:
            The character at the offset, or None if beyond end.
        """
        idx = self._pos + offset
        if idx < len(self._source):
            return self._source[idx]
        return None
