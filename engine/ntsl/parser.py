"""Recursive descent parser for the NTSL language.

Parses the token stream produced by :class:`Lexer` into an AST rooted
at :class:`ProgramNode`.  Implements correct operator precedence for
NTSL expressions, full statement parsing, and error recovery via
diagnostics.

Operator precedence (lowest to highest)::

    1. or            (logical OR)
    2. and           (logical AND)
    3. not           (unary NOT)
    4. = <> < > <= >= (relational)
    5. + -           (additive)
    6. * /           (multiplicative)
    7. unary -       (unary minus)
    8. [ ] ( ) .     (postfix: series/array access, call, member)

Grammar summary (NTSL)::

    program     ::= input_section? decl_section? code_section
    input_section ::= "input" input_decl (";" input_decl)*
    input_decl  ::= IDENT "(" expr ")"
    decl_section ::= "const" const_decl* | "var" var_decl*
    var_decl    ::= IDENT ":" type_spec (";" IDENT ":" type_spec)*
    type_spec   ::= type_name | "array" "[" expr ".." expr "]" "of" type_name
    code_section::= "begin" stmt* "end"
    stmt        ::= assign_stmt | if_stmt | for_stmt | while_stmt
                 | repeat_stmt | expr_stmt | block_stmt
    assign_stmt ::= lvalue ":=" expr
    if_stmt     ::= "if" expr "then" stmt ("else" stmt)?
    for_stmt    ::= "for" IDENT ":=" expr ("to"|"downto") expr "do" stmt
    while_stmt  ::= "while" expr "do" stmt
    repeat_stmt ::= "repeat" block "until" expr
    expr        ::= or_expr
    or_expr     ::= and_expr ("or" and_expr)*
    and_expr    ::= not_expr ("and" not_expr)*
    not_expr    ::= "not" not_expr | rel_expr
    rel_expr    ::= add_expr (("="|"<>"|"<"|">"|"<="|">=") add_expr)*
    add_expr    ::= mul_expr (("+"|"-") mul_expr)*
    mul_expr    ::= unary (("*"|"/") unary)*
    unary       ::= "-" unary | postfix
    postfix     ::= primary ("[" expr "]" | "." IDENT | "(" args ")")*
    primary     ::= INTEGER | FLOAT | STRING | "true" | "false"
                 | IDENT | "(" expr ")"
"""
from __future__ import annotations

from typing import List, Optional, Set

from .ast_nodes import (
    ArrayAccessExpression,
    AssignmentStatement,
    BinaryExpression,
    BlockStatement,
    ConstDeclaration,
    ExpressionNode,
    ExpressionStatement,
    ForStatement,
    FunctionCallExpression,
    FunctionDeclaration,
    IdentifierExpression,
    IfStatement,
    InputDeclaration,
    LineIndexExpression,
    LiteralExpression,
    MemberAccessExpression,
    Parameter,
    ProcedureDeclaration,
    ProgramNode,
    RepeatStatement,
    SeriesAccessExpression,
    StatementNode,
    TradingStatement,
    UnaryExpression,
    VariableDeclaration,
    WhileStatement,
)
from .diagnostics import DiagnosticCollector
from .tokens import SourcePosition, Token, TokenType


class ParseError(Exception):
    """Raised when the parser encounters a fatal error.

    The error is caught internally for recovery; the actual diagnostic
    is recorded in the :class:`DiagnosticCollector`.
    """


# ---------------------------------------------------------------------------
# Known trading function names (for TradingStatement detection)
# ---------------------------------------------------------------------------

TRADING_FUNCTIONS: frozenset[str] = frozenset({
    "buy", "sell", "buyatmarket", "sellatmarket",
    "buytolimit", "selllimit", "buystop", "sellstop",
    "buytocover", "selltocover",
    "buytocoveratmarket", "selltocoveratmarket",
    "buytocoverlimit", "selltocoverlimit",
    "buytocoverstop", "selltocoverstop",
    "buyposition", "buypositionqty",
    "closeposition", "cancelpendingorders",
    "plot", "plotn",
    "plottext", "paintbar", "noplot",
    "alert", "consolelog",
    "setplotcolor", "setplotstyle", "setplotwidth",
    "getplotcolor", "getplotwidth",
    "xray",
} | {f"plot{n}" for n in range(2, 100)})


class Parser:
    """Recursive descent parser for NTSL source code.

    Consumes a token list (typically from :class:`Lexer.tokenize()`)
    and produces a :class:`ProgramNode` AST.

    Example::

        from engine.ntsl import Lexer, Parser

        lexer = Lexer(source)
        tokens = lexer.tokenize()

        parser = Parser(tokens, lexer.diagnostics)
        ast = parser.parse_program()

        if parser.diagnostics.has_errors():
            for err in parser.diagnostics.errors():
                print(err)
    """

    def __init__(
        self,
        tokens: List[Token],
        diagnostics: Optional[DiagnosticCollector] = None,
    ) -> None:
        """Initialize the parser with a token list.

        Args:
            tokens: Token list from the lexer (including EOF).
            diagnostics: Optional diagnostic collector.  If None, a
                fresh one is created.  Typically passed from the lexer
                to continue accumulating diagnostics.
        """
        # Filter out NEWLINE tokens -- they're irrelevant for parsing
        self._tokens: List[Token] = [
            t for t in tokens if t.type != TokenType.NEWLINE
        ]
        self._pos: int = 0
        self.diagnostics: DiagnosticCollector = (
            diagnostics if diagnostics is not None
            else DiagnosticCollector()
        )
        # >0 while parsing the index between a "|...|" pair, so a nested
        # "|" (there is none in practice, but the postfix loop would
        # otherwise greedily reinterpret the CLOSING "|" as opening a
        # new nested LineIndexExpression) is left for _expect() to
        # consume instead of being swallowed here. See _parse_postfix.
        self._pipe_depth: int = 0

    def _peek_type(self, offset: int = 0) -> TokenType:
        """Look ahead at a future token type without consuming.

        Args:
            offset: How many tokens ahead to look (0 = current).

        Returns:
            The :class:`TokenType` at that offset, or
            :attr:`TokenType.EOF` if out of range.
        """
        idx = self._pos + offset
        if idx < 0 or idx >= len(self._tokens):
            return TokenType.EOF
        return self._tokens[idx].type

    @property
    def current(self) -> Token:
        """Return the current token (or EOF if at end)."""
        if self._pos < len(self._tokens):
            return self._tokens[self._pos]
        # Return a synthetic EOF token
        return self._tokens[-1] if self._tokens else Token(
            TokenType.EOF, "", SourcePosition()
        )

    @property
    def peek(self) -> Token:
        """Return the token after the current one."""
        if self._pos + 1 < len(self._tokens):
            return self._tokens[self._pos + 1]
        return self._tokens[-1] if self._tokens else Token(
            TokenType.EOF, "", SourcePosition()
        )

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def parse_program(self) -> ProgramNode:
        """Parse a complete NTSL program and return the AST root.

        Returns:
            A :class:`ProgramNode` representing the full strategy.
        """
        start_pos = self.current.position

        inputs: List[InputDeclaration] = []
        declarations: List = []
        body: Optional[BlockStatement] = None

        # Parse optional sections in any order (input, var, const,
        # function, procedure can appear in flexible order per NTSL).
        # Multiple var/const sections are allowed.
        seen_sections: set[TokenType] = set()
        while self.current.type in (
            TokenType.INPUT, TokenType.VAR, TokenType.CONST,
            TokenType.FUNCTION, TokenType.PROCEDURE,
        ):
            ttype = self.current.type
            if ttype == TokenType.INPUT and ttype not in seen_sections:
                inputs = self._parse_input_section()
                seen_sections.add(ttype)
            elif ttype == TokenType.INPUT and ttype in seen_sections:
                # Second 'input' keyword — NTSL allows only one input
                # section.  Treat as error and break to avoid infinite loop.
                self._error(
                    "Duplicate 'input' section — only one input section "
                    "is allowed.  Use 'input Name1(val1); Name2(val2);'",
                    self.current,
                )
                break
            elif ttype == TokenType.VAR:
                declarations.extend(self._parse_var_section())
            elif ttype == TokenType.CONST:
                declarations.extend(self._parse_const_section())
            elif ttype == TokenType.FUNCTION:
                declarations.append(self._parse_function_declaration())
            elif ttype == TokenType.PROCEDURE:
                declarations.append(self._parse_procedure_declaration())

        # Parse code section (begin...end)
        if self.current.type == TokenType.BEGIN:
            body = self._parse_block()
            # Accept optional trailing semicolon after the final 'end'
            if self.current.type == TokenType.SEMICOLON:
                self._advance()
            # Accept the standard Pascal-style program terminator: a "."
            # right after the final 'end' (every example in the manual
            # ends with "end.") - previously fell through to the
            # "unexpected trailing token" branch below, flagging every
            # single valid script as a compile error. That went unnoticed
            # because a separate bug (DiagnosticReport never actually
            # reporting has_errors=True) silently swallowed it - now that
            # that gate works, this one has to too.
            if self.current.type == TokenType.DOT:
                self._advance()
        elif self.current.type != TokenType.EOF:
            self._error(
                f"Expected 'begin' but found {self.current.type.name}",
                self.current,
            )

        # Check for trailing tokens
        if self.current.type != TokenType.EOF:
            self._error(
                f"Unexpected token {self.current.type.name} after end of program",
                self.current,
            )

        return ProgramNode(
            position=start_pos,
            inputs=inputs,
            declarations=declarations,
            body=body,
        )

    # -----------------------------------------------------------------
    # Input section
    # -----------------------------------------------------------------

    def _parse_input_section(self) -> List[InputDeclaration]:
        """Parse the input section: 'input' decl (';' decl)* ';'?

        Returns:
            List of :class:`InputDeclaration` nodes.
        """
        self._expect(TokenType.INPUT)
        inputs: List[InputDeclaration] = []

        # A declared name may lexically collide with a built-in series
        # name (e.g. "Quantidade", "Volume") and get tokenized as
        # SERIES_REF instead of IDENTIFIER - Profit Pro allows this
        # shadowing in declarations, so the parser must too, or a
        # perfectly valid real-world script (Input Quantidade(1); ...)
        # fails to compile here while it compiles fine there.
        while self.current.type in (TokenType.IDENTIFIER, TokenType.SERIES_REF):
            name = self.current.value
            pos = self.current.position
            self._advance()

            # Expect ( initial_value )
            if self.current.type == TokenType.LPAREN:
                self._advance()
                initial_value = self._parse_expression()
                self._expect(TokenType.RPAREN)
            else:
                initial_value = None

            inputs.append(InputDeclaration(
                position=pos,
                name=name,
                initial_value=initial_value,
            ))

            # Optional semicolon between inputs
            if self.current.type == TokenType.SEMICOLON:
                self._advance()

        return inputs

    # -----------------------------------------------------------------
    # Const section
    # -----------------------------------------------------------------

    def _parse_const_section(self) -> List[ConstDeclaration]:
        """Parse the const section: 'const' NAME = value.

        Returns:
            List of :class:`ConstDeclaration` nodes.
        """
        self._expect(TokenType.CONST)
        consts: List[ConstDeclaration] = []

        # See the matching comment in _parse_input_section: a const name
        # may collide with a built-in series name and lex as SERIES_REF.
        while self.current.type in (TokenType.IDENTIFIER, TokenType.SERIES_REF):
            name = self.current.value
            pos = self.current.position
            self._advance()

            # Expect = value
            self._expect(TokenType.EQUAL)
            value = self._parse_expression()

            consts.append(ConstDeclaration(
                position=pos,
                name=name,
                value=value,
            ))

            # Semicolon
            if self.current.type == TokenType.SEMICOLON:
                self._advance()

        return consts

    # -----------------------------------------------------------------
    # Var section
    # -----------------------------------------------------------------

    def _parse_var_section(self) -> List[VariableDeclaration]:
        """Parse the var section: 'var' decl (';' decl)*.

        Each decl: IDENT ":" type_spec
        type_spec: type_name | "array" "[" expr ".." expr "]" "of" type_name

        Returns:
            List of :class:`VariableDeclaration` nodes.
        """
        self._expect(TokenType.VAR)
        declarations: List[VariableDeclaration] = []

        while self._current_is_type_or_identifier():
            # Could be multiple names: a, b, c : Type (NTSL supports this)
            names: List[str] = []
            pos = self.current.position

            # First name
            names.append(self.current.value)
            self._advance()

            # Additional names separated by commas
            while self.current.type == TokenType.COMMA:
                self._advance()
                names.append(self.current.value)
                self._advance()

            # Expect colon
            self._expect(TokenType.COLON)

            # Parse type spec
            is_array = False
            array_size = None
            array_element_type = ""
            var_type = ""

            if self.current.type == TokenType.ARRAY:
                is_array = True
                self._advance()
                self._expect(TokenType.LBRACKET)
                # Parse start..end
                array_size = self._parse_expression()
                if self.current.type == TokenType.DOT_DOT:
                    # O operador e o proprio '..' (antes era o ultimo token
                    # da expressao final, e o runtime nao tinha como saber
                    # que [1..6] e faixa e nao [1 + 6]).
                    faixa = self.current
                    self._advance()
                    end_expr = self._parse_expression()
                    # Combined range expression
                    array_size = BinaryExpression(
                        position=array_size.position,
                        left=array_size,
                        operator=faixa,
                        right=end_expr,
                    )
                self._expect(TokenType.RBRACKET)
                self._expect(TokenType.OF)
                array_element_type = self.current.value
                self._advance()
            elif self._current_is_type():
                var_type = self.current.value
                self._advance()
            else:
                self._error(
                    f"Expected type name but found {self.current.type.name}",
                    self.current,
                )

            # Create a declaration for each name
            for name in names:
                declarations.append(VariableDeclaration(
                    position=pos,
                    name=name,
                    var_type=var_type,
                    is_array=is_array,
                    array_size=array_size,
                    array_element_type=array_element_type,
                ))

            # Semicolon
            if self.current.type == TokenType.SEMICOLON:
                self._advance()

        return declarations

    # -----------------------------------------------------------------
    # Function/Procedure declarations
    # -----------------------------------------------------------------

    def _parse_function_declaration(self) -> FunctionDeclaration:
        """Parse a function declaration.

        Returns:
            A :class:`FunctionDeclaration` node.
        """
        pos = self.current.position
        self._expect(TokenType.FUNCTION)

        # Function name
        name = self.current.value
        self._advance()

        # Parameters
        parameters = self._parse_parameters()

        # Return type
        self._expect(TokenType.COLON)
        return_type = self.current.value
        self._advance()

        # Semicolon
        self._expect(TokenType.SEMICOLON)

        # Optional local var section
        local_vars: List[VariableDeclaration] = []
        if self.current.type == TokenType.VAR:
            local_vars = self._parse_var_section()

        # Body
        body = self._parse_block()

        # Optional trailing semicolon
        if self.current.type == TokenType.SEMICOLON:
            self._advance()

        return FunctionDeclaration(
            position=pos,
            name=name,
            parameters=parameters,
            return_type=return_type,
            body=body,
            local_vars=local_vars,
        )

    def _parse_procedure_declaration(self) -> ProcedureDeclaration:
        """Parse a procedure declaration.

        Returns:
            A :class:`ProcedureDeclaration` node.
        """
        pos = self.current.position
        self._expect(TokenType.PROCEDURE)

        # Procedure name
        name = self.current.value
        self._advance()

        # Parameters
        parameters = self._parse_parameters()

        # Semicolon
        self._expect(TokenType.SEMICOLON)

        # Optional local var section
        local_vars: List[VariableDeclaration] = []
        if self.current.type == TokenType.VAR:
            local_vars = self._parse_var_section()

        # Body
        body = self._parse_block()

        # Optional trailing semicolon
        if self.current.type == TokenType.SEMICOLON:
            self._advance()

        return ProcedureDeclaration(
            position=pos,
            name=name,
            parameters=parameters,
            body=body,
            local_vars=local_vars,
        )

    def _parse_parameters(self) -> List[Parameter]:
        """Parse function/procedure parameters.

        (param1 : Type; param2 : Type; ...)

        Returns:
            List of :class:`Parameter` objects.
        """
        parameters: List[Parameter] = []

        if self.current.type != TokenType.LPAREN:
            return parameters

        self._advance()  # skip (

        while self.current.type != TokenType.RPAREN:
            # Parse one or more names with the same type
            names: List[str] = []
            pos = self.current.position

            names.append(self.current.value)
            self._advance()

            while self.current.type == TokenType.COMMA:
                self._advance()
                names.append(self.current.value)
                self._advance()

            # Expect colon
            self._expect(TokenType.COLON)

            # Type
            param_type = self.current.value
            self._advance()

            for name in names:
                parameters.append(Parameter(
                    name=name,
                    param_type=param_type,
                    position=pos,
                ))

            # Semicolon separates parameter groups
            if self.current.type == TokenType.SEMICOLON:
                self._advance()

        self._expect(TokenType.RPAREN)
        return parameters

    # -----------------------------------------------------------------
    # Block and statements
    # -----------------------------------------------------------------

    def _parse_block(self) -> BlockStatement:
        """Parse a begin...end block.

        Returns:
            A :class:`BlockStatement` node.
        """
        pos = self.current.position
        self._expect(TokenType.BEGIN)

        statements: List[StatementNode] = []

        while self.current.type != TokenType.END and self.current.type != TokenType.EOF:
            stmt = self._parse_statement()
            if stmt is not None:
                statements.append(stmt)

            # Semicolons separate statements
            if self.current.type == TokenType.SEMICOLON:
                self._advance()
            elif self.current.type not in (
                TokenType.END, TokenType.EOF,
                TokenType.ELSE, TokenType.UNTIL,
            ):
                # Missing semicolon -- error but continue
                self._error(
                    f"Expected ';' but found {self.current.type.name}",
                    self.current,
                )
                self._advance()

        self._expect(TokenType.END)
        return BlockStatement(position=pos, statements=statements)

    def _parse_statement(self) -> Optional[StatementNode]:
        """Parse a single statement.

        Dispatches to the appropriate statement parser based on the
        current token.

        Returns:
            A :class:`StatementNode` or None on error.
        """
        pos = self.current.position

        if self.current.type == TokenType.BEGIN:
            return self._parse_block()

        if self.current.type == TokenType.IF:
            return self._parse_if_statement()

        if self.current.type == TokenType.FOR:
            return self._parse_for_statement()

        if self.current.type == TokenType.WHILE:
            return self._parse_while_statement()

        if self.current.type == TokenType.REPEAT:
            return self._parse_repeat_statement()

        # Assignment or expression statement
        # Both start with an identifier or series ref
        if self.current.type in (
            TokenType.IDENTIFIER, TokenType.SERIES_REF,
        ):
            return self._parse_assignment_or_expression_statement()

        # Empty statement (just a semicolon)
        if self.current.type == TokenType.SEMICOLON:
            return None

        # Unexpected token
        self._error(
            f"Unexpected token {self.current.type.name} in statement",
            self.current,
        )
        self._advance()
        return None

    def _parse_if_statement(self) -> IfStatement:
        """Parse an if-then-else statement.

        Returns:
            An :class:`IfStatement` node.
        """
        pos = self.current.position
        self._expect(TokenType.IF)

        # Condition
        condition = self._parse_expression()

        # Then
        self._expect(TokenType.THEN)
        then_branch = self._parse_statement()

        # In NTSL, a semicolon may appear between the then-branch and else.
        # Only consume it if the NEXT token is ELSE; otherwise the semicolon
        # belongs to the enclosing block's statement separator.
        if (
            self.current.type == TokenType.SEMICOLON
            and self._peek_type(1) == TokenType.ELSE
        ):
            self._advance()

        # Optional else
        else_branch: Optional[StatementNode] = None
        if self.current.type == TokenType.ELSE:
            self._advance()
            else_branch = self._parse_statement()

        return IfStatement(
            position=pos,
            condition=condition,
            then_branch=then_branch,
            else_branch=else_branch,
        )

    def _parse_for_statement(self) -> ForStatement:
        """Parse a for-to/downto-do statement.

        Returns:
            A :class:`ForStatement` node.
        """
        pos = self.current.position
        self._expect(TokenType.FOR)

        # Loop variable
        loop_var = self.current.value
        self._advance()

        # :=
        self._expect(TokenType.ASSIGN)

        # Start expression
        start = self._parse_expression()

        # to or downto
        is_downto = False
        if self.current.type == TokenType.TO:
            self._advance()
        elif self.current.type == TokenType.DOWNTO:
            is_downto = True
            self._advance()
        else:
            self._error(
                f"Expected 'to' or 'downto' but found {self.current.type.name}",
                self.current,
            )

        # End expression
        end = self._parse_expression()

        # do
        self._expect(TokenType.DO)

        # Body
        body = self._parse_statement()

        return ForStatement(
            position=pos,
            loop_var=loop_var,
            start=start,
            end=end,
            is_downto=is_downto,
            body=body,
        )

    def _parse_while_statement(self) -> WhileStatement:
        """Parse a while-do statement.

        Returns:
            A :class:`WhileStatement` node.
        """
        pos = self.current.position
        self._expect(TokenType.WHILE)

        condition = self._parse_expression()

        self._expect(TokenType.DO)

        body = self._parse_statement()

        return WhileStatement(
            position=pos,
            condition=condition,
            body=body,
        )

    def _parse_repeat_statement(self) -> RepeatStatement:
        """Parse a repeat-until statement.

        Returns:
            A :class:`RepeatStatement` node.
        """
        pos = self.current.position
        self._expect(TokenType.REPEAT)

        # Body is a block of statements until 'until'
        statements: List[StatementNode] = []
        while (
            self.current.type != TokenType.UNTIL
            and self.current.type != TokenType.EOF
        ):
            stmt = self._parse_statement()
            if stmt is not None:
                statements.append(stmt)
            if self.current.type == TokenType.SEMICOLON:
                self._advance()
            elif self.current.type not in (
                TokenType.UNTIL, TokenType.EOF,
            ):
                self._error(
                    f"Expected ';' but found {self.current.type.name}",
                    self.current,
                )
                self._advance()

        self._expect(TokenType.UNTIL)

        condition = self._parse_expression()

        return RepeatStatement(
            position=pos,
            body=BlockStatement(position=pos, statements=statements),
            condition=condition,
        )

    def _parse_assignment_or_expression_statement(self) -> StatementNode:
        """Parse an assignment or expression statement.

        If the next token after the left-hand-side is ':=', it's an
        assignment.  Otherwise it's an expression statement (e.g.,
        a function call like ``BuyAtMarket;`` or ``Plot(x);``).

        Returns:
            An :class:`AssignmentStatement` or :class:`ExpressionStatement`.
        """
        pos = self.current.position

        # Parse the left-hand side (identifier with optional [] or .)
        target = self._parse_postfix()

        # Check for assignment
        if self.current.type == TokenType.ASSIGN:
            self._advance()
            value = self._parse_expression()
            return AssignmentStatement(
                position=pos,
                target=target,
                value=value,
            )

        # It's an expression statement
        # If the target is just an identifier that matches a trading
        # function name, treat it as a no-argument function call.
        if (
            isinstance(target, IdentifierExpression)
            and target.name.lower() in TRADING_FUNCTIONS
        ):
            target = FunctionCallExpression(
                position=target.position,
                function_name=target.name,
                arguments=[],
            )

        # Check if it's a trading function call
        if (
            isinstance(target, FunctionCallExpression)
            and target.function_name.lower() in TRADING_FUNCTIONS
        ):
            return TradingStatement(
                position=pos,
                expression=target,
            )

        return ExpressionStatement(
            position=pos,
            expression=target,
        )

    # -----------------------------------------------------------------
    # Expressions (operator precedence climbing)
    # -----------------------------------------------------------------

    def _parse_expression(self) -> ExpressionNode:
        """Parse an expression (entry point for expression parsing).

        Delegates to or-level (lowest precedence).

        Returns:
            An :class:`ExpressionNode`.
        """
        return self._parse_or()

    def _parse_or(self) -> ExpressionNode:
        """Parse logical OR expression.

        or_expr ::= and_expr ("or" and_expr)*

        Returns:
            An :class:`ExpressionNode`.
        """
        left = self._parse_and()

        while self.current.type == TokenType.OR:
            op = self.current
            self._advance()
            right = self._parse_and()
            left = BinaryExpression(
                position=left.position,
                left=left,
                operator=op,
                right=right,
            )

        return left

    def _parse_and(self) -> ExpressionNode:
        """Parse logical AND expression.

        and_expr ::= not_expr ("and" not_expr)*

        Returns:
            An :class:`ExpressionNode`.
        """
        left = self._parse_not()

        while self.current.type == TokenType.AND:
            op = self.current
            self._advance()
            right = self._parse_not()
            left = BinaryExpression(
                position=left.position,
                left=left,
                operator=op,
                right=right,
            )

        return left

    def _parse_not(self) -> ExpressionNode:
        """Parse logical NOT expression.

        not_expr ::= "not" not_expr | rel_expr

        Returns:
            An :class:`ExpressionNode`.
        """
        if self.current.type == TokenType.NOT:
            op = self.current
            self._advance()
            operand = self._parse_not()
            return UnaryExpression(
                position=op.position,
                operator=op,
                operand=operand,
            )

        return self._parse_relational()

    def _parse_relational(self) -> ExpressionNode:
        """Parse relational expression (=, <>, <, >, <=, >=).

        rel_expr ::= add_expr (("="|"<>"|"<"|">"|"<="|">=") add_expr)*

        Returns:
            An :class:`ExpressionNode`.
        """
        left = self._parse_additive()

        rel_ops: Set[TokenType] = {
            TokenType.EQUAL, TokenType.NOT_EQUAL,
            TokenType.LESS, TokenType.GREATER,
            TokenType.LESS_EQUAL, TokenType.GREATER_EQUAL,
        }

        while self.current.type in rel_ops:
            op = self.current
            self._advance()
            right = self._parse_additive()
            left = BinaryExpression(
                position=left.position,
                left=left,
                operator=op,
                right=right,
            )

        return left

    def _parse_additive(self) -> ExpressionNode:
        """Parse additive expression (+, -).

        add_expr ::= mul_expr (("+"|"-") mul_expr)*

        Returns:
            An :class:`ExpressionNode`.
        """
        left = self._parse_multiplicative()

        while self.current.type in (TokenType.PLUS, TokenType.MINUS):
            op = self.current
            self._advance()
            right = self._parse_multiplicative()
            left = BinaryExpression(
                position=left.position,
                left=left,
                operator=op,
                right=right,
            )

        return left

    def _parse_multiplicative(self) -> ExpressionNode:
        """Parse multiplicative expression (*, /).

        mul_expr ::= unary (("*"|"/") unary)*

        Returns:
            An :class:`ExpressionNode`.
        """
        left = self._parse_unary()

        while self.current.type in (TokenType.STAR, TokenType.SLASH):
            op = self.current
            self._advance()
            right = self._parse_unary()
            left = BinaryExpression(
                position=left.position,
                left=left,
                operator=op,
                right=right,
            )

        return left

    def _parse_unary(self) -> ExpressionNode:
        """Parse unary expression (-).

        unary ::= "-" unary | postfix

        Returns:
            An :class:`ExpressionNode`.
        """
        if self.current.type == TokenType.MINUS:
            op = self.current
            self._advance()
            operand = self._parse_unary()
            return UnaryExpression(
                position=op.position,
                operator=op,
                operand=operand,
            )

        return self._parse_postfix()

    def _parse_postfix(self) -> ExpressionNode:
        """Parse postfix expression (series access, member, call).

        postfix ::= primary ("[" expr "]" | "." IDENT | "(" args ")")*

        Returns:
            An :class:`ExpressionNode`.
        """
        expr = self._parse_primary()

        while True:
            if self.current.type == TokenType.LBRACKET:
                # Series or array access
                self._advance()
                index = self._parse_expression()
                self._expect(TokenType.RBRACKET)

                if isinstance(expr, IdentifierExpression):
                    name_lower = expr.name.lower()
                    # Series refs or any identifier with [] access
                    expr = SeriesAccessExpression(
                        position=expr.position,
                        series_name=expr.name,
                        index=index,
                    )
                elif isinstance(expr, ArrayAccessExpression):
                    # Chained access (rare but handle it)
                    expr = SeriesAccessExpression(
                        position=expr.position,
                        series_name=expr.array_name,
                        index=index,
                    )
                else:
                    # Indexing an arbitrary expression - most commonly a
                    # direct indicator call (e.g. RSI(14)[1],
                    # TopBottomDetector(3)[2]) written without an
                    # intermediate Var, a common real NTSL idiom. Keep
                    # the actual expression instead of stringifying the
                    # AST node into a garbage "series name" - the
                    # runtime resolves history for this via a
                    # per-call-site cache (see
                    # NTSLRuntime._eval_series_access).
                    expr = SeriesAccessExpression(
                        position=expr.position,
                        base_expression=expr,
                        index=index,
                    )

            elif self.current.type == TokenType.DOT:
                # Member access (e.g., WDOFUT.close)
                self._advance()
                member = self.current.value
                self._advance()

                if isinstance(expr, IdentifierExpression):
                    expr = MemberAccessExpression(
                        position=expr.position,
                        object_name=expr.name,
                        member_name=member,
                    )
                else:
                    self._error(
                        "Member access requires an identifier on the left",
                        self.current,
                    )

            elif self.current.type == TokenType.LPAREN:
                # Function call
                self._advance()
                args: List[ExpressionNode] = []

                while self.current.type != TokenType.RPAREN:
                    args.append(self._parse_expression())
                    if self.current.type == TokenType.COMMA:
                        self._advance()
                    elif self.current.type != TokenType.RPAREN:
                        self._error(
                            f"Expected ',' or ')' but found {self.current.type.name}",
                            self.current,
                        )
                        break

                self._expect(TokenType.RPAREN)

                # The function name is the identifier we parsed as primary
                if isinstance(expr, IdentifierExpression):
                    expr = FunctionCallExpression(
                        position=expr.position,
                        function_name=expr.name,
                        arguments=args,
                    )
                else:
                    self._error(
                        "Function call requires an identifier",
                        self.current,
                    )

            elif self.current.type == TokenType.PIPE and self._pipe_depth == 0:
                # Multi-line indicator output selector: expr | index |
                # (e.g. MACD(26,12,9)|1| for the histogram line). See
                # manual NTSL (Nelogica) 19.70, 19.30, 19.42, etc.
                self._advance()
                self._pipe_depth += 1
                index = self._parse_expression()
                self._pipe_depth -= 1
                self._expect(TokenType.PIPE)
                expr = LineIndexExpression(
                    position=expr.position,
                    call=expr,
                    index=index,
                )

            else:
                break

        return expr

    def _parse_primary(self) -> ExpressionNode:
        """Parse a primary expression (literals, identifiers, parens).

        primary ::= INTEGER | FLOAT | STRING | "true" | "false"
                 | IDENT | SERIES_REF | "(" expr ")"

        Returns:
            An :class:`ExpressionNode`.
        """
        pos = self.current.position
        token = self.current

        # Integer literal
        if token.type == TokenType.INTEGER_LITERAL:
            self._advance()
            return LiteralExpression(
                position=pos,
                value=token.value,
                literal_type=TokenType.INTEGER_LITERAL,
            )

        # Float literal
        if token.type == TokenType.FLOAT_LITERAL:
            self._advance()
            return LiteralExpression(
                position=pos,
                value=token.value,
                literal_type=TokenType.FLOAT_LITERAL,
            )

        # String literal
        if token.type == TokenType.STRING_LITERAL:
            self._advance()
            return LiteralExpression(
                position=pos,
                value=token.value,
                literal_type=TokenType.STRING_LITERAL,
            )

        # Boolean literals
        if token.type in (
            TokenType.TRUE, TokenType.FALSE,
            TokenType.VERDADEIRO, TokenType.FALSO,
        ):
            self._advance()
            return LiteralExpression(
                position=pos,
                value=token.value,
                literal_type=token.type,
            )

        # Constants (colors, math, etc.) -- treated as literal values
        if token.type in (
            TokenType.COLOR_CONST, TokenType.MATH_CONST,
            TokenType.FEED_CONST, TokenType.ORDER_SIDE_CONST,
            TokenType.OPTION_TYPE_CONST, TokenType.ORDER_TYPE_CONST,
            TokenType.TEXT_POSITION_CONST,
        ):
            self._advance()
            return LiteralExpression(
                position=pos,
                value=token.value,
                literal_type=token.type,
            )

        # Identifier or series reference
        if token.type in (TokenType.IDENTIFIER, TokenType.SERIES_REF):
            self._advance()
            return IdentifierExpression(
                position=pos,
                name=token.value,
            )

        # Parens, constant tokens used as function args, etc.
        if token.type == TokenType.LPAREN:
            self._advance()
            expr = self._parse_expression()
            self._expect(TokenType.RPAREN)
            return expr

        # Treat built-in function keyword 'Asset' like an identifier.
        # The postfix parser will handle the (args) part.
        if token.type == TokenType.ASSET:
            self._advance()
            return IdentifierExpression(
                position=pos,
                name="Asset",
            )

        # Error: unexpected token
        self._error(
            f"Unexpected token {token.type.name} in expression",
            token,
        )
        self._advance()
        # Return a dummy literal to allow continued parsing
        return LiteralExpression(
            position=pos,
            value="0",
            literal_type=TokenType.INTEGER_LITERAL,
        )

    # -----------------------------------------------------------------
    # Helper methods
    # -----------------------------------------------------------------

    def _advance(self, n: int = 1) -> None:
        """Advance the parser position by n tokens."""
        self._pos = min(self._pos + n, len(self._tokens))

    def _expect(self, ttype: TokenType) -> Optional[Token]:
        """Expect a specific token type; error if it doesn't match.

        Args:
            ttype: The expected token type.

        Returns:
            The matched token, or None if there was an error.
        """
        if self.current.type == ttype:
            token = self.current
            self._advance()
            return token

        self._error(
            f"Expected {ttype.name} but found {self.current.type.name}",
            self.current,
        )
        return None

    def _error(self, message: str, token: Optional[Token]) -> None:
        """Record a parser error diagnostic.

        Args:
            message: The error message.
            token: The token where the error occurred.
        """
        if token is not None:
            self.diagnostics.error(
                message,
                token.position,
                code="P001",
                source="parser",
            )

    def _current_is_type(self) -> bool:
        """Check if the current token is a type keyword."""
        return self.current.type in {
            TokenType.FLOAT_TYPE, TokenType.REAL_TYPE,
            TokenType.INTEGER_TYPE, TokenType.INTEIRO_TYPE,
            TokenType.BOOLEAN_TYPE, TokenType.BOOLEANO_TYPE,
            TokenType.SERIE_TYPE, TokenType.STRING_TYPE,
        }

    def _current_is_type_or_identifier(self) -> bool:
        """Check if the current token starts a variable declaration."""
        return (
            self.current.type in (TokenType.IDENTIFIER, TokenType.SERIES_REF)
            or self._current_is_type()
        )


def count_ast_nodes(ast: "ProgramNode") -> int:
    """Count total nodes in the AST."""
    count = 1  # Count the program node itself
    for node in ast.body:
        count += _count_node(node)
    return count


def _count_node(node: "ASTNode") -> int:
    """Recursively count nodes in the AST."""
    count = 1
    if hasattr(node, 'left'):
        count += _count_node(node.left)
    if hasattr(node, 'right') and node.right:
        count += _count_node(node.right)
    if hasattr(node, 'condition'):
        count += _count_node(node.condition)
    if hasattr(node, 'consequent'):
        count += _count_node(node.consequent)
    if hasattr(node, 'alternative') and node.alternative:
        count += _count_node(node.alternative)
    if hasattr(node, 'body'):
        if isinstance(node.body, list):
            for stmt in node.body:
                count += _count_node(stmt)
        else:
            count += _count_node(node.body)
    if hasattr(node, 'function'):
        count += _count_node(node.function)
    if hasattr(node, 'arguments'):
        for arg in node.arguments:
            count += _count_node(arg)
    if hasattr(node, 'variable'):
        count += _count_node(node.variable)
    if hasattr(node, 'value'):
        count += _count_node(node.value)
    if hasattr(node, 'variables'):
        for var in node.variables:
            count += _count_node(var)
    if hasattr(node, 'parameters'):
        for param in node.parameters:
            count += 1
    if hasattr(node, 'array'):
        count += _count_node(node.array)
    if hasattr(node, 'index'):
        count += _count_node(node.index)
    if hasattr(node, 'expression'):
        count += _count_node(node.expression)
    return count


def count_ast_nodes(ast: "ProgramNode") -> int:
    """Count total nodes in the AST."""
    count = 1  # Count the program node itself
    if hasattr(ast, "body") and isinstance(ast.body, list):
        for node in ast.body:
            count += _count_node(node)
    elif hasattr(ast, "body"):
        count += _count_node(ast.body)
    return count


def _count_node(node: "ASTNode") -> int:
    """Recursively count nodes in the AST."""
    count = 1
    if hasattr(node, "left"):
        count += _count_node(node.left)
    if hasattr(node, "right") and node.right:
        count += _count_node(node.right)
    if hasattr(node, "condition"):
        count += _count_node(node.condition)
    if hasattr(node, "consequent"):
        count += _count_node(node.consequent)
    if hasattr(node, "alternative") and node.alternative:
        count += _count_node(node.alternative)
    if hasattr(node, "body") and isinstance(node.body, list):
        for stmt in node.body:
            count += _count_node(stmt)
    elif hasattr(node, "body"):
        count += _count_node(node.body)
    if hasattr(node, "function"):
        count += _count_node(node.function)
    if hasattr(node, "arguments"):
        for arg in node.arguments:
            count += _count_node(arg)
    if hasattr(node, "variable"):
        count += _count_node(node.variable)
    if hasattr(node, "value"):
        count += _count_node(node.value)
    if hasattr(node, "variables") and isinstance(node.variables, list):
        for var in node.variables:
            count += _count_node(var)
    if hasattr(node, "parameters") and isinstance(node.parameters, list):
        for param in node.parameters:
            count += 1
    if hasattr(node, "array"):
        count += _count_node(node.array)
    if hasattr(node, "index"):
        count += _count_node(node.index)
    if hasattr(node, "expression"):
        count += _count_node(node.expression)
    return count
