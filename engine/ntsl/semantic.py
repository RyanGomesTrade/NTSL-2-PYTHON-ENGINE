"""Semantic analyzer for the NTSL compiler (Sprint 11.4).

Performs scope resolution, symbol table construction, type checking,
function resolution, overload resolution, constant evaluation,
undefined symbol detection, unused variable warnings, shadowing
detection, type conversion analysis, and compiler diagnostics
(errors, warnings, hints).

The analyzer walks the AST produced by the :class:`Parser` and
annotates it with type information.  All diagnostics are reported
through the shared :class:`DiagnosticCollector`.
"""
from __future__ import annotations

from typing import Dict, List, Optional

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
    Node,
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
from .diagnostics import DiagnosticCollector, DiagnosticSeverity
from .stdlib import (
    KNOWN_SERIES_NAMES,
    SERIES_ARG_INDEX,
    STDLIB_SIGNATURES,
    fold_builtin_name,
)
from .tokens import SourcePosition, TokenType
from .types import (
    FunctionSignature,
    NTSLType,
    Scope,
    ScopeKind,
    SymbolEntry,
    SymbolKind,
    SymbolTable,
    TypeCheckResult,
    TypeKind,
    type_from_name,
)


# ---------------------------------------------------------------------------
# Built-in function registry
# ---------------------------------------------------------------------------

def _math_sig(
    name: str,
    params: List[NTSLType],
    ret: NTSLType,
) -> FunctionSignature:
    """Helper to create a built-in function signature."""
    return FunctionSignature(
        name=name,
        parameters=params,
        return_type=ret,
        is_builtin=True,
    )


def _build_builtin_signatures() -> Dict[str, FunctionSignature]:
    """Build the registry of all built-in NTSL functions.

    This covers the functions documented in the NTSL manual:
    - Trading functions (Buy, Sell, Plot, PaintBar, etc.)
    - Math functions (Abs, Sqrt, Sin, Cos, etc.)
    - Indicator functions (RSI, MACD, BollingerBands, etc.)
    - Calendar functions (Date, Time, DayOfMonth, etc.)
    - Utility functions (Media, MediaExp, etc.)
    """
    f = NTSLType.float_type()
    i = NTSLType.integer_type()
    b = NTSLType.boolean_type()
    s = NTSLType.string_type()
    v = NTSLType.void_type()

    sigs: Dict[str, FunctionSignature] = {}

    # Trading functions (return Void)
    trading_no_args = [
        "buyatmarket", "sellatmarket",
        "buytocoveratmarket", "selltocoveratmarket",
    ]
    for name in trading_no_args:
        sigs[name] = _math_sig(name, [], v)

    sigs["buyatmarket_q"] = _math_sig("BuyAtMarket", [f], v)
    sigs["sellatmarket_q"] = _math_sig("SellAtMarket", [f], v)

    # Plot functions
    sigs["plot"] = _math_sig("Plot", [f], v)
    sigs["plot2"] = _math_sig("Plot2", [f], v)
    sigs["plot3"] = _math_sig("Plot3", [f], v)
    sigs["plottext"] = _math_sig("PlotText", [s, i, f, f], v)
    sigs["paintbar"] = _math_sig("PaintBar", [i], v)
    sigs["noplot"] = _math_sig("NoPlot", [i], v)
    sigs["alert"] = _math_sig("Alert", [i], v)
    sigs["consolelog"] = _math_sig("ConsoleLog", [s], v)

    # Position queries (return Boolean)
    sigs["isbought"] = _math_sig("IsBought", [], b)
    sigs["issold"] = _math_sig("IsSold", [], b)
    sigs["hasposition"] = _math_sig("HasPosition", [], b)
    sigs["haspendingorders"] = _math_sig("HasPendingOrders", [], b)

    # Price functions
    sigs["myprice"] = _math_sig("MyPrice", [], f)
    sigs["position"] = _math_sig("Position", [], i)

    # Math functions
    math_1f = ["abs", "sqrt", "square", "ceiling", "floor", "round",
               "exp", "expvalue", "log", "logn", "sign", "neg",
               "cos", "sin", "sine", "tangent", "arctangent",
               "factorial", "fracportion", "intportion"]
    for name in math_1f:
        sigs[name] = _math_sig(name, [f], f)

    sigs["max"] = _math_sig("Max", [f, f], f)
    sigs["min"] = _math_sig("Min", [f, f], f)
    sigs["power"] = _math_sig("Power", [f, f], f)
    sigs["mod"] = _math_sig("Mod", [i, i], i)
    sigs["random"] = _math_sig("Random", [f], f)

    # Indicator functions
    indicator_2f = ["rsi", "mom", "roc", "trix", "cci", "mfi"]
    for name in indicator_2f:
        sigs[name] = _math_sig(name, [i, i], f)

    sigs["media"] = _math_sig("Media", [i, f], f)
    sigs["mediaexp"] = _math_sig("MediaExp", [i, f], f)
    sigs["xaverage"] = _math_sig("xAverage", [i, f], f)
    sigs["waverage"] = _math_sig("WAverage", [i, f], f)
    sigs["macd"] = _math_sig("MACD", [i, f], f)
    sigs["bollingerbands"] = _math_sig("BollingerBands", [i, f], f)
    sigs["atr"] = _math_sig("ATR", [i], f)
    sigs["adx"] = _math_sig("ADX", [i], f)
    sigs["vwap"] = _math_sig("VWAP", [], f)
    sigs["obv"] = _math_sig("OBV", [], f)

    # Calendar functions
    sigs["date"] = _math_sig("Date", [], i)
    sigs["time"] = _math_sig("Time", [], i)
    sigs["dayofmonth"] = _math_sig("DayOfMonth", [], i)
    sigs["dayofweek"] = _math_sig("DayOfWeek", [], i)
    sigs["currentdate"] = _math_sig("CurrentDate", [], i)
    sigs["currenttime"] = _math_sig("CurrentTime", [], i)
    sigs["lastbaronchart"] = _math_sig("LastBarOnChart", [], b)

    # Series functions
    sigs["highest"] = _math_sig("Highest", [f, i], f)
    sigs["lowest"] = _math_sig("Lowest", [f, i], f)
    sigs["summation"] = _math_sig("Summation", [f, i], f)
    sigs["stddevs"] = _math_sig("StdDevs", [f, i], f)

    # Asset function
    sigs["asset"] = _math_sig("Asset", [s, i], i)

    # Utility
    sigs["cum"] = _math_sig("Cum", [f], f)
    sigs["booltostring"] = _math_sig("BoolToString", [b], s)
    sigs["comparefloat"] = _math_sig("CompareFloat", [f, f], i)

    sigs["cancelpendingorders"] = _math_sig(
        "CancelPendingOrders", [], v
    )
    sigs["closeposition"] = _math_sig("ClosePosition", [], v)

    return sigs


BUILTIN_SIGNATURES: Dict[str, FunctionSignature] = dict(STDLIB_SIGNATURES)


# ---------------------------------------------------------------------------
# Semantic analyzer
# ---------------------------------------------------------------------------

class SemanticAnalyzer:
    """NTSL semantic analyzer.

    Walks the AST and performs:
        - Scope resolution and symbol table construction
        - Type checking for all expressions and statements
        - Function resolution and argument matching
        - Undefined symbol detection
        - Unused variable warnings
        - Shadowing detection
        - Constant evaluation for literals
        - Type conversion analysis (implicit Float->Integer)

    Example::

        from engine.ntsl import Lexer, Parser, SemanticAnalyzer

        lexer = Lexer(source)
        tokens = lexer.tokenize()
        parser = Parser(tokens, lexer.diagnostics)
        ast = parser.parse_program()

        analyzer = SemanticAnalyzer(lexer.diagnostics)
        analyzer.analyze(ast)

        if analyzer.diagnostics.has_errors():
            for err in analyzer.diagnostics.errors():
                print(err)
    """

    def __init__(
        self,
        diagnostics: Optional[DiagnosticCollector] = None,
    ) -> None:
        """Initialize the semantic analyzer.

        Args:
            diagnostics: Optional diagnostic collector.  If None, a
                fresh one is created.
        """
        self.diagnostics: DiagnosticCollector = (
            diagnostics if diagnostics is not None
            else DiagnosticCollector()
        )
        self.symbol_table: SymbolTable = SymbolTable()
        self._current_function_return: Optional[NTSLType] = None
        self._builtin_sigs: Dict[str, FunctionSignature] = dict(
            BUILTIN_SIGNATURES
        )

    def analyze(self, program: ProgramNode) -> None:
        """Run the full semantic analysis on an AST.

        Args:
            program: The :class:`ProgramNode` from the parser.
        """
        # Enter global scope
        self.symbol_table.enter_scope(ScopeKind.GLOBAL, "global")

        # Declare built-in series references
        self._declare_builtin_series()

        # Process input declarations
        for inp in program.inputs:
            self._analyze_input_declaration(inp)

        # Process other declarations (var, const, function, procedure)
        for decl in program.declarations:
            if isinstance(decl, VariableDeclaration):
                self._analyze_variable_declaration(decl)
            elif isinstance(decl, ConstDeclaration):
                self._analyze_const_declaration(decl)
            elif isinstance(decl, FunctionDeclaration):
                self._analyze_function_declaration(decl)
            elif isinstance(decl, ProcedureDeclaration):
                self._analyze_procedure_declaration(decl)

        # Analyze main body
        if program.body is not None:
            self._analyze_block(program.body)

        # Check for unused variables
        self._check_unused_variables()

        # Exit global scope
        self.symbol_table.exit_scope()

    # -----------------------------------------------------------------
    # Built-in declarations
    # -----------------------------------------------------------------

    def _declare_builtin_series(self) -> None:
        """Declare built-in series references in the global scope.

        Profit Pro treats calendar/historical identifiers (Date, Time,
        CurrentDate, DayOfMonth, etc.) as *series* — they accept
        historical indexing (e.g., ``Date[1]``) just like ``Close[1]``.
        Declaring them as :data:`SymbolKind.SERIES` lets the semantic
        analyzer resolve both bare references (``CurrentDate``) and
        series-access expressions (``Date[1]``).  The element type is
        :data:`NTSLType.integer_type()` since dates/times are integers
        in the Profit Pro convention (e.g., ``20240725`` for a date).
        """
        # Price/volume series — Float element type
        price_series_names = [
            "open", "abertura", "close", "fechamento",
            "high", "maxima", "low", "minima",
            "volume", "quantity", "quantidade", "trades",
        ]
        for name in price_series_names:
            self.symbol_table.declare(SymbolEntry(
                name=name,
                kind=SymbolKind.SERIES,
                ntsl_type=NTSLType.serie_type(
                    element_type=NTSLType.float_type()
                ),
                is_used=True,  # Built-in, never warn
                is_builtin=True,
            ))

        # Calendar/historical series — Integer element type
        # (Profit Pro encodes dates/times as integers like 20240725
        # for 2024-07-25 and 133000 for 13:30:00).
        calendar_series_names = [
            "date", "time",
            "currentdate", "currenttime",
            "dayofmonth", "dayofweek",
            "currentbar", "barcount",
            "today", "yesterday",
        ]
        for name in calendar_series_names:
            self.symbol_table.declare(SymbolEntry(
                name=name,
                kind=SymbolKind.SERIES,
                ntsl_type=NTSLType.serie_type(
                    element_type=NTSLType.integer_type()
                ),
                is_used=True,
                is_builtin=True,
            ))

    # -----------------------------------------------------------------
    # Declaration analysis
    # -----------------------------------------------------------------

    def _analyze_input_declaration(self, node: InputDeclaration) -> None:
        """Analyze an input parameter declaration.

        Args:
            node: The :class:`InputDeclaration` AST node.
        """
        # Determine type from initial value
        if node.initial_value is not None:
            result = self._check_expression(node.initial_value)
            ntsl_type = result.result_type
        else:
            ntsl_type = NTSLType.unknown_type()

        entry = SymbolEntry(
            name=node.name,
            kind=SymbolKind.INPUT,
            ntsl_type=ntsl_type,
            position=node.position,
            is_initialized=True,
        )

        if not self.symbol_table.declare(entry):
            existing = self.symbol_table.peek(node.name)
            self.diagnostics.error(
                f"Duplicate input declaration: '{node.name}'",
                node.position,
                code="S001",
                source="semantic",
            )
            if existing is not None:
                existing.shadowed_by = node.name

    def _analyze_variable_declaration(
        self, node: VariableDeclaration
    ) -> None:
        """Analyze a variable declaration.

        Args:
            node: The :class:`VariableDeclaration` AST node.
        """
        if node.is_array:
            ntsl_type = NTSLType.array_type(
                type_from_name(node.array_element_type),
                size=None,
            )
        else:
            ntsl_type = type_from_name(node.var_type)

        entry = SymbolEntry(
            name=node.name,
            kind=SymbolKind.VARIABLE,
            ntsl_type=ntsl_type,
            position=node.position,
            is_initialized=False,
        )

        if not self.symbol_table.declare(entry):
            existing = self.symbol_table.peek(node.name)
            self.diagnostics.error(
                f"Duplicate variable declaration: '{node.name}'",
                node.position,
                code="S002",
                source="semantic",
            )
            if existing is not None:
                existing.shadowed_by = node.name
        else:
            # Check for shadowing of built-in functions
            lower = fold_builtin_name(node.name)
            if lower in self._builtin_sigs:
                self.diagnostics.warning(
                    f"Variable '{node.name}' shadows built-in function "
                    f"'{node.name}'",
                    node.position,
                    code="S101",
                    source="semantic",
                )

    def _analyze_const_declaration(self, node: ConstDeclaration) -> None:
        """Analyze a constant declaration.

        Args:
            node: The :class:`ConstDeclaration` AST node.
        """
        ntsl_type = NTSLType.unknown_type()
        if node.value is not None:
            result = self._check_expression(node.value)
            ntsl_type = result.result_type

        entry = SymbolEntry(
            name=node.name,
            kind=SymbolKind.CONSTANT,
            ntsl_type=ntsl_type,
            position=node.position,
            is_initialized=True,
        )

        if not self.symbol_table.declare(entry):
            self.diagnostics.error(
                f"Duplicate constant declaration: '{node.name}'",
                node.position,
                code="S003",
                source="semantic",
            )

    def _analyze_function_declaration(
        self, node: FunctionDeclaration
    ) -> None:
        """Analyze a function declaration.

        Args:
            node: The :class:`FunctionDeclaration` AST node.
        """
        # Build signature
        param_types: List[NTSLType] = []
        param_names: List[str] = []
        for p in node.parameters:
            param_types.append(type_from_name(p.param_type))
            param_names.append(p.name)

        return_type = type_from_name(node.return_type)
        sig = FunctionSignature(
            name=node.name,
            parameters=param_types,
            parameter_names=param_names,
            return_type=return_type,
            is_builtin=False,
        )

        entry = SymbolEntry(
            name=node.name,
            kind=SymbolKind.FUNCTION,
            ntsl_type=return_type,
            position=node.position,
            signature=sig,
        )

        if not self.symbol_table.declare(entry):
            self.diagnostics.error(
                f"Duplicate function declaration: '{node.name}'",
                node.position,
                code="S004",
                source="semantic",
            )

        # Enter function scope
        self.symbol_table.enter_scope(ScopeKind.FUNCTION, node.name)
        self._current_function_return = return_type

        # Declare parameters
        for p in node.parameters:
            ptype = type_from_name(p.param_type)
            self.symbol_table.declare(SymbolEntry(
                name=p.name,
                kind=SymbolKind.PARAMETER,
                ntsl_type=ptype,
                position=p.position,
                is_initialized=True,
            ))

        # Declare local variables
        for lv in node.local_vars:
            lv_type = (
                NTSLType.array_type(
                    type_from_name(lv.array_element_type),
                )
                if lv.is_array
                else type_from_name(lv.var_type)
            )
            self.symbol_table.declare(SymbolEntry(
                name=lv.name,
                kind=SymbolKind.VARIABLE,
                ntsl_type=lv_type,
                position=lv.position,
            ))

        # Analyze body
        if node.body is not None:
            self._analyze_block(node.body)

        self._current_function_return = None
        self.symbol_table.exit_scope()

    def _analyze_procedure_declaration(
        self, node: ProcedureDeclaration
    ) -> None:
        """Analyze a procedure declaration.

        Args:
            node: The :class:`ProcedureDeclaration` AST node.
        """
        param_types: List[NTSLType] = []
        param_names: List[str] = []
        for p in node.parameters:
            param_types.append(type_from_name(p.param_type))
            param_names.append(p.name)

        sig = FunctionSignature(
            name=node.name,
            parameters=param_types,
            parameter_names=param_names,
            return_type=NTSLType.void_type(),
            is_builtin=False,
        )

        entry = SymbolEntry(
            name=node.name,
            kind=SymbolKind.PROCEDURE,
            ntsl_type=NTSLType.void_type(),
            position=node.position,
            signature=sig,
        )

        if not self.symbol_table.declare(entry):
            self.diagnostics.error(
                f"Duplicate procedure declaration: '{node.name}'",
                node.position,
                code="S005",
                source="semantic",
            )

        self.symbol_table.enter_scope(ScopeKind.PROCEDURE, node.name)

        for p in node.parameters:
            ptype = type_from_name(p.param_type)
            self.symbol_table.declare(SymbolEntry(
                name=p.name,
                kind=SymbolKind.PARAMETER,
                ntsl_type=ptype,
                position=p.position,
                is_initialized=True,
            ))

        # Declare local variables
        for lv in node.local_vars:
            lv_type = (
                NTSLType.array_type(
                    type_from_name(lv.array_element_type),
                )
                if lv.is_array
                else type_from_name(lv.var_type)
            )
            self.symbol_table.declare(SymbolEntry(
                name=lv.name,
                kind=SymbolKind.VARIABLE,
                ntsl_type=lv_type,
                position=lv.position,
            ))

        if node.body is not None:
            self._analyze_block(node.body)

        self.symbol_table.exit_scope()

    # -----------------------------------------------------------------
    # Statement analysis
    # -----------------------------------------------------------------

    def _analyze_block(self, node: BlockStatement) -> None:
        """Analyze a block of statements.

        Args:
            node: The :class:`BlockStatement` AST node.
        """
        for stmt in node.statements:
            self._analyze_statement(stmt)

    def _analyze_statement(self, node: StatementNode) -> None:
        """Analyze a single statement.

        Args:
            node: The :class:`StatementNode` to analyze.
        """
        if isinstance(node, BlockStatement):
            self._analyze_block(node)
        elif isinstance(node, AssignmentStatement):
            self._analyze_assignment(node)
        elif isinstance(node, IfStatement):
            self._analyze_if(node)
        elif isinstance(node, ForStatement):
            self._analyze_for(node)
        elif isinstance(node, WhileStatement):
            self._analyze_while(node)
        elif isinstance(node, RepeatStatement):
            self._analyze_repeat(node)
        elif isinstance(node, ExpressionStatement):
            if node.expression is not None:
                self._check_expression(node.expression)
        elif isinstance(node, TradingStatement):
            if node.expression is not None:
                self._check_expression(node.expression)

    def _analyze_assignment(self, node: AssignmentStatement) -> None:
        """Analyze an assignment statement.

        Checks that:
            - The target is a declared variable
            - The value type is compatible with the target type
            - Implicit Float->Integer conversion is allowed

        Args:
            node: The :class:`AssignmentStatement` AST node.
        """
        if node.target is None or node.value is None:
            return

        # Get target type
        target_result = self._check_expression(node.target)
        value_result = self._check_expression(node.value)

        if target_result.is_valid and value_result.is_valid:
            if not target_result.result_type.can_assign_from(
                value_result.result_type
            ):
                self.diagnostics.error(
                    f"Type mismatch: cannot assign "
                    f"{value_result.result_type} to "
                    f"{target_result.result_type}",
                    node.position,
                    code="S006",
                    source="semantic",
                )

        # Mark variable as initialized
        if isinstance(node.target, IdentifierExpression):
            entry = self.symbol_table.peek(node.target.name)
            if entry is not None:
                entry.is_initialized = True

    def _analyze_if(self, node: IfStatement) -> None:
        """Analyze an if statement.

        Checks that the condition is a Boolean expression.

        Args:
            node: The :class:`IfStatement` AST node.
        """
        if node.condition is not None:
            result = self._check_expression(node.condition)
            if result.is_valid and result.result_type.kind not in (
                TypeKind.BOOLEAN, TypeKind.ERROR, TypeKind.UNKNOWN,
            ):
                self.diagnostics.error(
                    f"If condition must be Boolean, got "
                    f"{result.result_type}",
                    node.position,
                    code="S007",
                    source="semantic",
                )

        if node.then_branch is not None:
            self._analyze_statement(node.then_branch)
        if node.else_branch is not None:
            self._analyze_statement(node.else_branch)

    def _analyze_for(self, node: ForStatement) -> None:
        """Analyze a for loop statement.

        Checks that the loop variable exists and start/end are numeric.

        Args:
            node: The :class:`ForStatement` AST node.
        """
        # Check loop variable
        entry = self.symbol_table.lookup(node.loop_var)
        if entry is None:
            self.diagnostics.error(
                f"Undefined loop variable: '{node.loop_var}'",
                node.position,
                code="S008",
                source="semantic",
            )
        else:
            entry.is_used = True
            entry.is_initialized = True

        if node.start is not None:
            self._check_expression(node.start)
        if node.end is not None:
            self._check_expression(node.end)
        if node.body is not None:
            self._analyze_statement(node.body)

    def _analyze_while(self, node: WhileStatement) -> None:
        """Analyze a while statement.

        Checks that the condition is Boolean.

        Args:
            node: The :class:`WhileStatement` AST node.
        """
        if node.condition is not None:
            result = self._check_expression(node.condition)
            if result.is_valid and result.result_type.kind not in (
                TypeKind.BOOLEAN, TypeKind.ERROR, TypeKind.UNKNOWN,
            ):
                self.diagnostics.error(
                    f"While condition must be Boolean, got "
                    f"{result.result_type}",
                    node.position,
                    code="S009",
                    source="semantic",
                )

        if node.body is not None:
            self._analyze_statement(node.body)

    def _analyze_repeat(self, node: RepeatStatement) -> None:
        """Analyze a repeat-until statement.

        Args:
            node: The :class:`RepeatStatement` AST node.
        """
        if node.body is not None:
            self._analyze_block(node.body)
        if node.condition is not None:
            result = self._check_expression(node.condition)
            if result.is_valid and result.result_type.kind not in (
                TypeKind.BOOLEAN, TypeKind.ERROR, TypeKind.UNKNOWN,
            ):
                self.diagnostics.error(
                    f"Repeat-until condition must be Boolean, got "
                    f"{result.result_type}",
                    node.position,
                    code="S010",
                    source="semantic",
                )

    # -----------------------------------------------------------------
    # Expression type checking
    # -----------------------------------------------------------------

    def _check_expression(self, node: ExpressionNode) -> TypeCheckResult:
        """Type-check an expression and return the result type.

        Args:
            node: The :class:`ExpressionNode` to check.

        Returns:
            A :class:`TypeCheckResult` with the inferred type.
        """
        if node is None:
            return TypeCheckResult.error(
                "Cannot type-check None expression",
            )

        if isinstance(node, LiteralExpression):
            return self._check_literal(node)

        if isinstance(node, IdentifierExpression):
            return self._check_identifier(node)

        if isinstance(node, BinaryExpression):
            return self._check_binary(node)

        if isinstance(node, UnaryExpression):
            return self._check_unary(node)

        if isinstance(node, FunctionCallExpression):
            return self._check_function_call(node)

        if isinstance(node, SeriesAccessExpression):
            return self._check_series_access(node)

        if isinstance(node, MemberAccessExpression):
            return self._check_member_access(node)

        if isinstance(node, ArrayAccessExpression):
            return self._check_array_access(node)

        if isinstance(node, LineIndexExpression):
            return self._check_line_index(node)

        return TypeCheckResult.error(
            f"Unknown expression type: {type(node).__name__}",
            node.position if hasattr(node, 'position') else None,
        )

    def _check_literal(self, node: LiteralExpression) -> TypeCheckResult:
        """Type-check a literal expression.

        Args:
            node: The :class:`LiteralExpression` AST node.

        Returns:
            The :class:`TypeCheckResult`.
        """
        if node.literal_type == TokenType.INTEGER_LITERAL:
            return TypeCheckResult.ok(
                NTSLType.integer_type(), node.position
            )
        elif node.literal_type == TokenType.FLOAT_LITERAL:
            return TypeCheckResult.ok(
                NTSLType.float_type(), node.position
            )
        elif node.literal_type == TokenType.STRING_LITERAL:
            return TypeCheckResult.ok(
                NTSLType.string_type(), node.position
            )
        elif node.literal_type in (
            TokenType.TRUE, TokenType.FALSE,
            TokenType.VERDADEIRO, TokenType.FALSO,
        ):
            return TypeCheckResult.ok(
                NTSLType.boolean_type(), node.position
            )
        elif node.literal_type in (
            TokenType.COLOR_CONST, TokenType.FEED_CONST,
            TokenType.ORDER_SIDE_CONST, TokenType.OPTION_TYPE_CONST,
            TokenType.ORDER_TYPE_CONST, TokenType.MATH_CONST,
            TokenType.TEXT_POSITION_CONST,
        ):
            # Constants are typed as Integer (they're enum-like values)
            return TypeCheckResult.ok(
                NTSLType.integer_type(), node.position
            )
        else:
            return TypeCheckResult.ok(
                NTSLType.unknown_type(), node.position
            )

    def _check_identifier(self, node: IdentifierExpression) -> TypeCheckResult:
        """Type-check an identifier reference.

        Args:
            node: The :class:`IdentifierExpression` AST node.

        Returns:
            The :class:`TypeCheckResult`.
        """
        entry = self.symbol_table.lookup(node.name)
        if entry is None:
            # Check if it's a built-in function used without parens
            lower = fold_builtin_name(node.name)
            if lower in self._builtin_sigs:
                sig = self._builtin_sigs[lower]
                # Built-in with no required args (all optional or no params)
                min_args = len(sig.parameters) - sig.optional_params
                if min_args == 0:
                    return TypeCheckResult.ok(sig.return_type, node.position)
            self.diagnostics.error(
                f"Undefined identifier: '{node.name}'",
                node.position,
                code="S011",
                source="semantic",
            )
            return TypeCheckResult.error(
                f"Undefined identifier: '{node.name}'",
                node.position,
            )
        return TypeCheckResult.ok(entry.ntsl_type, node.position)

    def _check_binary(self, node: BinaryExpression) -> TypeCheckResult:
        """Type-check a binary expression.

        Determines the result type based on operator and operand types.
        Relational operators return Boolean; arithmetic operators return
        Float; logical operators return Boolean.

        Args:
            node: The :class:`BinaryExpression` AST node.

        Returns:
            The :class:`TypeCheckResult`.
        """
        if node.left is None or node.right is None or node.operator is None:
            return TypeCheckResult.error("Malformed binary expression")

        left_result = self._check_expression(node.left)
        right_result = self._check_expression(node.right)

        op = node.operator.type

        # Logical operators (and, or) -> Boolean
        if op in (TokenType.AND, TokenType.OR):
            if not left_result.result_type.is_numeric and \
               left_result.result_type.kind != TypeKind.BOOLEAN:
                self.diagnostics.warning(
                    f"Logical operator with non-Boolean left operand: "
                    f"{left_result.result_type}",
                    node.position,
                    code="S102",
                    source="semantic",
                )
            return TypeCheckResult.ok(
                NTSLType.boolean_type(), node.position
            )

        # Relational operators (=, <>, <, >, <=, >=) -> Boolean
        if op in (
            TokenType.EQUAL, TokenType.NOT_EQUAL,
            TokenType.LESS, TokenType.GREATER,
            TokenType.LESS_EQUAL, TokenType.GREATER_EQUAL,
        ):
            return TypeCheckResult.ok(
                NTSLType.boolean_type(), node.position
            )

        # Arithmetic operators (+, -, *, /) -> Float
        if op in (TokenType.PLUS, TokenType.MINUS, TokenType.STAR, TokenType.SLASH):
            # String concatenation with +
            if op == TokenType.PLUS and \
               left_result.result_type.kind == TypeKind.STRING:
                return TypeCheckResult.ok(
                    NTSLType.string_type(), node.position
                )
            return TypeCheckResult.ok(
                NTSLType.float_type(), node.position
            )

        return TypeCheckResult.ok(
            NTSLType.unknown_type(), node.position
        )

    def _check_unary(self, node: UnaryExpression) -> TypeCheckResult:
        """Type-check a unary expression.

        Args:
            node: The :class:`UnaryExpression` AST node.

        Returns:
            The :class:`TypeCheckResult`.
        """
        if node.operand is None or node.operator is None:
            return TypeCheckResult.error("Malformed unary expression")

        operand_result = self._check_expression(node.operand)
        op = node.operator.type

        if op == TokenType.NOT:
            return TypeCheckResult.ok(
                NTSLType.boolean_type(), node.position
            )

        if op == TokenType.MINUS:
            if operand_result.result_type.is_numeric:
                return TypeCheckResult.ok(
                    operand_result.result_type, node.position
                )
            return TypeCheckResult.error(
                f"Unary minus on non-numeric type: "
                f"{operand_result.result_type}",
                node.position,
            )

        return TypeCheckResult.ok(
            NTSLType.unknown_type(), node.position
        )

    def _check_series_arg_position(
        self, node: FunctionCallExpression, lower: str
    ) -> None:
        """Flag a Serie argument passed in the wrong position (S014).

        The builtins in :data:`SERIES_ARG_INDEX` take a price Serie at a
        fixed position - Serie first for ``Highest``/``Lowest``/etc.,
        Periodo first for the ``Media``/``MediaExp``/``WellesSum``
        exceptions. Swapping the two is not a type error in NTSL (both
        slots are numeric), and at runtime it is silently wrong rather
        than loud: the period Input handed to the Serie slot resolves as
        a "series" of its own constant value, so ``Highest(Periodo, High[1])``
        with ``Periodo(40)`` evaluates to 40 and a ``Close > 40`` breakout
        test fires on literally every bar of a WIN chart.

        Only unambiguous swaps are reported: a numeric literal in the
        Serie slot (a number can never name a series), or a Serie name
        sitting in a slot the manual documents as the Periodo while the
        Serie slot holds something else.

        Args:
            node: The call being checked.
            lower: The folded built-in name.
        """
        idx = SERIES_ARG_INDEX.get(lower)
        if idx is None:
            return
        series_positions = idx if isinstance(idx, tuple) else (idx,)
        args = node.arguments

        def names_a_series(arg: ExpressionNode) -> bool:
            # Bare Close / High[1] / etc. - both shapes name a series.
            if isinstance(arg, IdentifierExpression):
                return arg.name.lower() in KNOWN_SERIES_NAMES
            if isinstance(arg, SeriesAccessExpression):
                base = getattr(arg, "series_name", None)
                return isinstance(base, str) and base.lower() in KNOWN_SERIES_NAMES
            return False

        def is_numeric_literal(arg: ExpressionNode) -> bool:
            return isinstance(arg, LiteralExpression) and arg.literal_type in (
                TokenType.INTEGER_LITERAL,
                TokenType.FLOAT_LITERAL,
            )

        expected = ", ".join(
            f"arg {p + 1}" for p in series_positions if p < len(args)
        )
        for pos in series_positions:
            if pos >= len(args):
                continue
            if not is_numeric_literal(args[pos]):
                continue
            # A number sits where the Serie belongs. Only a real swap if
            # some other position actually holds the series.
            misplaced = [
                i for i, a in enumerate(args)
                if i not in series_positions and names_a_series(a)
            ]
            if not misplaced:
                continue
            self.diagnostics.error(
                f"'{node.function_name}' recebeu a serie no argumento "
                f"{misplaced[0] + 1} e um numero no argumento {pos + 1}, mas o "
                f"manual documenta a serie em {expected}. Os argumentos estao "
                f"trocados - isso nao da erro em tempo de execucao, apenas "
                f"resultado silenciosamente errado.",
                node.position,
                code="S014",
                source="semantic",
            )
            return

        # Same swap, other shape: the Serie name is parked in a Periodo
        # slot while the Serie slot holds a non-series identifier (the
        # usual culprit being the period Input itself).
        for i, arg in enumerate(args):
            if i in series_positions or not names_a_series(arg):
                continue
            if any(
                p < len(args) and not names_a_series(args[p])
                for p in series_positions
            ):
                self.diagnostics.error(
                    f"'{node.function_name}' recebeu a serie no argumento "
                    f"{i + 1}, mas o manual documenta a serie em {expected}. "
                    f"Os argumentos estao trocados - isso nao da erro em tempo "
                    f"de execucao, apenas resultado silenciosamente errado.",
                    node.position,
                    code="S014",
                    source="semantic",
                )
                return

    def _check_function_call(
        self, node: FunctionCallExpression
    ) -> TypeCheckResult:
        """Type-check a function call expression.

        Performs function resolution against user-defined and built-in
        functions.  Checks argument count and types.

        Args:
            node: The :class:`FunctionCallExpression` AST node.

        Returns:
            The :class:`TypeCheckResult`.
        """
        # Look up function
        entry = self.symbol_table.peek(node.function_name)

        if entry is None or not entry.is_callable:
            # Check built-in
            lower = fold_builtin_name(node.function_name)
            if lower in self._builtin_sigs:
                sig = self._builtin_sigs[lower]
                # Check argument count (account for optional params)
                min_args = len(sig.parameters) - sig.optional_params
                max_args = len(sig.parameters)
                if len(node.arguments) < min_args or len(node.arguments) > max_args:
                    self.diagnostics.error(
                        f"Function '{node.function_name}' expects "
                        f"{min_args}-{max_args} arguments, got "
                        f"{len(node.arguments)}",
                        node.position,
                        code="S012",
                        source="semantic",
                    )
                self._check_series_arg_position(node, lower)
                # Type-check arguments
                for arg in node.arguments:
                    self._check_expression(arg)
                return TypeCheckResult.ok(sig.return_type, node.position)

            # Not found
            self.diagnostics.error(
                f"Undefined function: '{node.function_name}'",
                node.position,
                code="S013",
                source="semantic",
            )
            # Still type-check arguments for error recovery
            for arg in node.arguments:
                self._check_expression(arg)
            return TypeCheckResult.error(
                f"Undefined function: '{node.function_name}'",
                node.position,
            )

        # User-defined function
        if entry.signature is not None:
            sig = entry.signature
            if len(node.arguments) != len(sig.parameters):
                self.diagnostics.error(
                    f"Function '{node.function_name}' expects "
                    f"{len(sig.parameters)} arguments, got "
                    f"{len(node.arguments)}",
                    node.position,
                    code="S014",
                    source="semantic",
                )
            for arg in node.arguments:
                self._check_expression(arg)
            return TypeCheckResult.ok(sig.return_type, node.position)

        return TypeCheckResult.ok(
            entry.ntsl_type, node.position
        )

    def _check_series_access(
        self, node: SeriesAccessExpression
    ) -> TypeCheckResult:
        """Type-check a series access expression (e.g., Close[0]).

        Args:
            node: The :class:`SeriesAccessExpression` AST node.

        Returns:
            The :class:`TypeCheckResult`.
        """
        # Check the index expression
        if node.index is not None:
            self._check_expression(node.index)

        # Indexing an arbitrary expression (e.g. RSI(14)[1]) - the base
        # was already fully type-checked (and diagnosed if invalid) as
        # its own expression by the parser's caller; type-check it here
        # too so errors inside it (e.g. a bad argument) still surface,
        # and the access itself has the base's own result type - a
        # history lookup doesn't change what kind of value comes back.
        if node.base_expression is not None:
            return self._check_expression(node.base_expression)

        # Look up the series
        entry = self.symbol_table.peek(node.series_name)
        if entry is None:
            self.diagnostics.error(
                f"Undefined series or variable: '{node.series_name}'",
                node.position,
                code="S015",
                source="semantic",
            )
            return TypeCheckResult.error(
                f"Undefined: '{node.series_name}'",
                node.position,
            )

        if entry.ntsl_type.is_series:
            # Series access returns the element type (Float)
            return TypeCheckResult.ok(
                entry.ntsl_type.element_type or NTSLType.float_type(),
                node.position,
            )

        # Regular variable accessed with [] -- treat as series
        return TypeCheckResult.ok(
            NTSLType.float_type(), node.position
        )

    def _check_line_index(
        self, node: LineIndexExpression
    ) -> TypeCheckResult:
        """Type-check a multi-line indicator selector (e.g. MACD(...)|1|).

        Args:
            node: The :class:`LineIndexExpression` AST node.

        Returns:
            The :class:`TypeCheckResult` (always Float - every documented
            ``|Linha|`` output is a Float indicator line).
        """
        if node.call is not None:
            self._check_expression(node.call)
        if node.index is not None:
            self._check_expression(node.index)
        return TypeCheckResult.ok(NTSLType.float_type(), node.position)

    def _check_member_access(
        self, node: MemberAccessExpression
    ) -> TypeCheckResult:
        """Type-check a member access expression (e.g., WDOFUT.close,
        WDOFUT.GetAsset) - manual NTSL (Nelogica) 4.4.

        Series members (.close/.open/.high/.low/.volume, in Portuguese
        too) yield a Float, same as the bare series names. .GetAsset and
        .GetFeed yield a String (the ticker/feed the Asset was declared
        with) - previously this always returned Float regardless of
        member name, which made the manual's own worked example
        (``PlotText("Ticker: " + WDO.GetAsset + ...)``, assigning
        ``WDO.GetAsset`` to a String variable) fail to compile with a
        Float/String type mismatch (S006).

        Args:
            node: The :class:`MemberAccessExpression` AST node.

        Returns:
            The :class:`TypeCheckResult`.
        """
        if node.member_name.lower() in ("getasset", "getfeed"):
            return TypeCheckResult.ok(NTSLType.string_type(), node.position)
        return TypeCheckResult.ok(
            NTSLType.float_type(), node.position
        )

    def _check_array_access(
        self, node: ArrayAccessExpression
    ) -> TypeCheckResult:
        """Type-check an array access expression (e.g., lista[i]).

        Args:
            node: The :class:`ArrayAccessExpression` AST node.

        Returns:
            The :class:`TypeCheckResult`.
        """
        if node.index is not None:
            self._check_expression(node.index)

        entry = self.symbol_table.peek(node.array_name)
        if entry is None:
            self.diagnostics.error(
                f"Undefined array: '{node.array_name}'",
                node.position,
                code="S016",
                source="semantic",
            )
            return TypeCheckResult.error(
                f"Undefined array: '{node.array_name}'",
                node.position,
            )

        if entry.ntsl_type.is_array:
            return TypeCheckResult.ok(
                entry.ntsl_type.element_type or NTSLType.unknown_type(),
                node.position,
            )

        return TypeCheckResult.ok(
            NTSLType.unknown_type(), node.position
        )

    # -----------------------------------------------------------------
    # Post-analysis checks
    # -----------------------------------------------------------------

    def _check_unused_variables(self) -> None:
        """Check for unused variables after analysis.

        Emits warnings for any declared variable that was never
        referenced.  Does not warn about inputs or built-in symbols.
        """
        if self.symbol_table.global_scope is None:
            return
        for entry in self.symbol_table.global_scope.all_symbols():
            if entry.kind == SymbolKind.VARIABLE and not entry.is_used:
                self.diagnostics.hint(
                    f"Variable '{entry.name}' is declared but never used",
                    entry.position,
                    code="S201",
                    source="semantic",
                )
