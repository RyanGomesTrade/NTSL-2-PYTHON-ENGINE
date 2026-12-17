"""AST node definitions for the NTSL compiler.

Defines the complete Abstract Syntax Tree used by the parser, semantic
analyzer, and runtime.  Every NTSL construct maps to a node type.

Node hierarchy::

    Node (base)
    ├── ProgramNode          (top-level strategy)
    ├── DeclarationNode (base)
    │   ├── InputDeclaration
    │   ├── VariableDeclaration
    │   ├── ConstDeclaration
    │   ├── FunctionDeclaration
    │   ├── ProcedureDeclaration
    │   └── Parameter
    ├── StatementNode (base)
    │   ├── BlockStatement
    │   ├── AssignmentStatement
    │   ├── IfStatement
    │   ├── ForStatement
    │   ├── WhileStatement
    │   ├── RepeatStatement
    │   ├── ExpressionStatement
    │   └── TradingStatement
    ├── ExpressionNode (base)
    │   ├── BinaryExpression
    │   ├── UnaryExpression
    │   ├── LiteralExpression
    │   ├── IdentifierExpression
    │   ├── SeriesAccessExpression
    │   ├── FunctionCallExpression
    │   ├── ArrayAccessExpression
    │   ├── MemberAccessExpression
    │   └── ParenExpression
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Union

from .tokens import SourcePosition, Token, TokenType


# ---------------------------------------------------------------------------
# Base classes
# ---------------------------------------------------------------------------

@dataclass
class Node:
    """Base class for all AST nodes.

    Every node carries a source position for diagnostics and
    error reporting.
    """

    position: SourcePosition

    def accept(self, visitor: "ASTVisitor") -> None:
        """Accept a visitor (visitor pattern for tree traversal).

        Args:
            visitor: An :class:`ASTVisitor` instance.
        """
        raise NotImplementedError(
            f"accept() not implemented for {type(self).__name__}"
        )

    def children(self) -> List["Node"]:
        """Return child nodes for tree traversal.

        Returns:
            List of child Node objects (empty for leaf nodes).
        """
        return []


@dataclass
class DeclarationNode(Node):
    """Base class for all declaration nodes."""


@dataclass
class StatementNode(Node):
    """Base class for all statement nodes."""


@dataclass
class ExpressionNode(Node):
    """Base class for all expression nodes."""


# ---------------------------------------------------------------------------
# Top-level program node
# ---------------------------------------------------------------------------

@dataclass
class ProgramNode(Node):
    """Root AST node representing a complete NTSL strategy.

    A program has three sections (per the NTSL manual):
        1. Input declarations (parameters)
        2. Var/Const declarations (variables, constants, functions, procedures)
        3. Code block (begin...end)

    Attributes:
        inputs: List of input parameter declarations.
        declarations: List of variable, const, function, and procedure
                      declarations.
        body: The main code block (begin...end).
    """

    inputs: List[InputDeclaration] = field(default_factory=list)
    declarations: List[DeclarationNode] = field(default_factory=list)
    body: Optional[BlockStatement] = None

    def children(self) -> List[Node]:
        """Return all child nodes."""
        result: List[Node] = list(self.inputs)
        result.extend(self.declarations)
        if self.body is not None:
            result.append(self.body)
        return result

    def accept(self, visitor: "ASTVisitor") -> None:
        """Accept visitor."""
        visitor.visit_program(self)


# ---------------------------------------------------------------------------
# Declaration nodes
# ---------------------------------------------------------------------------

@dataclass
class InputDeclaration(DeclarationNode):
    """An input parameter declaration.

    NTSL syntax: ``NAME(initial_value)``

    Attributes:
        name: Parameter name (e.g., "Periodo").
        initial_value: The default value expression.
    """

    name: str = ""
    initial_value: Optional[ExpressionNode] = None

    def children(self) -> List[Node]:
        """Return child nodes."""
        return [self.initial_value] if self.initial_value else []

    def accept(self, visitor: "ASTVisitor") -> None:
        """Accept visitor."""
        visitor.visit_input_declaration(self)


@dataclass
class VariableDeclaration(DeclarationNode):
    """A variable declaration.

    NTSL syntax: ``name : Type`` or ``name : Array[size] of Type``

    Attributes:
        name: Variable name.
        var_type: Type name string (e.g., "Float", "Integer").
        is_array: Whether this is an array declaration.
        array_size: Array size expression (if is_array).
        array_element_type: Element type for arrays.
    """

    name: str = ""
    var_type: str = ""
    is_array: bool = False
    array_size: Optional[ExpressionNode] = None
    array_element_type: str = ""

    def children(self) -> List[Node]:
        """Return child nodes."""
        return [self.array_size] if self.array_size else []

    def accept(self, visitor: "ASTVisitor") -> None:
        """Accept visitor."""
        visitor.visit_variable_declaration(self)


@dataclass
class ConstDeclaration(DeclarationNode):
    """A constant declaration.

    NTSL syntax: ``const NAME = value``

    Attributes:
        name: Constant name.
        value: The constant value expression.
    """

    name: str = ""
    value: Optional[ExpressionNode] = None

    def children(self) -> List[Node]:
        """Return child nodes."""
        return [self.value] if self.value else []

    def accept(self, visitor: "ASTVisitor") -> None:
        """Accept visitor."""
        visitor.visit_const_declaration(self)


@dataclass
class Parameter:
    """A function/procedure parameter.

    NTSL syntax: ``name : Type`` (within function/procedure signature)

    Attributes:
        name: Parameter name.
        param_type: Parameter type name.
        position: Source position.
    """

    name: str = ""
    param_type: str = ""
    position: SourcePosition = field(
        default_factory=lambda: SourcePosition()
    )


@dataclass
class FunctionDeclaration(DeclarationNode):
    """A user-defined function declaration.

    NTSL syntax::

        function Name(param1 : Type; param2 : Type) : ReturnType;
        begin
            ...body...
        end;

    Attributes:
        name: Function name.
        parameters: List of function parameters.
        return_type: Return type name.
        body: Function body (block statement).
    """

    name: str = ""
    parameters: List[Parameter] = field(default_factory=list)
    return_type: str = ""
    body: Optional[BlockStatement] = None
    local_vars: List["VariableDeclaration"] = field(default_factory=list)

    def children(self) -> List[Node]:
        """Return child nodes."""
        result: List[Node] = []
        result.extend(self.local_vars)
        if self.body is not None:
            result.append(self.body)
        return result

    def accept(self, visitor: "ASTVisitor") -> None:
        """Accept visitor."""
        visitor.visit_function_declaration(self)


@dataclass
class ProcedureDeclaration(DeclarationNode):
    """A user-defined procedure declaration.

    NTSL syntax::

        procedure Name(param1 : Type);
        begin
            ...body...
        end;

    Attributes:
        name: Procedure name.
        parameters: List of procedure parameters.
        body: Procedure body (block statement).
        local_vars: Local variable declarations.
    """

    name: str = ""
    parameters: List[Parameter] = field(default_factory=list)
    body: Optional[BlockStatement] = None
    local_vars: List["VariableDeclaration"] = field(default_factory=list)

    def children(self) -> List[Node]:
        """Return child nodes."""
        result: List[Node] = []
        if self.body is not None:
            result.append(self.body)
        return result

    def accept(self, visitor: "ASTVisitor") -> None:
        """Accept visitor."""
        visitor.visit_procedure_declaration(self)


# ---------------------------------------------------------------------------
# Statement nodes
# ---------------------------------------------------------------------------

@dataclass
class BlockStatement(StatementNode):
    """A block of statements delimited by begin...end.

    Attributes:
        statements: List of statements inside the block.
    """

    statements: List[StatementNode] = field(default_factory=list)

    def children(self) -> List[Node]:
        """Return child nodes."""
        return list(self.statements)

    def accept(self, visitor: "ASTVisitor") -> None:
        """Accept visitor."""
        visitor.visit_block_statement(self)


@dataclass
class AssignmentStatement(StatementNode):
    """An assignment statement.

    NTSL syntax: ``target := expression``

    Attributes:
        target: The left-hand side (identifier or series access).
        value: The right-hand side expression.
    """

    target: Optional[ExpressionNode] = None
    value: Optional[ExpressionNode] = None

    def children(self) -> List[Node]:
        """Return child nodes."""
        result: List[Node] = []
        if self.target is not None:
            result.append(self.target)
        if self.value is not None:
            result.append(self.value)
        return result

    def accept(self, visitor: "ASTVisitor") -> None:
        """Accept visitor."""
        visitor.visit_assignment_statement(self)


@dataclass
class IfStatement(StatementNode):
    """An if-then-else statement.

    NTSL syntax::

        if (condition) then
            thenStatement
        else
            elseStatement

    Attributes:
        condition: The condition expression.
        then_branch: Statement(s) executed if condition is true.
        else_branch: Optional statement(s) executed if condition is false.
    """

    condition: Optional[ExpressionNode] = None
    then_branch: Optional[StatementNode] = None
    else_branch: Optional[StatementNode] = None

    def children(self) -> List[Node]:
        """Return child nodes."""
        result: List[Node] = []
        if self.condition is not None:
            result.append(self.condition)
        if self.then_branch is not None:
            result.append(self.then_branch)
        if self.else_branch is not None:
            result.append(self.else_branch)
        return result

    def accept(self, visitor: "ASTVisitor") -> None:
        """Accept visitor."""
        visitor.visit_if_statement(self)


@dataclass
class ForStatement(StatementNode):
    """A for-to/downto-do loop statement.

    NTSL syntax::

        for var := start to end do
            body

        for var := start downto end do
            body

    Attributes:
        loop_var: The loop variable name.
        start: Start expression.
        end: End expression.
        is_downto: True if downto, False if to.
        body: The loop body statement.
    """

    loop_var: str = ""
    start: Optional[ExpressionNode] = None
    end: Optional[ExpressionNode] = None
    is_downto: bool = False
    body: Optional[StatementNode] = None

    def children(self) -> List[Node]:
        """Return child nodes."""
        result: List[Node] = []
        if self.start is not None:
            result.append(self.start)
        if self.end is not None:
            result.append(self.end)
        if self.body is not None:
            result.append(self.body)
        return result

    def accept(self, visitor: "ASTVisitor") -> None:
        """Accept visitor."""
        visitor.visit_for_statement(self)


@dataclass
class WhileStatement(StatementNode):
    """A while-do loop statement.

    NTSL syntax::

        while (condition) do
            body

    Attributes:
        condition: The loop condition expression.
        body: The loop body statement.
    """

    condition: Optional[ExpressionNode] = None
    body: Optional[StatementNode] = None

    def children(self) -> List[Node]:
        """Return child nodes."""
        result: List[Node] = []
        if self.condition is not None:
            result.append(self.condition)
        if self.body is not None:
            result.append(self.body)
        return result

    def accept(self, visitor: "ASTVisitor") -> None:
        """Accept visitor."""
        visitor.visit_while_statement(self)


@dataclass
class RepeatStatement(StatementNode):
    """A repeat-until loop statement.

    NTSL syntax::

        repeat
            body
        until (condition)

    Attributes:
        body: The loop body (block statement).
        condition: The exit condition expression.
    """

    body: Optional[BlockStatement] = None
    condition: Optional[ExpressionNode] = None

    def children(self) -> List[Node]:
        """Return child nodes."""
        result: List[Node] = []
        if self.body is not None:
            result.append(self.body)
        if self.condition is not None:
            result.append(self.condition)
        return result

    def accept(self, visitor: "ASTVisitor") -> None:
        """Accept visitor."""
        visitor.visit_repeat_statement(self)


@dataclass
class ExpressionStatement(StatementNode):
    """A bare expression used as a statement (e.g., function call).

    Attributes:
        expression: The expression.
    """

    expression: Optional[ExpressionNode] = None

    def children(self) -> List[Node]:
        """Return child nodes."""
        return [self.expression] if self.expression else []

    def accept(self, visitor: "ASTVisitor") -> None:
        """Accept visitor."""
        visitor.visit_expression_statement(self)


@dataclass
class TradingStatement(ExpressionStatement):
    """A trading-related statement (buy, sell, plot, etc.).

    This is a specialization of ExpressionStatement for trading actions
    like Buy(), Sell(), BuyToCover(), SellToCover(), Plot(), PaintBar(),
    etc.  It wraps a FunctionCallExpression.

    Attributes:
        expression: The trading function call expression.
    """

    def accept(self, visitor: "ASTVisitor") -> None:
        """Accept visitor."""
        visitor.visit_trading_statement(self)


# ---------------------------------------------------------------------------
# Expression nodes
# ---------------------------------------------------------------------------

@dataclass
class BinaryExpression(ExpressionNode):
    """A binary expression (e.g., ``a + b``, ``a > b``, ``a and b``).

    Attributes:
        left: Left operand.
        operator: The operator token.
        right: Right operand.
    """

    left: Optional[ExpressionNode] = None
    operator: Optional[Token] = None
    right: Optional[ExpressionNode] = None

    def children(self) -> List[Node]:
        """Return child nodes."""
        result: List[Node] = []
        if self.left is not None:
            result.append(self.left)
        if self.right is not None:
            result.append(self.right)
        return result

    def accept(self, visitor: "ASTVisitor") -> None:
        """Accept visitor."""
        visitor.visit_binary_expression(self)

    @property
    def operator_str(self) -> str:
        """Return the operator string representation."""
        return self.operator.value if self.operator else ""


@dataclass
class UnaryExpression(ExpressionNode):
    """A unary expression (e.g., ``-x``, ``not x``).

    Attributes:
        operator: The operator token (MINUS or NOT).
        operand: The operand expression.
    """

    operator: Optional[Token] = None
    operand: Optional[ExpressionNode] = None

    def children(self) -> List[Node]:
        """Return child nodes."""
        return [self.operand] if self.operand else []

    def accept(self, visitor: "ASTVisitor") -> None:
        """Accept visitor."""
        visitor.visit_unary_expression(self)

    @property
    def operator_str(self) -> str:
        """Return the operator string representation."""
        return self.operator.value if self.operator else ""


@dataclass
class LiteralExpression(ExpressionNode):
    """A literal value expression (integer, float, string, boolean).

    Attributes:
        value: The literal value as a string.
        literal_type: The token type (INTEGER_LITERAL, FLOAT_LITERAL,
                      STRING_LITERAL, TRUE, FALSE, etc.).
    """

    value: str = ""
    literal_type: Optional[TokenType] = None

    def children(self) -> List[Node]:
        """Return child nodes (leaf node, no children)."""
        return []

    def accept(self, visitor: "ASTVisitor") -> None:
        """Accept visitor."""
        visitor.visit_literal_expression(self)


@dataclass
class IdentifierExpression(ExpressionNode):
    """An identifier reference expression.

    Attributes:
        name: The identifier name.
    """

    name: str = ""

    def children(self) -> List[Node]:
        """Return child nodes (leaf node)."""
        return []

    def accept(self, visitor: "ASTVisitor") -> None:
        """Accept visitor."""
        visitor.visit_identifier_expression(self)


@dataclass
class SeriesAccessExpression(ExpressionNode):
    """A series access expression (e.g., ``Close[0]``, ``Volume[1]``,
    ``TopBottomDetector(3)[2]``).

    Represents indexing into a data series, a variable series, or an
    arbitrary expression's own per-bar history (e.g. a direct indicator
    call - real NTSL scripts commonly write ``RSI(14)[1]`` without an
    intermediate Var).

    Attributes:
        series_name: The series identifier (e.g., "Close", "Preco") -
            used when the indexed base is a plain name. Empty when
            `base_expression` is set instead.
        index: The index expression (e.g., 0, 1, nIndex).
        base_expression: Set instead of `series_name` when the indexed
            base isn't a plain identifier (e.g. a function call like
            ``TopBottomDetector(3)``) - the runtime maintains a
            per-call-site history buffer for these (see
            NTSLRuntime._eval_series_access).
    """

    series_name: str = ""
    index: Optional[ExpressionNode] = None
    base_expression: Optional[ExpressionNode] = None

    def children(self) -> List[Node]:
        """Return child nodes."""
        result: List[Node] = []
        if self.base_expression:
            result.append(self.base_expression)
        if self.index:
            result.append(self.index)
        return result

    def accept(self, visitor: "ASTVisitor") -> None:
        """Accept visitor."""
        visitor.visit_series_access_expression(self)


@dataclass
class FunctionCallExpression(ExpressionNode):
    """A function call expression.

    Attributes:
        function_name: The function name.
        arguments: List of argument expressions.
    """

    function_name: str = ""
    arguments: List[ExpressionNode] = field(default_factory=list)

    def children(self) -> List[Node]:
        """Return child nodes."""
        return list(self.arguments)

    def accept(self, visitor: "ASTVisitor") -> None:
        """Accept visitor."""
        visitor.visit_function_call_expression(self)


@dataclass
class ArrayAccessExpression(ExpressionNode):
    """An array element access expression (e.g., ``lista[i]``).

    Attributes:
        array_name: The array variable name.
        index: The index expression.
    """

    array_name: str = ""
    index: Optional[ExpressionNode] = None

    def children(self) -> List[Node]:
        """Return child nodes."""
        return [self.index] if self.index else []

    def accept(self, visitor: "ASTVisitor") -> None:
        """Accept visitor."""
        visitor.visit_array_access_expression(self)


@dataclass
class LineIndexExpression(ExpressionNode):
    """A multi-line indicator output selector (e.g. ``MACD(26,12,9)|1|``).

    Several NTSL indicators compute more than one output line (MACD's
    line/histogram, BollingerBands' upper/lower band, DiPDiM's DI+/DI-,
    etc.). The manual selects among them with a postfix ``|Linha|``
    applied to the call, not an extra positional argument.

    Attributes:
        call: The wrapped expression (normally a FunctionCallExpression).
        index: The line-selector expression (0, 1, ...).
    """

    call: Optional[ExpressionNode] = None
    index: Optional[ExpressionNode] = None

    def children(self) -> List[Node]:
        """Return child nodes."""
        return [n for n in (self.call, self.index) if n is not None]

    def accept(self, visitor: "ASTVisitor") -> None:
        """Accept visitor."""
        visitor.visit_line_index_expression(self)


@dataclass
class MemberAccessExpression(ExpressionNode):
    """A member access expression (e.g., ``WDOFUT.close``).

    Used for accessing data series of a declared Asset.

    Attributes:
        object_name: The object/asset name (e.g., "WDOFUT").
        member_name: The member name (e.g., "close", "open").
    """

    object_name: str = ""
    member_name: str = ""

    def children(self) -> List[Node]:
        """Return child nodes (leaf node)."""
        return []

    def accept(self, visitor: "ASTVisitor") -> None:
        """Accept visitor."""
        visitor.visit_member_access_expression(self)


# ---------------------------------------------------------------------------
# AST Visitor (base class for tree traversal)
# ---------------------------------------------------------------------------

class ASTVisitor:
    """Base class for AST visitors (visitor pattern).

    Subclasses override specific visit_* methods to implement
    type-specific processing.  The default implementations call
    :meth:`visit_children` to traverse child nodes.
    """

    def visit_program(self, node: ProgramNode) -> None:
        """Visit a ProgramNode."""
        self.visit_children(node)

    def visit_input_declaration(self, node: InputDeclaration) -> None:
        """Visit an InputDeclaration."""
        self.visit_children(node)

    def visit_variable_declaration(
        self, node: VariableDeclaration
    ) -> None:
        """Visit a VariableDeclaration."""
        self.visit_children(node)

    def visit_const_declaration(self, node: ConstDeclaration) -> None:
        """Visit a ConstDeclaration."""
        self.visit_children(node)

    def visit_function_declaration(
        self, node: FunctionDeclaration
    ) -> None:
        """Visit a FunctionDeclaration."""
        self.visit_children(node)

    def visit_procedure_declaration(
        self, node: ProcedureDeclaration
    ) -> None:
        """Visit a ProcedureDeclaration."""
        self.visit_children(node)

    def visit_block_statement(self, node: BlockStatement) -> None:
        """Visit a BlockStatement."""
        self.visit_children(node)

    def visit_assignment_statement(
        self, node: AssignmentStatement
    ) -> None:
        """Visit an AssignmentStatement."""
        self.visit_children(node)

    def visit_if_statement(self, node: IfStatement) -> None:
        """Visit an IfStatement."""
        self.visit_children(node)

    def visit_for_statement(self, node: ForStatement) -> None:
        """Visit a ForStatement."""
        self.visit_children(node)

    def visit_while_statement(self, node: WhileStatement) -> None:
        """Visit a WhileStatement."""
        self.visit_children(node)

    def visit_repeat_statement(self, node: RepeatStatement) -> None:
        """Visit a RepeatStatement."""
        self.visit_children(node)

    def visit_expression_statement(
        self, node: ExpressionStatement
    ) -> None:
        """Visit an ExpressionStatement."""
        self.visit_children(node)

    def visit_trading_statement(self, node: TradingStatement) -> None:
        """Visit a TradingStatement."""
        self.visit_children(node)

    def visit_binary_expression(
        self, node: BinaryExpression
    ) -> None:
        """Visit a BinaryExpression."""
        self.visit_children(node)

    def visit_unary_expression(
        self, node: UnaryExpression
    ) -> None:
        """Visit a UnaryExpression."""
        self.visit_children(node)

    def visit_literal_expression(
        self, node: LiteralExpression
    ) -> None:
        """Visit a LiteralExpression."""
        self.visit_children(node)

    def visit_identifier_expression(
        self, node: IdentifierExpression
    ) -> None:
        """Visit an IdentifierExpression."""
        self.visit_children(node)

    def visit_series_access_expression(
        self, node: SeriesAccessExpression
    ) -> None:
        """Visit a SeriesAccessExpression."""
        self.visit_children(node)

    def visit_function_call_expression(
        self, node: FunctionCallExpression
    ) -> None:
        """Visit a FunctionCallExpression."""
        self.visit_children(node)

    def visit_array_access_expression(
        self, node: ArrayAccessExpression
    ) -> None:
        """Visit an ArrayAccessExpression."""
        self.visit_children(node)

    def visit_member_access_expression(
        self, node: MemberAccessExpression
    ) -> None:
        """Visit a MemberAccessExpression."""
        self.visit_children(node)

    def visit_children(self, node: Node) -> None:
        """Visit all children of a node."""
        for child in node.children():
            if child is not None:
                child.accept(self)

    def visit(self, node: Node) -> None:
        """Visit a node by calling its accept method."""
        node.accept(self)
