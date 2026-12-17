"""AST visitors for the NTSL compiler.

Provides:
    - :class:`ASTVisitor` -- base class with visit methods for every node type.
    - :class:`ASTPrettyPrinter` -- renders AST as indented tree text.
    - :class:`ASTVisualizer` -- renders AST as an HTML/SVG graph.
    - :class:`NodeCounterVisitor` -- counts nodes by type.
    - :class:`DepthAnalyzerVisitor` -- measures AST depth.
"""
from __future__ import annotations

from dataclasses import dataclass, field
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
    LiteralExpression,
    MemberAccessExpression,
    Node,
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


# ---------------------------------------------------------------------------
# Base AST Visitor
# ---------------------------------------------------------------------------

class ASTVisitor:
    """Base class for AST traversal visitors.

    Subclasses override the ``visit_*`` methods to implement specific
    behavior.  The default implementation recurses into children.

    The :meth:`visit` method dispatches to the correct ``visit_*``
    method based on the node type.
    """

    def visit(self, node: Node) -> None:
        """Dispatch to the correct visit method.

        Args:
            node: The AST node to visit.
        """
        if node is None:
            return
        method = getattr(self, f"visit_{type(node).__name__}", None)
        if method is not None:
            method(node)
        else:
            self._visit_children(node)

    def _visit_children(self, node: Node) -> None:
        """Visit all children of a node.

        Args:
            node: The node whose children to visit.
        """
        for child in node.children():
            if isinstance(child, Node):
                self.visit(child)

    # -----------------------------------------------------------------
    # Program-level nodes
    # -----------------------------------------------------------------

    def visit_ProgramNode(self, node: ProgramNode) -> None:
        """Visit a ProgramNode."""
        for inp in node.inputs:
            self.visit(inp)
        for decl in node.declarations:
            self.visit(decl)
        if node.body is not None:
            self.visit(node.body)

    # -----------------------------------------------------------------
    # Declaration nodes
    # -----------------------------------------------------------------

    def visit_InputDeclaration(self, node: InputDeclaration) -> None:
        """Visit an InputDeclaration."""
        if node.initial_value is not None:
            self.visit(node.initial_value)

    def visit_VariableDeclaration(self, node: VariableDeclaration) -> None:
        """Visit a VariableDeclaration."""
        if node.array_size is not None:
            self.visit(node.array_size)

    def visit_ConstDeclaration(self, node: ConstDeclaration) -> None:
        """Visit a ConstDeclaration."""
        if node.value is not None:
            self.visit(node.value)

    def visit_FunctionDeclaration(self, node: FunctionDeclaration) -> None:
        """Visit a FunctionDeclaration."""
        for param in node.parameters:
            self.visit(param)
        for lv in node.local_vars:
            self.visit(lv)
        if node.body is not None:
            self.visit(node.body)

    def visit_ProcedureDeclaration(self, node: ProcedureDeclaration) -> None:
        """Visit a ProcedureDeclaration."""
        for param in node.parameters:
            self.visit(param)
        for lv in node.local_vars:
            self.visit(lv)
        if node.body is not None:
            self.visit(node.body)

    def visit_Parameter(self, node: Parameter) -> None:
        """Visit a Parameter."""
        pass  # Leaf node

    # -----------------------------------------------------------------
    # Statement nodes
    # -----------------------------------------------------------------

    def visit_BlockStatement(self, node: BlockStatement) -> None:
        """Visit a BlockStatement."""
        for stmt in node.statements:
            self.visit(stmt)

    def visit_AssignmentStatement(self, node: AssignmentStatement) -> None:
        """Visit an AssignmentStatement."""
        if node.target is not None:
            self.visit(node.target)
        if node.value is not None:
            self.visit(node.value)

    def visit_IfStatement(self, node: IfStatement) -> None:
        """Visit an IfStatement."""
        if node.condition is not None:
            self.visit(node.condition)
        if node.then_branch is not None:
            self.visit(node.then_branch)
        if node.else_branch is not None:
            self.visit(node.else_branch)

    def visit_ForStatement(self, node: ForStatement) -> None:
        """Visit a ForStatement."""
        if node.start is not None:
            self.visit(node.start)
        if node.end is not None:
            self.visit(node.end)
        if node.body is not None:
            self.visit(node.body)

    def visit_WhileStatement(self, node: WhileStatement) -> None:
        """Visit a WhileStatement."""
        if node.condition is not None:
            self.visit(node.condition)
        if node.body is not None:
            self.visit(node.body)

    def visit_RepeatStatement(self, node: RepeatStatement) -> None:
        """Visit a RepeatStatement."""
        if node.body is not None:
            self.visit(node.body)
        if node.condition is not None:
            self.visit(node.condition)

    def visit_ExpressionStatement(self, node: ExpressionStatement) -> None:
        """Visit an ExpressionStatement."""
        if node.expression is not None:
            self.visit(node.expression)

    def visit_TradingStatement(self, node: TradingStatement) -> None:
        """Visit a TradingStatement."""
        if node.expression is not None:
            self.visit(node.expression)

    # -----------------------------------------------------------------
    # Expression nodes
    # -----------------------------------------------------------------

    def visit_BinaryExpression(self, node: BinaryExpression) -> None:
        """Visit a BinaryExpression."""
        if node.left is not None:
            self.visit(node.left)
        if node.right is not None:
            self.visit(node.right)

    def visit_UnaryExpression(self, node: UnaryExpression) -> None:
        """Visit a UnaryExpression."""
        if node.operand is not None:
            self.visit(node.operand)

    def visit_LiteralExpression(self, node: LiteralExpression) -> None:
        """Visit a LiteralExpression."""
        pass  # Leaf node

    def visit_IdentifierExpression(self, node: IdentifierExpression) -> None:
        """Visit an IdentifierExpression."""
        pass  # Leaf node

    def visit_SeriesAccessExpression(self, node: SeriesAccessExpression) -> None:
        """Visit a SeriesAccessExpression."""
        if node.index is not None:
            self.visit(node.index)

    def visit_FunctionCallExpression(self, node: FunctionCallExpression) -> None:
        """Visit a FunctionCallExpression."""
        for arg in node.arguments:
            self.visit(arg)

    def visit_ArrayAccessExpression(self, node: ArrayAccessExpression) -> None:
        """Visit an ArrayAccessExpression."""
        if node.index is not None:
            self.visit(node.index)

    def visit_MemberAccessExpression(self, node: MemberAccessExpression) -> None:
        """Visit a MemberAccessExpression."""
        pass  # Leaf node


# ---------------------------------------------------------------------------
# Pretty Printer
# ---------------------------------------------------------------------------

class ASTPrettyPrinter(ASTVisitor):
    """Pretty-prints the AST as an indented tree.

    Produces a human-readable indented text representation of the AST,
    showing every node with its key attributes.

    Example output::

        ProgramNode
          InputDeclaration name='Periodo' initial_value=14
          VariableDeclaration name='x' var_type='Float'
          BlockStatement
            AssignmentStatement
              IdentifierExpression name='x'
              LiteralExpression value='42' type=INTEGER_LITERAL
    """

    def __init__(self) -> None:
        """Initialize the pretty printer."""
        self._lines: List[str] = []
        self._depth: int = 0
        self._indent: str = "  "

    def print(self, node: Node) -> str:
        """Print the AST starting from a node.

        Args:
            node: The root node.

        Returns:
            The formatted tree as a string.
        """
        self._lines = []
        self._depth = 0
        self.visit(node)
        return "\n".join(self._lines)

    def _emit(self, text: str) -> None:
        """Emit a line with current indentation."""
        self._lines.append(self._indent * self._depth + text)

    def visit_ProgramNode(self, node: ProgramNode) -> None:
        """Visit a ProgramNode."""
        self._emit("ProgramNode")
        self._depth += 1
        if node.inputs:
            self._emit(f"inputs ({len(node.inputs)})")
            self._depth += 1
            for inp in node.inputs:
                self.visit(inp)
            self._depth -= 1
        if node.declarations:
            self._emit(f"declarations ({len(node.declarations)})")
            self._depth += 1
            for decl in node.declarations:
                self.visit(decl)
            self._depth -= 1
        if node.body is not None:
            self._emit("body")
            self._depth += 1
            self.visit(node.body)
            self._depth -= 1
        self._depth -= 1

    def visit_InputDeclaration(self, node: InputDeclaration) -> None:
        """Visit an InputDeclaration."""
        init = ""
        if node.initial_value is not None and isinstance(node.initial_value, LiteralExpression):
            init = f" initial_value={node.initial_value.value}"
        self._emit(f"InputDeclaration name='{node.name}'{init}")
        self._depth += 1
        if node.initial_value is not None:
            self.visit(node.initial_value)
        self._depth -= 1

    def visit_VariableDeclaration(self, node: VariableDeclaration) -> None:
        """Visit a VariableDeclaration."""
        arr = " [array]" if node.is_array else ""
        self._emit(f"VariableDeclaration name='{node.name}' type='{node.var_type}'{arr}")
        self._depth += 1
        if node.array_size is not None:
            self.visit(node.array_size)
        self._depth -= 1

    def visit_ConstDeclaration(self, node: ConstDeclaration) -> None:
        """Visit a ConstDeclaration."""
        self._emit(f"ConstDeclaration name='{node.name}'")
        self._depth += 1
        if node.value is not None:
            self.visit(node.value)
        self._depth -= 1

    def visit_FunctionDeclaration(self, node: FunctionDeclaration) -> None:
        """Visit a FunctionDeclaration."""
        params = ", ".join(f"{p.name}: {p.param_type}" for p in node.parameters)
        self._emit(f"FunctionDeclaration name='{node.name}' ({params}) -> {node.return_type}")
        self._depth += 1
        for lv in node.local_vars:
            self.visit(lv)
        if node.body is not None:
            self.visit(node.body)
        self._depth -= 1

    def visit_ProcedureDeclaration(self, node: ProcedureDeclaration) -> None:
        """Visit a ProcedureDeclaration."""
        params = ", ".join(f"{p.name}: {p.param_type}" for p in node.parameters)
        self._emit(f"ProcedureDeclaration name='{node.name}' ({params})")
        self._depth += 1
        for lv in node.local_vars:
            self.visit(lv)
        if node.body is not None:
            self.visit(node.body)
        self._depth -= 1

    def visit_BlockStatement(self, node: BlockStatement) -> None:
        """Visit a BlockStatement."""
        self._emit(f"BlockStatement ({len(node.statements)} stmts)")
        self._depth += 1
        for stmt in node.statements:
            self.visit(stmt)
        self._depth -= 1

    def visit_AssignmentStatement(self, node: AssignmentStatement) -> None:
        """Visit an AssignmentStatement."""
        self._emit("AssignmentStatement :=")
        self._depth += 1
        if node.target is not None:
            self.visit(node.target)
        if node.value is not None:
            self.visit(node.value)
        self._depth -= 1

    def visit_IfStatement(self, node: IfStatement) -> None:
        """Visit an IfStatement."""
        self._emit("IfStatement")
        self._depth += 1
        if node.condition is not None:
            self._emit("condition")
            self._depth += 1
            self.visit(node.condition)
            self._depth -= 1
        if node.then_branch is not None:
            self._emit("then")
            self._depth += 1
            self.visit(node.then_branch)
            self._depth -= 1
        if node.else_branch is not None:
            self._emit("else")
            self._depth += 1
            self.visit(node.else_branch)
            self._depth -= 1
        self._depth -= 1

    def visit_ForStatement(self, node: ForStatement) -> None:
        """Visit a ForStatement."""
        direction = "downto" if node.is_downto else "to"
        self._emit(f"ForStatement var='{node.loop_var}' {direction}")
        self._depth += 1
        if node.start is not None:
            self._emit("start")
            self._depth += 1
            self.visit(node.start)
            self._depth -= 1
        if node.end is not None:
            self._emit("end")
            self._depth += 1
            self.visit(node.end)
            self._depth -= 1
        if node.body is not None:
            self._emit("body")
            self._depth += 1
            self.visit(node.body)
            self._depth -= 1
        self._depth -= 1

    def visit_WhileStatement(self, node: WhileStatement) -> None:
        """Visit a WhileStatement."""
        self._emit("WhileStatement")
        self._depth += 1
        if node.condition is not None:
            self.visit(node.condition)
        if node.body is not None:
            self.visit(node.body)
        self._depth -= 1

    def visit_RepeatStatement(self, node: RepeatStatement) -> None:
        """Visit a RepeatStatement."""
        self._emit("RepeatStatement")
        self._depth += 1
        if node.body is not None:
            self.visit(node.body)
        if node.condition is not None:
            self.visit(node.condition)
        self._depth -= 1

    def visit_ExpressionStatement(self, node: ExpressionStatement) -> None:
        """Visit an ExpressionStatement."""
        self._emit("ExpressionStatement")
        self._depth += 1
        if node.expression is not None:
            self.visit(node.expression)
        self._depth -= 1

    def visit_TradingStatement(self, node: TradingStatement) -> None:
        """Visit a TradingStatement."""
        self._emit("TradingStatement")
        self._depth += 1
        if node.expression is not None:
            self.visit(node.expression)
        self._depth -= 1

    def visit_BinaryExpression(self, node: BinaryExpression) -> None:
        """Visit a BinaryExpression."""
        op = node.operator.value if node.operator else "?"
        self._emit(f"BinaryExpression op='{op}'")
        self._depth += 1
        if node.left is not None:
            self.visit(node.left)
        if node.right is not None:
            self.visit(node.right)
        self._depth -= 1

    def visit_UnaryExpression(self, node: UnaryExpression) -> None:
        """Visit a UnaryExpression."""
        op = node.operator.value if node.operator else "?"
        self._emit(f"UnaryExpression op='{op}'")
        self._depth += 1
        if node.operand is not None:
            self.visit(node.operand)
        self._depth -= 1

    def visit_LiteralExpression(self, node: LiteralExpression) -> None:
        """Visit a LiteralExpression."""
        t = node.literal_type.name if node.literal_type else "?"
        self._emit(f"LiteralExpression value='{node.value}' type={t}")

    def visit_IdentifierExpression(self, node: IdentifierExpression) -> None:
        """Visit an IdentifierExpression."""
        self._emit(f"IdentifierExpression name='{node.name}'")

    def visit_SeriesAccessExpression(self, node: SeriesAccessExpression) -> None:
        """Visit a SeriesAccessExpression."""
        self._emit(f"SeriesAccessExpression series='{node.series_name}'")
        self._depth += 1
        if node.index is not None:
            self.visit(node.index)
        self._depth -= 1

    def visit_FunctionCallExpression(self, node: FunctionCallExpression) -> None:
        """Visit a FunctionCallExpression."""
        self._emit(f"FunctionCallExpression name='{node.function_name}' ({len(node.arguments)} args)")
        self._depth += 1
        for arg in node.arguments:
            self.visit(arg)
        self._depth -= 1

    def visit_ArrayAccessExpression(self, node: ArrayAccessExpression) -> None:
        """Visit an ArrayAccessExpression."""
        self._emit(f"ArrayAccessExpression array='{node.array_name}'")
        self._depth += 1
        if node.index is not None:
            self.visit(node.index)
        self._depth -= 1

    def visit_MemberAccessExpression(self, node: MemberAccessExpression) -> None:
        """Visit a MemberAccessExpression."""
        self._emit(f"MemberAccessExpression object='{node.object_name}' member='{node.member_name}'")

    def visit_Parameter(self, node: Parameter) -> None:
        """Visit a Parameter."""
        self._emit(f"Parameter name='{node.name}' type='{node.param_type}'")


# ---------------------------------------------------------------------------
# AST Visualizer (HTML/SVG)
# ---------------------------------------------------------------------------

class ASTVisualizer(ASTVisitor):
    """Renders the AST as a Graphviz DOT graph.

    Produces a DOT graph string that can be rendered with Graphviz
    or any DOT-compatible visualizer.

    Example::

        from engine.ntsl import Lexer, Parser
        from engine.ntsl.visitors import ASTVisualizer

        lexer = Lexer(source)
        parser = Parser(lexer.tokenize())
        ast = parser.parse_program()

        viz = ASTVisualizer()
        dot = viz.render(ast)
    """

    def __init__(self) -> None:
        """Initialize the visualizer."""
        self._nodes: List[str] = []
        self._edges: List[str] = []
        self._counter: int = 0

    def render(self, node: Node) -> str:
        """Render the AST as a DOT graph.

        Args:
            node: The root node.

        Returns:
            DOT graph string.
        """
        self._nodes = []
        self._edges = []
        self._counter = 0
        root_id = self._visit(node)
        return self._format_dot(root_id)

    def _visit(self, node: Node) -> int:
        """Visit a node and return its DOT id.

        Args:
            node: The AST node.

        Returns:
            The unique DOT node id.
        """
        if node is None:
            return -1
        self._counter += 1
        node_id = self._counter
        label = self._label(node)
        self._nodes.append(f'  node{node_id} [label="{label}"];')
        for child in node.children():
            if isinstance(child, Node):
                child_id = self._visit(child)
                if child_id > 0:
                    self._edges.append(f"  node{node_id} -> node{child_id};")
        return node_id

    def _label(self, node: Node) -> str:
        """Get a DOT label for a node.

        Args:
            node: The AST node.

        Returns:
            A short label string.
        """
        name = type(node).__name__
        if isinstance(node, LiteralExpression):
            t = node.literal_type.name if node.literal_type else "?"
            return f"{name}\\nvalue='{node.value}'\\ntype={t}"
        if isinstance(node, IdentifierExpression):
            return f"{name}\\nname='{node.name}'"
        if isinstance(node, BinaryExpression):
            op = node.operator.value if node.operator else "?"
            return f"{name}\\nop='{op}'"
        if isinstance(node, UnaryExpression):
            op = node.operator.value if node.operator else "?"
            return f"{name}\\nop='{op}'"
        if isinstance(node, FunctionCallExpression):
            return f"{name}\\nfunc='{node.function_name}'"
        if isinstance(node, VariableDeclaration):
            return f"{name}\\nname='{node.name}'\\ntype='{node.var_type}'"
        if isinstance(node, ConstDeclaration):
            return f"{name}\\nname='{node.name}'"
        if isinstance(node, InputDeclaration):
            return f"{name}\\nname='{node.name}'"
        if isinstance(node, FunctionDeclaration):
            return f"{name}\\nname='{node.name}'"
        if isinstance(node, ProcedureDeclaration):
            return f"{name}\\nname='{node.name}'"
        if isinstance(node, SeriesAccessExpression):
            return f"{name}\\nseries='{node.series_name}'"
        if isinstance(node, MemberAccessExpression):
            return f"{name}\\nobject='{node.object_name}'\\nmember='{node.member_name}'"
        if isinstance(node, ForStatement):
            d = "downto" if node.is_downto else "to"
            return f"{name}\\nvar='{node.loop_var}' {d}"
        if isinstance(node, Parameter):
            return f"{name}\\nname='{node.name}'\\ntype='{node.param_type}'"
        return name

    def _format_dot(self, root_id: int) -> str:
        """Format the DOT graph string.

        Args:
            root_id: The root node id.

        Returns:
            Complete DOT graph string.
        """
        lines = ["digraph AST {", "  rankdir=TB;"]
        lines.append('  node [shape=box, style="rounded,filled", fillcolor="#f5f5f5"];')
        lines.append('  node1 [fillcolor="#90EE90"];')
        lines.extend(self._nodes)
        lines.extend(self._edges)
        lines.append("}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Node Counter Visitor
# ---------------------------------------------------------------------------

class NodeCounterVisitor(ASTVisitor):
    """Counts AST nodes by type.

    Traverses the AST and counts how many of each node type appear.

    Attributes:
        counts: Dict mapping type name to count.
    """

    def __init__(self) -> None:
        """Initialize the counter."""
        self.counts: Dict[str, int] = {}
        self._total: int = 0

    def count(self, node: Node) -> Dict[str, int]:
        """Count nodes in the AST.

        Args:
            node: The root node.

        Returns:
            Dict mapping type name to count.
        """
        self.counts = {}
        self._total = 0
        self.visit(node)
        return dict(self.counts)

    @property
    def total(self) -> int:
        """Total number of nodes."""
        return self._total

    def visit(self, node: Node) -> None:
        """Visit and count a node."""
        if node is None:
            return
        name = type(node).__name__
        self.counts[name] = self.counts.get(name, 0) + 1
        self._total += 1
        super().visit(node)


# ---------------------------------------------------------------------------
# Depth Analyzer Visitor
# ---------------------------------------------------------------------------

class DepthAnalyzerVisitor(ASTVisitor):
    """Measures the maximum depth of the AST.

    Traverses the AST tracking the nesting depth, reporting the
    maximum depth and the path to the deepest node.

    Attributes:
        max_depth: The maximum depth found.
    """

    def __init__(self) -> None:
        """Initialize the depth analyzer."""
        self.max_depth: int = 0
        self._current_depth: int = 0
        self._deepest_path: List[str] = []
        self._current_path: List[str] = []

    def analyze(self, node: Node) -> int:
        """Analyze the AST depth.

        Args:
            node: The root node.

        Returns:
            The maximum depth.
        """
        self.max_depth = 0
        self._current_depth = 0
        self._deepest_path = []
        self._current_path = []
        self.visit(node)
        return self.max_depth

    @property
    def deepest_path(self) -> List[str]:
        """The path from root to the deepest node."""
        return list(self._deepest_path)

    def visit(self, node: Node) -> None:
        """Visit a node, tracking depth."""
        if node is None:
            return
        self._current_depth += 1
        self._current_path.append(type(node).__name__)
        if self._current_depth > self.max_depth:
            self.max_depth = self._current_depth
            self._deepest_path = list(self._current_path)
        super().visit(node)
        self._current_depth -= 1
        self._current_path.pop()
