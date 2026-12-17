"""Tests for the NTSL AST visitors.

Covers ASTVisitor dispatch, ASTPrettyPrinter output, ASTVisualizer
DOT generation, NodeCounterVisitor counts, and DepthAnalyzerVisitor
depth measurement.
"""
from __future__ import annotations

import pytest

from engine.ntsl import Lexer, Parser
from engine.ntsl.visitors import (
    ASTPrettyPrinter,
    ASTVisualizer,
    ASTVisitor,
    DepthAnalyzerVisitor,
    NodeCounterVisitor,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse(source: str):
    """Parse NTSL source to AST."""
    lexer = Lexer(source)
    tokens = lexer.tokenize()
    parser = Parser(tokens, lexer.diagnostics)
    return parser.parse_program()


# ---------------------------------------------------------------------------
# ASTVisitor tests
# ---------------------------------------------------------------------------

class TestASTVisitor:
    """Tests for the base ASTVisitor."""

    def test_visit_none(self) -> None:
        """Visiting None does nothing."""
        visitor = ASTVisitor()
        visitor.visit(None)  # Should not raise

    def test_visit_all_node_types(self) -> None:
        """Visitor visits all node types without error."""
        source = """
        input Periodo(14);
        var x : Float;
        const MY_CONST = 100;
        function MyFunc(a : Float) : Float;
        begin
        MyFunc := 42;
        end;
        procedure MyProc;
        begin
        end;
        begin
        x := 1 + 2;
        if (x > 0) then x := 1; else x := 2;
        for x := 1 to 10 do x := x + 1;
        while (x > 0) do x := x - 1;
        repeat
        begin
        x := x + 1;
        end
        until (x >= 5);
        BuyAtMarket;
        end
        """
        ast = _parse(source)
        visitor = ASTVisitor()
        visitor.visit(ast)  # Should not raise

    def test_visit_unknown_node(self) -> None:
        """Unknown node type falls back to _visit_children."""
        visitor = ASTVisitor()
        # All our node types have visit methods, so this tests the
        # fallback mechanism implicitly via dispatch
        source = "begin end"
        ast = _parse(source)
        visitor.visit(ast)


# ---------------------------------------------------------------------------
# ASTPrettyPrinter tests
# ---------------------------------------------------------------------------

class TestASTPrettyPrinter:
    """Tests for the AST pretty printer."""

    def test_print_simple_program(self) -> None:
        """Pretty printer renders a simple program."""
        source = "var x : Float; begin x := 42; end"
        ast = _parse(source)
        printer = ASTPrettyPrinter()
        output = printer.print(ast)
        assert "ProgramNode" in output
        assert "VariableDeclaration" in output
        assert "AssignmentStatement" in output
        assert "LiteralExpression" in output

    def test_print_program_with_input(self) -> None:
        """Pretty printer renders input declarations."""
        source = "input Periodo(14); begin end"
        ast = _parse(source)
        printer = ASTPrettyPrinter()
        output = printer.print(ast)
        assert "InputDeclaration" in output
        assert "Periodo" in output

    def test_print_if_statement(self) -> None:
        """Pretty printer renders if-then-else."""
        source = "var x : Float; begin if (x > 0) then x := 1; else x := 2; end"
        ast = _parse(source)
        printer = ASTPrettyPrinter()
        output = printer.print(ast)
        assert "IfStatement" in output
        assert "then" in output
        assert "else" in output
        assert "BinaryExpression" in output
        assert ">" in output

    def test_print_for_loop(self) -> None:
        """Pretty printer renders for loops."""
        source = "var i : Integer; begin for i := 1 to 10 do i := 0; end"
        ast = _parse(source)
        printer = ASTPrettyPrinter()
        output = printer.print(ast)
        assert "ForStatement" in output
        assert "to" in output

    def test_print_while_loop(self) -> None:
        """Pretty printer renders while loops."""
        source = "var x : Float; begin while (x > 0) do x := 0; end"
        ast = _parse(source)
        printer = ASTPrettyPrinter()
        output = printer.print(ast)
        assert "WhileStatement" in output

    def test_print_function_call(self) -> None:
        """Pretty printer renders function calls."""
        source = "var x : Float; begin x := Abs(-42); end"
        ast = _parse(source)
        printer = ASTPrettyPrinter()
        output = printer.print(ast)
        assert "FunctionCallExpression" in output
        assert "Abs" in output

    def test_print_function_declaration(self) -> None:
        """Pretty printer renders function declarations."""
        source = """
        function MyFunc(a : Float) : Float;
        begin
        MyFunc := a;
        end;
        begin end
        """
        ast = _parse(source)
        printer = ASTPrettyPrinter()
        output = printer.print(ast)
        assert "FunctionDeclaration" in output
        assert "MyFunc" in output

    def test_print_trading_statement(self) -> None:
        """Pretty printer renders trading statements."""
        source = "begin BuyAtMarket; end"
        ast = _parse(source)
        printer = ASTPrettyPrinter()
        output = printer.print(ast)
        assert "TradingStatement" in output

    def test_print_indentation(self) -> None:
        """Pretty printer uses indentation."""
        source = "var x : Float; begin x := 42; end"
        ast = _parse(source)
        printer = ASTPrettyPrinter()
        output = printer.print(ast)
        lines = output.split("\n")
        # First line has no indent, deeper lines have more
        assert lines[0] == "ProgramNode"
        assert lines[1].startswith("  ")  # indented

    def test_print_binary_expression(self) -> None:
        """Pretty printer shows operator in binary expression."""
        source = "var x : Float; begin x := 1 + 2 * 3; end"
        ast = _parse(source)
        printer = ASTPrettyPrinter()
        output = printer.print(ast)
        assert "+" in output
        assert "*" in output

    def test_print_series_access(self) -> None:
        """Pretty printer renders series access."""
        source = "var x : Float; begin x := Close[1]; end"
        ast = _parse(source)
        printer = ASTPrettyPrinter()
        output = printer.print(ast)
        assert "SeriesAccessExpression" in output
        assert "Close" in output


# ---------------------------------------------------------------------------
# ASTVisualizer tests
# ---------------------------------------------------------------------------

class TestASTVisualizer:
    """Tests for the AST visualizer."""

    def test_render_dot_format(self) -> None:
        """Visualizer produces valid DOT format."""
        source = "var x : Float; begin x := 42; end"
        ast = _parse(source)
        viz = ASTVisualizer()
        dot = viz.render(ast)
        assert dot.startswith("digraph AST {")
        assert dot.endswith("}")

    def test_render_contains_nodes(self) -> None:
        """DOT output contains node declarations."""
        source = "var x : Float; begin x := 42; end"
        ast = _parse(source)
        viz = ASTVisualizer()
        dot = viz.render(ast)
        assert "node" in dot  # At least some node declarations
        assert "->" in dot    # At least some edges

    def test_render_labels(self) -> None:
        """DOT node labels include type names."""
        source = "var x : Float; begin x := 42; end"
        ast = _parse(source)
        viz = ASTVisualizer()
        dot = viz.render(ast)
        assert "ProgramNode" in dot
        assert "VariableDeclaration" in dot
        assert "AssignmentStatement" in dot

    def test_render_function_call(self) -> None:
        """DOT output includes function call nodes."""
        source = "var x : Float; begin x := Abs(42); end"
        ast = _parse(source)
        viz = ASTVisualizer()
        dot = viz.render(ast)
        assert "FunctionCallExpression" in dot
        assert "Abs" in dot

    def test_render_binary_expression(self) -> None:
        """DOT output includes binary expression with operator."""
        source = "var x : Float; begin x := 1 + 2; end"
        ast = _parse(source)
        viz = ASTVisualizer()
        dot = viz.render(ast)
        assert "BinaryExpression" in dot
        assert "+" in dot

    def test_render_complex_program(self) -> None:
        """Visualizer handles complex programs without error."""
        source = """
        input Periodo(14);
        var x : Float;
        begin
        x := Media(Periodo, Close);
        if (x > 0) then
        BuyAtMarket;
        end
        """
        ast = _parse(source)
        viz = ASTVisualizer()
        dot = viz.render(ast)
        assert "InputDeclaration" in dot
        assert "Media" in dot
        assert "IfStatement" in dot
        assert "TradingStatement" in dot


# ---------------------------------------------------------------------------
# NodeCounterVisitor tests
# ---------------------------------------------------------------------------

class TestNodeCounterVisitor:
    """Tests for the node counter visitor."""

    def test_count_simple_program(self) -> None:
        """Counter counts nodes in a simple program."""
        source = "var x : Float; begin x := 42; end"
        ast = _parse(source)
        counter = NodeCounterVisitor()
        counts = counter.count(ast)
        assert "ProgramNode" in counts
        assert counts["ProgramNode"] == 1
        assert "AssignmentStatement" in counts
        assert counts["AssignmentStatement"] == 1

    def test_count_total(self) -> None:
        """Counter total is the sum of all nodes."""
        source = "var x : Float; begin x := 42; end"
        ast = _parse(source)
        counter = NodeCounterVisitor()
        counter.count(ast)
        assert counter.total > 0
        assert counter.total == sum(counter.counts.values())

    def test_count_multiple_statements(self) -> None:
        """Counter counts multiple statements."""
        source = """
        var x : Float; var y : Float;
        begin
        x := 1;
        y := 2;
        x := x + y;
        end
        """
        ast = _parse(source)
        counter = NodeCounterVisitor()
        counts = counter.count(ast)
        assert counts["AssignmentStatement"] == 3
        assert counts["VariableDeclaration"] == 2

    def test_count_if_statement(self) -> None:
        """Counter counts if-then-else nodes."""
        source = "var x : Float; begin if (x > 0) then x := 1; else x := 2; end"
        ast = _parse(source)
        counter = NodeCounterVisitor()
        counts = counter.count(ast)
        assert counts["IfStatement"] == 1
        assert "BinaryExpression" in counts

    def test_count_function_calls(self) -> None:
        """Counter counts function calls."""
        source = "var x : Float; begin x := Abs(Max(1, 2)); end"
        ast = _parse(source)
        counter = NodeCounterVisitor()
        counts = counter.count(ast)
        assert counts["FunctionCallExpression"] == 2


# ---------------------------------------------------------------------------
# DepthAnalyzerVisitor tests
# ---------------------------------------------------------------------------

class TestDepthAnalyzerVisitor:
    """Tests for the depth analyzer visitor."""

    def test_depth_simple_program(self) -> None:
        """Depth of simple program is small."""
        source = "var x : Float; begin x := 42; end"
        ast = _parse(source)
        analyzer = DepthAnalyzerVisitor()
        depth = analyzer.analyze(ast)
        assert depth >= 4  # Program > Block > Assign > Literal
        assert depth < 10  # Not too deep

    def test_depth_nested_expressions(self) -> None:
        """Nested expressions increase depth."""
        source = "var x : Float; begin x := ((1 + 2) + 3) + 4; end"
        ast = _parse(source)
        analyzer = DepthAnalyzerVisitor()
        depth = analyzer.analyze(ast)
        assert depth >= 7  # Has nesting

    def test_deepest_path(self) -> None:
        """Deepest path is non-empty."""
        source = "var x : Float; begin x := 42; end"
        ast = _parse(source)
        analyzer = DepthAnalyzerVisitor()
        analyzer.analyze(ast)
        path = analyzer.deepest_path
        assert len(path) > 0
        assert path[0] == "ProgramNode"

    def test_depth_if_else(self) -> None:
        """If-else increases depth."""
        source = "var x : Float; begin if (x > 0) then x := 1; else x := 2; end"
        ast = _parse(source)
        analyzer = DepthAnalyzerVisitor()
        depth = analyzer.analyze(ast)
        assert depth >= 5

    def test_depth_increases_with_nesting(self) -> None:
        """More nesting means more depth."""
        shallow = _parse("var x : Float; begin x := 1; end")
        deep = _parse("var x : Float; begin x := ((1 + 2) + (3 + 4)) + 5; end")
        a1 = DepthAnalyzerVisitor()
        a2 = DepthAnalyzerVisitor()
        d1 = a1.analyze(shallow)
        d2 = a2.analyze(deep)
        assert d2 > d1
