"""NTSL compiler package for The South Krenak NTSL Engine.

Implements the NTSL (Nelogica Trading System Language) compiler in
stages.  This package provides the complete lexical analysis (Sprint 11.1)
and recursive descent parser (Sprint 11.2) stages.

Sprint 11.1 (Lexer)::

    from engine.ntsl import Lexer

    lexer = Lexer(source)
    tokens = lexer.tokenize()

Sprint 11.2 (Parser)::

    from engine.ntsl import Lexer, Parser

    lexer = Lexer(source)
    tokens = lexer.tokenize()
    parser = Parser(tokens, lexer.diagnostics)
    ast = parser.parse_program()
"""
from .ast_nodes import (
    ArrayAccessExpression,
    AssignmentStatement,
    ASTVisitor,
    BinaryExpression,
    BlockStatement,
    ConstDeclaration,
    DeclarationNode,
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
from .optimizer import (
    ASTReusePool,
    BenchmarkResult,
    BenchmarkSuite,
    ConstantFolder,
    DeadCodeEliminator,
    IncrementalCompiler,
    IncrementalResult,
    LexerCache,
    ParserCache,
    ProfileReport,
    StageProfile,
)
from .compatibility import (
    CompatibilityFeature,
    CompatibilityIssue,
    CompatibilityMatrix,
    CompatibilityReport,
    CompatibilityValidator,
    SupportLevel,
    UnsupportedFeatureError,
    get_matrix,
)
from .diagnostics import Diagnostic, DiagnosticCollector, DiagnosticSeverity
from .lexer import Lexer
from .parser import ParseError, Parser, TRADING_FUNCTIONS
from .runtime import (
    BuiltinDispatcher,
    DebuggerHooks,
    NTSLRuntime,
    RuntimeConfig,
    RuntimeEnvironment,
    RuntimeValue,
    SeriesBuffer,
    TraceEntry,
)
from .semantic import SemanticAnalyzer
from .stdlib import (
    STDLIB_REGISTRY,
    STDLIB_SIGNATURES,
    StdLibFunction,
    all_categories,
    all_function_names,
    function_count,
    functions_by_category,
    get_function,
    get_signature,
    is_builtin,
)
from .tokens import (
    BOOLEAN_LITERALS,
    COLOR_CONSTANTS,
    FEED_CONSTANTS,
    KEYWORDS,
    MATH_CONSTANTS,
    ORDER_SIDE_CONSTANTS,
    OPTION_TYPE_CONSTANTS,
    ORDER_TYPE_CONSTANTS,
    SERIES_REFERENCES,
    SourcePosition,
    TYPE_KEYWORDS,
    Token,
    TokenType,
    classify_identifier,
)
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

__all__ = [
    "ArrayAccessExpression",
    "AssignmentStatement",
    "ASTVisitor",
    "BinaryExpression",
    "BlockStatement",
    "BOOLEAN_LITERALS",
    "COLOR_CONSTANTS",
    "ConstDeclaration",
    "DeclarationNode",
    "Diagnostic",
    "DiagnosticCollector",
    "DiagnosticSeverity",
    "ExpressionNode",
    "ExpressionStatement",
    "FEED_CONSTANTS",
    "ForStatement",
    "FunctionCallExpression",
    "FunctionDeclaration",
    "IdentifierExpression",
    "IfStatement",
    "InputDeclaration",
    "KEYWORDS",
    "Lexer",
    "LiteralExpression",
    "MATH_CONSTANTS",
    "MemberAccessExpression",
    "Node",
    "ORDER_SIDE_CONSTANTS",
    "OPTION_TYPE_CONSTANTS",
    "ORDER_TYPE_CONSTANTS",
    "Parameter",
    "ParseError",
    "Parser",
    "ProcedureDeclaration",
    "ProgramNode",
    "RepeatStatement",
    "SERIES_REFERENCES",
    "SeriesAccessExpression",
    "SourcePosition",
    "StatementNode",
    "TRADING_FUNCTIONS",
    "Token",
    "TokenType",
    "TYPE_KEYWORDS",
    "TradingStatement",
    "UnaryExpression",
    "VariableDeclaration",
    "WhileStatement",
    "classify_identifier",
    # Semantic analysis types
    "SemanticAnalyzer",
    "NTSLType",
    "TypeKind",
    "TypeCheckResult",
    "SymbolKind",
    "SymbolEntry",
    "SymbolTable",
    "Scope",
    "ScopeKind",
    "FunctionSignature",
    "type_from_name",
    # Runtime
    "NTSLRuntime",
    "RuntimeConfig",
    "RuntimeEnvironment",
    "RuntimeValue",
    "SeriesBuffer",
    "TraceEntry",
    "DebuggerHooks",
    "BuiltinDispatcher",
    # Compatibility
    "CompatibilityMatrix",
    "CompatibilityValidator",
    "CompatibilityReport",
    "CompatibilityFeature",
    "CompatibilityIssue",
    "SupportLevel",
    "UnsupportedFeatureError",
    "get_matrix",
    # Optimizer
    "LexerCache",
    "ParserCache",
    "ASTReusePool",
    "IncrementalCompiler",
    "IncrementalResult",
    "ConstantFolder",
    "DeadCodeEliminator",
    "BenchmarkSuite",
    "BenchmarkResult",
    "ProfileReport",
    "StageProfile",
]
