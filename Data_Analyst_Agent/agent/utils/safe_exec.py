"""AST-validated restricted execution sandbox for LLM-generated pandas code.

Only arithmetic/assignment/expression-level code touching `df`, `pd`, `np`, `px`
is allowed. Imports, attribute access to dunders, and known-dangerous names are
rejected before anything is executed.
"""
import ast
import builtins

import numpy as np
import pandas as pd
import plotly.express as px

DISALLOWED_NODE_TYPES = (
    ast.Import,
    ast.ImportFrom,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.With,
    ast.AsyncWith,
    ast.Global,
    ast.Nonlocal,
    ast.Delete,
)

DISALLOWED_NAMES = {
    "__import__", "open", "exec", "eval", "compile", "globals", "locals",
    "vars", "input", "help", "dir", "getattr", "setattr", "delattr",
    "exit", "quit", "os", "sys", "subprocess", "shutil", "pathlib", "socket",
    "breakpoint", "memoryview",
}

ALLOWED_BUILTIN_NAMES = (
    "len", "range", "min", "max", "sum", "sorted", "list", "dict", "set",
    "tuple", "abs", "round", "enumerate", "zip", "str", "int", "float", "bool",
)
ALLOWED_BUILTINS = {name: getattr(builtins, name) for name in ALLOWED_BUILTIN_NAMES}


class UnsafeCodeError(ValueError):
    pass


def validate_code(code: str) -> ast.AST:
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise UnsafeCodeError(f"Could not parse code: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, DISALLOWED_NODE_TYPES):
            raise UnsafeCodeError(f"Disallowed construct: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id in DISALLOWED_NAMES:
            raise UnsafeCodeError(f"Disallowed name: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise UnsafeCodeError(f"Disallowed attribute access: {node.attr}")
    return tree


def run_pandas_code(code: str, df: pd.DataFrame) -> dict:
    """Executes validated code with only df/pd/np/px in scope.

    The code is expected to assign its answer to a variable named `result`
    and, optionally, a Plotly figure to a variable named `fig`.
    """
    validate_code(code)

    safe_globals = {
        "__builtins__": ALLOWED_BUILTINS,
        "pd": pd,
        "np": np,
        "px": px,
        "df": df,
    }
    local_vars: dict = {}
    exec(compile(ast.parse(code, mode="exec"), "<qna>", "exec"), safe_globals, local_vars)

    return {
        "result": local_vars.get("result"),
        "fig": local_vars.get("fig"),
    }
