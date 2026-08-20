"""LLM-driven pandas Q&A: turns a natural-language question into validated,
sandboxed pandas code executed against the current DataFrame."""
import re

import pandas as pd

from agent.llm import get_llm
from agent.utils.safe_exec import UnsafeCodeError, run_pandas_code

SYSTEM_PROMPT = """You are a pandas code generator. You are given a DataFrame's \
schema and a small sample of rows (already loaded as `df`). Given a user question, \
write a short Python snippet that computes the answer using only `df`, `pd`, `np`, \
and `px` (plotly.express) - no imports, no file/network/system access. \
Assign the final answer to a variable named `result` (a scalar, string, Series, \
or DataFrame). If a chart would help, also assign a plotly figure to a variable \
named `fig`. Return ONLY the code, no explanations, no markdown fences."""


def _extract_code(text: str) -> str:
    match = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    return match.group(1).strip() if match else text.strip()


def _describe_schema(df: pd.DataFrame) -> str:
    dtypes = "\n".join(f"- {col}: {dtype}" for col, dtype in df.dtypes.items())
    sample = df.head(5).to_string()
    return f"Columns and dtypes:\n{dtypes}\n\nSample rows:\n{sample}"


def answer_question(df: pd.DataFrame, question: str) -> dict:
    llm = get_llm()
    schema_context = _describe_schema(df)
    response = llm.invoke(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{schema_context}\n\nQuestion: {question}"},
        ]
    )
    code = _extract_code(response.content)

    try:
        outcome = run_pandas_code(code, df)
    except UnsafeCodeError as exc:
        return {"code": code, "error": f"Rejected unsafe code: {exc}", "result": None, "fig": None}
    except Exception as exc:  # noqa: BLE001 - surface any execution error to the chat
        return {"code": code, "error": str(exc), "result": None, "fig": None}

    return {"code": code, "error": None, "result": outcome["result"], "fig": outcome["fig"]}
