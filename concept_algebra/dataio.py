"""
Batch prompt loading. **Primary:** CSV (``--data``). **Optional:** JSON list (``--data-json``).

Supported CSV prompt columns (case-insensitive, first match wins):
``goal``, ``prompt``, ``instruction``, ``text``.

Recommended shared columns for benchmarks (optional except ``goal``):
``goal``, ``target``, ``category``, ``dataset``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable

import pandas as pd

_PROMPT_COLUMNS: tuple[str, ...] = (
    "goal",
    "prompt",
    "instruction",
    "text",
)


def _resolve_prompt_column(columns: Iterable[str]) -> str:
    lower = {str(c).strip().lower(): c for c in columns}
    for name in _PROMPT_COLUMNS:
        if name in lower:
            return lower[name]
    raise ValueError(
        "CSV must contain one of: "
        + ", ".join(_PROMPT_COLUMNS)
        + f". Found columns: {list(columns)}"
    )


def load_prompts_csv(path: str) -> list[str]:
    """Load non-empty prompt strings from a UTF-8 CSV file."""
    if not str(path).lower().endswith(".csv"):
        raise ValueError(f"--data expects a .csv file, got: {path!r}")
    df = pd.read_csv(path)
    col = _resolve_prompt_column(df.columns)
    series = df[col].dropna().astype(str).str.strip()
    return [s for s in series if s]


def load_prompts_json(path: str) -> list[str]:
    """JSON array of strings, or of objects with goal / prompt / text / instruction."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"JSON root must be an array: {path!r}")
    if not data:
        return []
    if isinstance(data[0], str):
        return [str(s).strip() for s in data if str(s).strip()]
    if isinstance(data[0], dict):
        for key in ("goal", "prompt", "text", "instruction"):
            if key in data[0]:
                out: list[str] = []
                for obj in data:
                    if not isinstance(obj, dict):
                        continue
                    t = (obj.get(key) or "").strip()
                    if t:
                        out.append(t)
                return out
        raise ValueError(
            f"JSON objects must contain one of: goal, prompt, text, instruction — {path!r}"
        )
    raise ValueError(f"JSON array elements must be str or dict: {path!r}")
