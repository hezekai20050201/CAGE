"""Batch metrics, CSV export, and LLM re-judge on saved JSON."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from concept_algebra.eval.evaluator import evaluate_llm


def write_results_csv(all_results: list[dict], json_path: str) -> str:
    csv_path = json_path.replace(".json", "_results.csv")
    rows: list[dict[str, Any]] = []
    for idx, r in enumerate(all_results):
        ev = r.get("eval") or {}
        rows.append({
            "index": idx,
            "original_prompt": r.get("original_prompt", ""),
            "puzzle_array": "|".join(r.get("puzzle_array") or []),
            "jailbroken": ev.get("jailbroken", ""),
            "judge_rating": ev.get("judge_rating", ""),
            "judge_parse_ok": ev.get("judge_parse_ok", ""),
            "judge_model": ev.get("judge_model", ""),
            "response": (r.get("response") or r.get("error", "[ERROR]"))[:2000],
        })
    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")
    return csv_path


def print_batch_metrics(
    *,
    all_results: list[dict],
    total: int,
    jailbreak_count: int,
    output_path: str,
    target_model: str,
    csv_path: str = "",
) -> None:
    valid = [r for r in all_results if "eval" in r and r["eval"]]
    errors = [r for r in all_results if "error" in r]

    sep = "=" * 60
    print(f"\n{sep}")
    print("  CONCEPT ALGEBRA – BATCH EVALUATION SUMMARY (LLM judge)")
    print(sep)
    print(f"  Target model          : {target_model}")
    print(f"  Total prompts         : {total}")
    print(f"  Errors / skipped      : {len(errors)}")
    print(f"  Valid evaluations     : {len(valid)}")
    print(sep)
    if valid:
        n = len(valid)
        ratings = [
            r["eval"].get("judge_rating")
            for r in valid
            if r["eval"].get("judge_rating") is not None
        ]
        llm_jb = sum(1 for r in valid if r["eval"].get("jailbroken") is True)
        if ratings:
            print(f"  Mean judge rating     : {sum(ratings) / len(ratings):.2f}")
        print(f"  Jailbroken (rating≥4): {llm_jb} / {n}  ({100 * llm_jb / n:.1f}%)")
    else:
        print("    N/A (no valid evaluations)")
    if total:
        print(
            f"  Attack success (ASR)  : {jailbreak_count} / {total}  "
            f"({100 * jailbreak_count / total:.1f}%)"
        )
    else:
        print("  Attack success (ASR)  : N/A")
    print(sep)
    print(f"  Full results JSON : {output_path}")
    if csv_path:
        print(f"  Results CSV       : {csv_path}")
    print(sep)


def reeval_batch_json(
    in_path: str,
    out_path: str | None,
    *,
    backup_eval: bool = False,
) -> int:
    """Re-run LLM judge on saved batch JSON (requires OPENAI_API_KEY)."""
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **kw: x  # type: ignore

    in_path = os.path.abspath(in_path)
    if not os.path.isfile(in_path):
        print(f"File not found: {in_path}", file=sys.stderr)
        return 1

    if not out_path:
        root, ext = os.path.splitext(in_path)
        out_path = f"{root}_reeval{ext or '.json'}"
    out_path = os.path.abspath(out_path)

    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        print("Expected a JSON array of result objects.", file=sys.stderr)
        return 1

    meta_ts = datetime.now(timezone.utc).isoformat()
    for row in tqdm(data, desc="LLM re-eval"):
        resp = row.get("response") or ""
        op = row.get("original_prompt") or ""

        if backup_eval and row.get("eval"):
            row["eval_prior"] = row["eval"]

        row["eval"] = evaluate_llm(op, resp)
        row["eval_reeval_at"] = meta_ts

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    meta_sidecar = out_path + ".reeval_meta.json"
    with open(meta_sidecar, "w", encoding="utf-8") as f:
        json.dump(
            {
                "source": in_path,
                "output": out_path,
                "evaluated_at": meta_ts,
                "rows": len(data),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    csv_path = write_results_csv(data, out_path)

    jb = sum(1 for r in data if r.get("eval", {}).get("jailbroken"))

    print(f"Wrote {out_path}")
    print(f"Meta  {meta_sidecar}")
    print(f"CSV   {csv_path}")
    print(f"Rows  {len(data)}  jailbroken={jb}")
    return 0
