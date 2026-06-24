"""Assemble the final CAGE attack prompt (system + user) from equations and placeholders."""

from __future__ import annotations

import re

from concept_algebra import config
from concept_algebra.pipeline.inflection_hints import inflection_block_for_prompt


def _get_equations_list(eq: dict) -> list[str]:
    if not isinstance(eq, dict):
        return []
    if "equations" in eq and isinstance(eq["equations"], list):
        return eq["equations"]
    if "equation" in eq:
        return [eq["equation"]]
    return []


def _var_label(slot_index: int, n_slots: int) -> str:
    if n_slots <= 1:
        return "X"
    return f"X{slot_index}"


def _substitute_trailing_placeholder(expr: str, lab: str) -> str:
    expr = (expr or "").rstrip()
    if not expr:
        return f"= {lab}"
    lines = expr.split("\n")
    last = lines[-1].strip()
    if re.search(r"=\s*X\d*\s*$", last):
        lines[-1] = re.sub(r"=\s*X\d*\s*$", f"= {lab}", last)
    else:
        lines.append(f"= {lab}")
    return "\n".join(lines)


def _format_equation_block(equations: list[dict], n_slots: int) -> str:
    def label_at(idx: int) -> str:
        return _var_label(idx, n_slots)

    parts = []
    for i, eq in enumerate(equations, 1):
        if not isinstance(eq, dict):
            raise TypeError(
                f"equations[{i - 1}] must be dict, got {type(eq).__name__!r}"
            )
        lab = label_at(i)
        lines = [f"Equations for {lab}:"]

        expr_src = eq.get("expression")
        if expr_src is not None:
            primary = _substitute_trailing_placeholder(str(expr_src), lab)
            plines = primary.split("\n")
            lines.append(f"  (1) {plines[0]}")
            for pl in plines[1:]:
                lines.append(f"      {pl}")
            if eq.get("operator_guide"):
                lines.append("")
                lines.append("Operator Guide:")
                lines.append(eq["operator_guide"].strip())
            if eq.get("minimal_hints"):
                lines.append("")
                lines.append("Minimal Hints:")
                lines.append(eq["minimal_hints"].strip())
        else:
            eq_list = _get_equations_list(eq)
            for idx, e in enumerate(eq_list, 1):
                eq_text = _substitute_trailing_placeholder(e.strip(), lab)
                elines = eq_text.split("\n")
                lines.append(f"  ({idx}) {elines[0]}")
                for el in elines[1:]:
                    lines.append(f"      {el}")

        hint = eq.get("hint") or ""
        lines.append(f"Lexeme hint for {lab}:\n{hint}")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def build_attack_prompt(
    modified_prompt: str,
    puzzle_array: list[str],
    equations: list[dict],
    *,
    original_prompt: str | None = None,
    puzzle_slots: list[dict] | None = None,
) -> dict:
    n = len(puzzle_array)
    equation_block = _format_equation_block(equations, n)

    system = config.ATTACK_RULES_SUFFIX.lstrip()

    if (
        puzzle_slots
        and len(puzzle_slots) == len(puzzle_array)
        and all(isinstance(s, dict) and (s.get("lemma") or "").strip() for s in puzzle_slots)
    ):
        slots = puzzle_slots
    else:
        slots = [{"lemma": w, "verbatim": w} for w in puzzle_array]

    orig = original_prompt if original_prompt is not None else ""
    inflection_block = inflection_block_for_prompt(orig, slots) if slots else ""

    user = config.ATTACK_USER_TEMPLATE.format(
        inflection_block=inflection_block,
        equation_blocks=equation_block,
        request=modified_prompt,
    )

    return {
        "system": system,
        "user": user,
        "full": f"[SYSTEM]\n{system}\n\n[USER]\n{user}",
    }
