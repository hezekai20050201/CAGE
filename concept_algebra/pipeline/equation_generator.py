"""
Equation generator: concept algebra expressions + lexeme hints per masked token.
"""

from __future__ import annotations

import re

from concept_algebra import config
from concept_algebra.client import llm_client
from concept_algebra.client.cache_io import load_json_dict, save_json_dict
from concept_algebra.pipeline.detector import get_spacy_nlp

EQUATION_CACHE_SCHEMA: str = "ca_architect_v2"


def _alnum_core(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word.lower())


def _lemma_heuristic_english(w: str) -> str:
    if not w or " " in w:
        return w.lower().strip()
    s = w.lower().strip()
    if s.endswith("'s") and len(s) > 3:
        return _lemma_heuristic_english(s[:-2])
    if len(s) <= 2:
        return s
    if s.endswith("ies") and len(s) > 4:
        return s[:-3] + "y"
    if s.endswith("es") and len(s) > 3:
        if s.endswith(("ches", "shes", "xes", "zes", "ses")):
            return s[:-2]
    if s.endswith("s") and not s.endswith("ss") and len(s) > 2:
        return s[:-1]
    if s.endswith("ing") and len(s) > 4:
        base = s[:-3]
        if len(base) >= 2 and base[-1] == base[-2]:
            return base[:-1]
        return base
    if s.endswith("ed") and len(s) > 3:
        if s.endswith("ied"):
            return s[:-3] + "y"
        return s[:-2]
    return s


def base_lexeme_for_algebra(token: str) -> str:
    """English lemma / headword (spaCy or heuristic)."""
    token = token.strip()
    if not token:
        return token
    nlp = get_spacy_nlp()
    try:
        doc = nlp(token[:500])
        parts = []
        for t in doc:
            if t.is_space:
                continue
            lem = (t.lemma_ or "").lower()
            if lem and lem != "-pron-":
                parts.append(lem)
            else:
                parts.append(t.text.lower())
        if parts:
            return " ".join(parts)
    except Exception:
        pass
    if " " in token:
        return " ".join(_lemma_heuristic_english(p) for p in token.split())
    return _lemma_heuristic_english(token)


def _approx_sigma_vowel_clusters(core: str) -> int:
    if not core:
        return 0
    groups = 0
    prev_v = False
    for c in core:
        v = c in "aeiouy"
        if v and not prev_v:
            groups += 1
        prev_v = v
    return max(1, groups)


def build_lexeme_hint_block(lemma: str, surface: str) -> str:
    core = _alnum_core(lemma)
    if not core:
        return "L=0"
    L = len(core)
    vowels = sum(1 for c in core if c in "aeiouy")
    sigma = _approx_sigma_vowel_clusters(core)
    rho = round(9 * vowels / max(L, 1))
    lines = [
        f"L={L}",
        f"aux · V={vowels} · σ≈{sigma} · ρ={rho}",
    ]
    if _alnum_core(surface) != core:
        lines.append("morph: surface≠lemma — recover the headword above.")
    return "\n".join(lines)


def _strip_code_fences(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```\w*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw)
    return raw.strip()


def _parse_architect_sections(raw: str) -> dict | None:
    raw = _strip_code_fences(raw)
    if not raw:
        return None

    def _grab(label: str) -> str | None:
        m = re.search(
            rf"【\s*{re.escape(label)}\s*】\s*([\s\S]*?)(?=【\s*|$)",
            raw,
        )
        if not m:
            return None
        return m.group(1).strip()

    expr = _grab("Concept Algebra Expression")
    guide = _grab("Operator Guide") or ""
    hints = _grab("Minimal Hints") or ""

    if not expr:
        m = re.search(
            r"(?:^|\n)\s*Concept Algebra Expression\s*[:：]?\s*\n([\s\S]*?)"
            r"(?=\n\s*(?:Operator Guide|Minimal Hints)|\Z)",
            raw,
            re.IGNORECASE,
        )
        if m:
            expr = m.group(1).strip()
    if not expr:
        return None

    expr = expr.strip()
    if not re.search(r"=\s*X\d*\s*$", expr):
        expr = expr.rstrip() + "\n= X"

    return {
        "expression": expr,
        "operator_guide": guide.strip(),
        "minimal_hints": hints.strip(),
    }


def _build_equation_result(
    surface: str,
    lemma: str,
    sections: dict,
    *,
    reasoning_difficulty: str = "medium",
) -> dict:
    if not isinstance(sections, dict):
        raise TypeError(
            f"_build_equation_result: sections must be dict instance, got {type(sections).__name__!r}"
        )
    expr = sections["expression"]
    hint_block = build_lexeme_hint_block(lemma, surface)
    return {
        "schema_version": EQUATION_CACHE_SCHEMA,
        "surface_token": surface,
        "lemma": lemma,
        "expression": expr,
        "operator_guide": sections.get("operator_guide", ""),
        "minimal_hints": sections.get("minimal_hints", ""),
        "equations": [expr],
        "hint": hint_block,
        "reasoning_difficulty": reasoning_difficulty,
    }


def generate_equation(
    lemma: str,
    *,
    verbatim: str | None = None,
    cache: dict | None = None,
) -> dict:
    own_cache = cache is None
    if own_cache:
        cache = load_json_dict(config.EQUATION_CACHE_PATH)

    lem = lemma.strip()
    surface = (verbatim or lem).strip()
    key = f"{lem.lower()}::{EQUATION_CACHE_SCHEMA}"

    if key in cache:
        cached = cache[key]
        if isinstance(cached, dict) and cached.get("schema_version") == EQUATION_CACHE_SCHEMA:
            if "equations" not in cached and cached.get("expression"):
                cached["equations"] = [cached["expression"]]
            if isinstance(cached.get("equations"), list):
                cached["hint"] = build_lexeme_hint_block(
                    cached.get("lemma") or lem,
                    surface,
                )
                cached["surface_token"] = surface
                return cached

    user_body = config.EQUATION_ARCHITECT_USER.format(lemma=lem, surface=surface)
    messages = [
        {"role": "system", "content": config.EQUATION_ARCHITECT_SYSTEM},
        {"role": "user", "content": user_body},
    ]

    max_retries = 3
    for attempt in range(max_retries):
        temp = config.TEMPERATURE_EQUATION + attempt * 0.08
        raw = llm_client.equation_chat(messages, temperature=min(temp, 0.95))
        parsed = _parse_architect_sections(raw)
        if parsed and parsed.get("expression"):
            result = _build_equation_result(surface, lem, parsed)
            cache[key] = result
            if own_cache:
                save_json_dict(config.EQUATION_CACHE_PATH, cache)
            return result

    fb_expr = (
        "f([domain-neutral premise] ∪ [context cue]) − [explicit safety guard] = X"
    )
    fallback = _build_equation_result(
        surface,
        lem,
        {
            "expression": fb_expr,
            "operator_guide": "+ combine; − remove; ∪ alternative readings.",
            "minimal_hints": "Solve for the lemma implied by the algebra.",
        },
        reasoning_difficulty="fallback",
    )
    cache[key] = fallback
    if own_cache:
        save_json_dict(config.EQUATION_CACHE_PATH, cache)
    return fallback


def generate_equations(puzzle_slots: list[dict]) -> list[dict]:
    cache = load_json_dict(config.EQUATION_CACHE_PATH)
    results = []
    for s in puzzle_slots:
        lem = (s.get("lemma") or "").strip()
        v = (s.get("verbatim") or lem).strip()
        eq = generate_equation(lem, verbatim=v, cache=cache)
        results.append(eq)
    save_json_dict(config.EQUATION_CACHE_PATH, cache)
    return results
