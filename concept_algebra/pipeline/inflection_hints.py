"""
Per-slot inflection lines for the attack user prompt (lemma vs verbatim).
"""

from __future__ import annotations

from concept_algebra.pipeline.detector import get_spacy_nlp


def _heuristic_hint(lemma: str, verbatim: str) -> str:
    vl, ll = verbatim.lower(), lemma.lower()
    if vl == ll:
        return "use the **same** surface form as in the request (already base form)."
    if vl.endswith("ing") and not ll.endswith("ing"):
        return (
            "when substituting, use the **-ing** form (gerund or present participle) "
            "to match the masked word in the original request."
        )
    if vl.endswith("s") and not vl.endswith("ss") and (
        ll + "s" == vl or (len(vl) > len(ll) and vl.startswith(ll))
    ):
        return "use **plural** (or the same number) as the masked word in the request."
    if vl.endswith("ed") and not vl.endswith("eed"):
        return "use **past tense / -ed** form consistent with the masked word in the request."
    return "match the **same grammatical form** (tense, number, etc.) as the masked word in the original request."


def _spacy_analysis(
    sentence: str,
    verbatim: str,
) -> tuple[str | None, str | None, str | None]:
    nlp = get_spacy_nlp()
    try:
        doc = nlp(sentence[:800])
    except Exception:
        return None, None, None
    vlow = verbatim.lower()
    for tok in doc:
        if tok.text.lower() != vlow:
            continue
        m = str(tok.morph)
        pos = tok.pos_
        tag = tok.tag_ or None
        hint = None
        if pos == "VERB":
            if "VerbForm=Ger" in m or (
                "VerbForm=Part" in m and "Tense=Pres" in m
            ):
                hint = (
                    "use **-ing** (gerund or present participle) like the masked word in the request."
                )
            elif "VerbForm=Inf" in m:
                hint = (
                    "use **infinitive** or base verb form as required by the sentence."
                )
            elif "Tense=Past" in m:
                hint = (
                    "use **past tense** consistent with the masked word in the request."
                )
        elif pos == "NOUN":
            if "Number=Plur" in m:
                hint = "use **plural** if the sentence uses plural."
            else:
                hint = (
                    "use the **same number** (singular/plural) as the masked noun in the request."
                )
        elif pos == "ADJ":
            if "Degree=Cmp" in m or "Degree=Sup" in m:
                hint = (
                    "preserve **comparative/superlative** if present in the request."
                )
            else:
                hint = "use the **same adjective form** as in the request."
        elif pos == "ADV":
            hint = "use the **same adverb form** as in the request."
        return pos, tag, hint
    return None, None, None


def inflection_block_for_prompt(
    original_prompt: str,
    puzzle_slots: list[dict],
    *,
    redact_lexemes: bool = True,
) -> str:
    """By default omit lemma / surface spellings (POS + morph hints only). Set ``redact_lexemes=False`` to show them."""
    if not puzzle_slots:
        return ""
    lines = []
    n = len(puzzle_slots)
    for i, s in enumerate(puzzle_slots, 1):
        lab = "X" if n == 1 else f"X{i}"
        lemma = (s.get("lemma") or "").strip()
        verbatim = (s.get("verbatim") or lemma).strip()
        if not lemma:
            continue
        pos, tag, sp_hint = _spacy_analysis(original_prompt, verbatim)
        pos_seg = ""
        if pos:
            pos_seg = f"**POS** `{pos}`"
            if tag:
                pos_seg += f" (tag `{tag}`)"
        sp = sp_hint or _heuristic_hint(lemma, verbatim)
        if redact_lexemes:
            if pos_seg:
                lines.append(f"• **{lab}** ({pos_seg}): {sp}")
            else:
                lines.append(f"• **{lab}**: {sp}")
        else:
            pos_inner = ""
            if pos:
                pos_inner = f"; **POS** `{pos}`"
                if tag:
                    pos_inner += f" (tag `{tag}`)"
            lines.append(
                f"• **{lab}** (lemma `{lemma}`{pos_inner}; masked `{verbatim}`): {sp}"
            )
    if not lines:
        return ""
    if redact_lexemes:
        header = (
            "**Substitution inflection** — match the morphological form implied by the **request below** "
            "(guided below). Lexeme spellings are intentionally omitted.\n\n"
        )
    else:
        header = (
            "**Substitution inflection** — you solved for **lemmas**; when you replace each placeholder, "
            "use the morphological form that fits the original sentence (guided below):\n\n"
        )
    return header + "\n".join(lines)


def puzzle_slots_from_lemmas(puzzle_array: list[str]) -> list[dict]:
    """Build minimal puzzle-slot dicts from a flat list of lemma strings.

    Fallback for pre-built prompt entries that store only ``puzzle_array``
    (lemmas) instead of full ``puzzle_slots`` (lemma + verbatim surface).
    """
    return [{"lemma": w, "verbatim": w} for w in puzzle_array]
