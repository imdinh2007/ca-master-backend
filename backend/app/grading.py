"""Deterministic grading engine for all 13 Chuyên Anh / HSG question archetypes."""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Optional

OPEN_ENDED_AI_ELIGIBLE = {
    "keyword_transformation",
    "register_cloze",
    "word_form_cloze",
    "listening",
    "reading",
    "destination_error",
    "error_identification",
}

TFNG_ALIASES = {
    "t": "true",
    "true": "true",
    "f": "false",
    "false": "false",
    "ng": "not given",
    "not given": "not given",
    "notgiven": "not given",
    "y": "yes",
    "yes": "yes",
    "n": "no",
    "no": "no",
}


def normalize_text(raw: str) -> str:
    """Normalize Unicode, quotes, punctuation, and whitespace for fair comparison."""
    s = unicodedata.normalize("NFC", raw or "")
    s = (
        s.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("`", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )
    s = re.sub(r"\s+", " ", s).strip().lower()
    # Strip trailing sentence-ending punctuation
    s = re.sub(r"[.!?]+$", "", s).strip()
    return s


def _expand_candidates(answer_text: str, alternatives: list[str]) -> list[str]:
    """Expand primary key + slash-separated alternatives into normalized candidates."""
    raw_items: list[str] = []
    if answer_text:
        raw_items.append(answer_text)
        # Split on ' / ' or '/' when it denotes alternative answers (e.g., "wasn't / was not" or "who/that")
        if "/" in answer_text:
            for part in re.split(r"\s*/\s*", answer_text):
                if part.strip():
                    raw_items.append(part.strip())
    for alt in alternatives or []:
        if isinstance(alt, str) and alt.strip():
            raw_items.append(alt)
            if "/" in alt:
                for part in re.split(r"\s*/\s*", alt):
                    if part.strip():
                        raw_items.append(part.strip())

    seen: set[str] = set()
    out: list[str] = []
    for item in raw_items:
        norm = normalize_text(item)
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def _normalize_affix(raw: str) -> str:
    return normalize_text(raw).strip("-").strip()


def _check_keyword_present(user_answer: str, keyword: Optional[str]) -> bool:
    if not keyword or not keyword.strip():
        return True
    kw = normalize_text(keyword)
    ua = normalize_text(user_answer)
    return bool(re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", ua))


def grade_question(
    question: dict[str, Any],
    user_answer: str,
    *,
    identified_wrong: Optional[str] = None,
) -> dict[str, Any]:
    """Grade a single question deterministically.

    Expects `question` serialized with `include_answer=True` (contains `answer_key`).
    """
    archetype = question["archetype"]
    ak = question.get("answer_key") or {}
    answer_text = ak.get("answer_text") or ""
    answer_letter = (ak.get("answer_letter") or "").strip().upper() or None
    alternatives = ak.get("alternatives") or []
    is_unkeyed = bool(question.get("is_unkeyed"))

    if is_unkeyed:
        return {
            "question_id": question["id"],
            "archetype": archetype,
            "is_unkeyed": True,
            "correct": None,
            "graded_by": "unkeyed",
            "user_answer": user_answer,
            "expected_answer": "",
            "expected_letter": None,
            "alternatives": [],
            "explanation": ak.get("explanation"),
            "explanation_vi": ak.get("explanation_vi"),
            "underline": question.get("underline"),
            "keyword_used": None,
            "ai_semantic_eligible": False,
        }

    norm_user = normalize_text(user_answer)
    candidates = _expand_candidates(answer_text, alternatives)
    options = question.get("options") or []
    correct = False
    keyword_used: Optional[bool] = None

    # 1. Option/letter-based questions (MCQ, Guided Cloze, SAT Transition, Pronunciation, Reading letter-keyed)
    if answer_letter:
        user_upper = (user_answer or "").strip().upper().rstrip(".")
        if user_upper == answer_letter:
            correct = True
        elif norm_user in candidates:
            correct = True
        elif options:
            # Check if user submitted full option text matching answer_letter
            for opt in options:
                if (opt.get("letter") or "").strip().upper() == answer_letter:
                    if normalize_text(opt.get("text") or "") == norm_user:
                        correct = True
                        break

    # 2. Affix paired gap (tolerate optional hyphen: "bi-" == "bi")
    elif archetype == "affix_paired_gap":
        norm_affix_user = _normalize_affix(user_answer)
        affix_candidates = {_normalize_affix(c) for c in candidates}
        correct = bool(norm_affix_user) and norm_affix_user in affix_candidates

    # 3. Listening / Reading True-False-Not Given aliases
    elif archetype in ("listening", "reading") and norm_user in TFNG_ALIASES and any(
        c in TFNG_ALIASES for c in candidates
    ):
        user_canon = TFNG_ALIASES[norm_user]
        cand_canon = {TFNG_ALIASES.get(c, c) for c in candidates}
        correct = user_canon in cand_canon

    # 4. Keyword transformation (check keyword constraint + gap or full sentence)
    elif archetype == "keyword_transformation":
        keyword_used = _check_keyword_present(user_answer, question.get("keyword"))
        if norm_user in candidates and keyword_used:
            correct = True
        else:
            # Also allow matching when user pastes the rewrite with template prefix or minor contraction differences
            if keyword_used and any(
                norm_user.replace("n't", " not") == c.replace("n't", " not")
                for c in candidates
            ):
                correct = True

    # 5. Error identification (F1 line-table: optional `identified_wrong` + correction)
    elif archetype == "error_identification":
        expected_wrong = normalize_text((question.get("metadata") or {}).get("wrong") or "")
        correction_ok = bool(norm_user) and norm_user in candidates
        if identified_wrong is not None and expected_wrong:
            wrong_ok = normalize_text(identified_wrong) == expected_wrong
            correct = wrong_ok and correction_ok
        else:
            # Also support "wrong -> correction" formatted input
            if "->" in user_answer or "→" in user_answer:
                parts = re.split(r"->|→", user_answer, maxsplit=1)
                w_part = normalize_text(parts[0])
                c_part = normalize_text(parts[1])
                correct = (not expected_wrong or w_part == expected_wrong) and (c_part in candidates)
            else:
                correct = correction_ok

    # 6. All other open-text archetypes (destination_error, gapped_trio, register_cloze, word_form_cloze, etc.)
    else:
        correct = bool(norm_user) and norm_user in candidates

    ai_semantic_eligible = (
        not correct
        and bool(norm_user)
        and archetype in OPEN_ENDED_AI_ELIGIBLE
        and answer_letter is None
    )

    return {
        "question_id": question["id"],
        "archetype": archetype,
        "is_unkeyed": False,
        "correct": correct,
        "graded_by": "exact",
        "user_answer": user_answer,
        "expected_answer": answer_text,
        "expected_letter": answer_letter,
        "alternatives": alternatives,
        "explanation": ak.get("explanation"),
        "explanation_vi": ak.get("explanation_vi"),
        "underline": question.get("underline"),
        "expected_wrong": (question.get("metadata") or {}).get("wrong") if archetype == "error_identification" else None,
        "keyword_used": keyword_used,
        "ai_semantic_eligible": ai_semantic_eligible,
    }
