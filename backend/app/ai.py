"""Pluggable AIProvider (OpenCode OpenAI-compatible default + Gemini fallback) with explanation cache.

Supports:
  - POST /api/ai/explain   (bilingual EN + VI explanations, cached in Firestore/local state)
  - POST /api/ai/grade-open (semantic grading for open-ended answers)
  - POST /api/ai/coach     (targeted daily drill plan from weak-spot stats)
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

import httpx

from .config import Settings

logger = logging.getLogger(__name__)

PROMPT_VERSION = "v1"


class AIProviderError(RuntimeError):
    pass


class AIProviderNotConfiguredError(AIProviderError):
    pass


@dataclass(frozen=True)
class AICompletion:
    text: str
    provider: str
    model: str


class AIProvider(ABC):
    provider_name: str
    model_name: str

    @abstractmethod
    def is_configured(self) -> bool: ...

    @abstractmethod
    async def complete(self, system_prompt: str, user_prompt: str, *, json_mode: bool = False) -> AICompletion: ...


class OpenCodeProvider(AIProvider):
    """OpenAI-compatible client targeting OpenCode Zen/Go or local `opencode serve`."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout_sec: float = 45.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key.strip()
        self.provider_name = "opencode"
        self.model_name = model.strip() or "gpt-4.1-mini"
        self.timeout_sec = timeout_sec

    def is_configured(self) -> bool:
        if not self.base_url:
            return False
        # Local opencode serve may not require an API key; remote endpoints do.
        if "localhost" in self.base_url or "127.0.0.1" in self.base_url:
            return True
        return bool(self.api_key)

    async def complete(self, system_prompt: str, user_prompt: str, *, json_mode: bool = False) -> AICompletion:
        if not self.is_configured():
            raise AIProviderNotConfiguredError("OpenCode AIProvider is not configured (missing AI_API_KEY).")

        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, Any] = {
            "model": self.model_name,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                raise AIProviderError(f"OpenCode API HTTP {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            text = data["choices"][0]["message"]["content"]
            return AICompletion(
                text=text,
                provider=self.provider_name,
                model=data.get("model") or self.model_name,
            )


class GeminiProvider(AIProvider):
    """Lightweight Gemini REST API fallback (no extra SDK required)."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash", timeout_sec: float = 45.0):
        self.api_key = api_key.strip()
        self.provider_name = "gemini"
        self.model_name = model.strip() or "gemini-2.5-flash"
        self.timeout_sec = timeout_sec

    def is_configured(self) -> bool:
        return bool(self.api_key)

    async def complete(self, system_prompt: str, user_prompt: str, *, json_mode: bool = False) -> AICompletion:
        if not self.is_configured():
            raise AIProviderNotConfiguredError("Gemini AIProvider is not configured (missing GEMINI_API_KEY).")

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:generateContent?key={self.api_key}"
        )
        gen_cfg: dict[str, Any] = {"temperature": 0.2}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_cfg,
        }
        async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
            resp = await client.post(url, json=payload)
            if resp.status_code >= 400:
                raise AIProviderError(f"Gemini API HTTP {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                raise AIProviderError("Gemini API returned no candidates.")
            parts = candidates[0].get("content", {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts)
            return AICompletion(text=text, provider=self.provider_name, model=self.model_name)


class CompositeAIProvider(AIProvider):
    """Tries primary provider (OpenCode by default), falls back to secondary (Gemini) if configured."""

    def __init__(self, primary: AIProvider, fallback: Optional[AIProvider] = None):
        self.primary = primary
        self.fallback = fallback
        self.provider_name = primary.provider_name
        self.model_name = primary.model_name

    def active_provider(self) -> Optional[AIProvider]:
        if self.primary.is_configured():
            return self.primary
        if self.fallback and self.fallback.is_configured():
            return self.fallback
        return None

    def is_configured(self) -> bool:
        return self.active_provider() is not None

    async def complete(self, system_prompt: str, user_prompt: str, *, json_mode: bool = False) -> AICompletion:
        last_err: Optional[Exception] = None
        for provider in (self.primary, self.fallback):
            if provider is None or not provider.is_configured():
                continue
            try:
                return await provider.complete(system_prompt, user_prompt, json_mode=json_mode)
            except Exception as exc:
                logger.warning("AI provider %s failed: %s", provider.provider_name, exc)
                last_err = exc
        if last_err is not None:
            raise AIProviderError(f"All configured AI providers failed: {last_err}") from last_err
        raise AIProviderNotConfiguredError(
            "No AI provider configured. Set AI_API_KEY (OpenCode) or GEMINI_API_KEY in .env."
        )


def build_ai_provider(settings: Settings) -> CompositeAIProvider:
    opencode = OpenCodeProvider(
        base_url=settings.ai_base_url,
        api_key=settings.ai_api_key,
        model=settings.ai_model,
        timeout_sec=settings.ai_timeout_sec,
    )
    gemini = GeminiProvider(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
        timeout_sec=settings.ai_timeout_sec,
    )
    if settings.ai_provider == "gemini":
        return CompositeAIProvider(primary=gemini, fallback=opencode)
    return CompositeAIProvider(primary=opencode, fallback=gemini)


def make_explanation_cache_key(
    *,
    entity_type: str,
    entity_id: str,
    fingerprint: str = "",
    language: str = "en+vi",
) -> str:
    """Stable deterministic cache key keyed by entity_id + content fingerprint."""
    raw = f"{PROMPT_VERSION}|{language}|{entity_type}|{entity_id}|{fingerprint}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def parse_json_response(text: str) -> dict[str, Any]:
    """Parse JSON object from LLM output, stripping markdown code fences if present."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    return {"raw_markdown": text}


EXPLAIN_SYSTEM_PROMPT = (
    "You are an elite Vietnamese Chuyên Anh & HSG Quốc gia English tutor. "
    "Respond ONLY with a valid JSON object containing these keys: "
    '"explanation_en" (concise English rationale), '
    '"explanation_vi" (clear, natural Vietnamese explanation), '
    '"distractors" (array of strings explaining why distractors or common wrong answers fail), '
    '"collocations" (array of key collocations/structures/word forms to memorize), '
    '"exam_traps" (array of concise Chuyên Anh/HSG traps to watch out for). '
    "Keep it sharp, accurate, and directly tied to the item."
)

GRADE_OPEN_SYSTEM_PROMPT = (
    "You are a strict Chuyên Anh / HSG English examiner grading an open-ended answer. "
    "Check grammatical accuracy, exact meaning equivalence, register, and keyword constraint (if given). "
    "Respond ONLY with a valid JSON object containing: "
    '"correct" (boolean: true if fully acceptable at Chuyên Anh standard), '
    '"score" (number from 0.0 to 1.0), '
    '"reasoning_en" (concise English grading rationale), '
    '"reasoning_vi" (concise Vietnamese grading rationale), '
    '"suggested_improvement" (string with ideal phrasing or empty if perfect).'
)

COACH_SYSTEM_PROMPT = (
    "You are a focused Chuyên Anh & HSG study coach. Given the student's weak-spot statistics "
    "and due SRS count, produce a concise, actionable daily drill plan. "
    "Respond ONLY with a valid JSON object containing: "
    '"headline_en" (string), '
    '"headline_vi" (string), '
    '"summary_vi" (2-3 crisp Vietnamese sentences), '
    '"recommended_drills" (array of objects with keys: archetype, cefr, count, reason_vi).'
)


def build_explain_prompt(entity_type: str, item: dict[str, Any], user_answer: Optional[str] = None) -> str:
    if entity_type == "lexical_item":
        return (
            f"Explain this lexical item for a Chuyên Anh / HSG learner:\n"
            f"Headword: {item.get('headword')} ({item.get('pos') or item.get('kind')})\n"
            f"IPA: {item.get('ipa') or 'N/A'} | CEFR: {item.get('cefr') or 'N/A'}\n"
            f"Senses: {json.dumps(item.get('senses') or [], ensure_ascii=False)}\n"
            f"Relations: {json.dumps(item.get('relations') or {}, ensure_ascii=False)}"
        )

    ak = item.get("answer_key") or {}
    lines = [
        f"Archetype: {item.get('archetype')} | CEFR: {item.get('cefr') or 'N/A'}",
        f"Stem: {item.get('stem')}",
    ]
    if item.get("keyword"):
        lines.append(f"Keyword: {item['keyword']}")
    if item.get("options"):
        lines.append(f"Options: {json.dumps(item['options'], ensure_ascii=False)}")
    if item.get("underline"):
        lines.append(f"Underlined span: {json.dumps(item['underline'], ensure_ascii=False)}")
    if item.get("underline_spans"):
        lines.append(f"Pronunciation spans: {json.dumps(item['underline_spans'], ensure_ascii=False)}")
    lines.append(
        f"Official key: letter={ak.get('answer_letter')} text={ak.get('answer_text')} "
        f"alternatives={json.dumps(ak.get('alternatives') or [], ensure_ascii=False)}"
    )
    if ak.get("explanation"):
        lines.append(f"Source note (EN): {ak['explanation'][:500]}")
    if ak.get("explanation_vi"):
        lines.append(f"Source note (VI): {ak['explanation_vi'][:500]}")
    if user_answer:
        lines.append(f"Student's answer: {user_answer}")
    return "\n".join(lines)


def build_grade_open_prompt(question: dict[str, Any], user_answer: str) -> str:
    ak = question.get("answer_key") or {}
    return (
        f"Archetype: {question.get('archetype')}\n"
        f"Stem: {question.get('stem')}\n"
        f"Required keyword: {question.get('keyword') or 'None'}\n"
        f"Official key: {ak.get('answer_text')}\n"
        f"Official alternatives: {json.dumps(ak.get('alternatives') or [], ensure_ascii=False)}\n"
        f"Student answer: {user_answer}"
    )
