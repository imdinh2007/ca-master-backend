"""Pluggable AI Tutor, Semantic Grader & Weak-Spot Coach endpoints (/api/ai/*)."""
from __future__ import annotations

from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException

from ..ai import (
    AIProviderError,
    AIProviderNotConfiguredError,
    COACH_SYSTEM_PROMPT,
    EXPLAIN_SYSTEM_PROMPT,
    GRADE_OPEN_SYSTEM_PROMPT,
    build_explain_prompt,
    build_grade_open_prompt,
    make_explanation_cache_key,
    parse_json_response,
)
from ..deps import AppServices, get_services
from ..grading import _check_keyword_present, grade_question
from ..schemas import AICoachRequest, AIExplainRequest, AIGradeOpenRequest
from ..state_store import compute_weak_spots, utc_now_iso

router = APIRouter(prefix="/api/ai", tags=["ai"])


@router.post("/explain")
async def ai_explain(req: AIExplainRequest, svc: AppServices = Depends(get_services)):
    if req.entity_type == "lexical_item":
        item = svc.corpus.get_lexical_item(req.entity_id)
        if not item:
            raise HTTPException(status_code=404, detail=f"Lexical item not found: {req.entity_id}")
        fingerprint = item.get("headword_norm") or item["id"]
    else:
        item = svc.corpus.get_question(req.entity_id, include_answer=True)
        if not item:
            raise HTTPException(status_code=404, detail=f"Question not found: {req.entity_id}")
        fingerprint = item.get("fingerprint") or item["id"]

    cache_key = make_explanation_cache_key(
        entity_type=req.entity_type,
        entity_id=req.entity_id,
        fingerprint=fingerprint,
    )

    if not req.force_refresh:
        cached = svc.state.get_ai_cache(cache_key)
        if cached:
            return {
                "cached": True,
                "cache_key": cache_key,
                "entity_type": req.entity_type,
                "entity_id": req.entity_id,
                "provider": cached.get("provider"),
                "model": cached.get("model"),
                "explanation_en": cached.get("structured", {}).get("explanation_en", ""),
                "explanation_vi": cached.get("structured", {}).get("explanation_vi", ""),
                "distractors": cached.get("structured", {}).get("distractors", []),
                "collocations": cached.get("structured", {}).get("collocations", []),
                "exam_traps": cached.get("structured", {}).get("exam_traps", []),
                "raw_markdown": cached.get("content", ""),
                "created_at": cached.get("created_at"),
            }

    prompt = build_explain_prompt(req.entity_type, item, user_answer=req.user_answer)
    try:
        completion = await svc.ai.complete(EXPLAIN_SYSTEM_PROMPT, prompt, json_mode=True)
    except AIProviderNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except AIProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    structured = parse_json_response(completion.text)
    cache_entry = {
        "id": f"aicache:{cache_key[:16]}",
        "cache_key": cache_key,
        "provider": completion.provider,
        "model": completion.model,
        "language": "en+vi",
        "entity_type": req.entity_type,
        "entity_id": req.entity_id,
        "content": completion.text,
        "structured": {
            "explanation_en": structured.get("explanation_en") or "",
            "explanation_vi": structured.get("explanation_vi") or "",
            "distractors": structured.get("distractors") or [],
            "collocations": structured.get("collocations") or [],
            "exam_traps": structured.get("exam_traps") or [],
        },
        "created_at": utc_now_iso(),
    }
    svc.state.put_ai_cache(cache_entry)

    return {
        "cached": False,
        "cache_key": cache_key,
        "entity_type": req.entity_type,
        "entity_id": req.entity_id,
        "provider": completion.provider,
        "model": completion.model,
        **cache_entry["structured"],
        "raw_markdown": completion.text,
        "created_at": cache_entry["created_at"],
    }


@router.post("/grade-open")
async def ai_grade_open(req: AIGradeOpenRequest, svc: AppServices = Depends(get_services)):
    q = svc.corpus.get_question(req.question_id, include_answer=True)
    if not q:
        raise HTTPException(status_code=404, detail=f"Question not found: {req.question_id}")
    if q.get("is_unkeyed"):
        raise HTTPException(status_code=422, detail="Question has no official answer key.")

    # Fast path: exact match skips AI call altogether!
    det = grade_question(q, req.user_answer)
    if det["correct"] is True:
        return {
            "question_id": q["id"],
            "correct": True,
            "score": 1.0,
            "graded_by": "exact",
            "ai_called": False,
            "keyword_used": det.get("keyword_used"),
            "expected_answer": det["expected_answer"],
            "reasoning_en": "Exact match with official answer key.",
            "reasoning_vi": "Khớp chính xác với đáp án chính thức.",
            "suggested_improvement": "",
        }

    # Enforce mandatory keyword constraint deterministically for keyword transformations
    kw_ok = _check_keyword_present(req.user_answer, q.get("keyword"))
    if q["archetype"] == "keyword_transformation" and q.get("keyword") and not kw_ok:
        result = {
            "question_id": q["id"],
            "correct": False,
            "score": 0.0,
            "graded_by": "exact",
            "ai_called": False,
            "keyword_used": False,
            "expected_answer": det["expected_answer"],
            "reasoning_en": f"Missing required keyword '{q['keyword']}'.",
            "reasoning_vi": f"Thiếu từ khóa bắt buộc '{q['keyword']}'.",
            "suggested_improvement": det["expected_answer"],
        }
        return result

    prompt = build_grade_open_prompt(q, req.user_answer)
    try:
        completion = await svc.ai.complete(GRADE_OPEN_SYSTEM_PROMPT, prompt, json_mode=True)
    except AIProviderNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except AIProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    parsed = parse_json_response(completion.text)
    is_correct = bool(parsed.get("correct", False))
    raw_score = parsed.get("score")
    score = float(raw_score) if isinstance(raw_score, (int, float)) else (1.0 if is_correct else 0.0)
    score = max(0.0, min(1.0, round(score, 2)))

    if req.record_attempt:
        sub_skill = (
            (q.get("metadata") or {}).get("subtype")
            or (q.get("skill_tags")[0] if q.get("skill_tags") else None)
        )
        svc.state.append_attempt(
            {
                "question_id": q["id"],
                "exam_id": None,
                "archetype": q["archetype"],
                "sub_skill": sub_skill,
                "cefr": q.get("cefr"),
                "user_answer": req.user_answer,
                "correct": is_correct,
                "graded_by": "ai_semantic",
                "score": score,
                "feedback": parsed.get("reasoning_vi") or parsed.get("reasoning_en") or "",
            }
        )
        svc.state.record_attempt_activity(
            archetype=q["archetype"],
            sub_skill=sub_skill,
            cefr=q.get("cefr"),
            correct=is_correct,
        )

    return {
        "question_id": q["id"],
        "correct": is_correct,
        "score": score,
        "graded_by": "ai_semantic",
        "ai_called": True,
        "provider": completion.provider,
        "model": completion.model,
        "keyword_used": kw_ok if q.get("keyword") else None,
        "expected_answer": det["expected_answer"],
        "reasoning_en": parsed.get("reasoning_en") or "",
        "reasoning_vi": parsed.get("reasoning_vi") or "",
        "suggested_improvement": parsed.get("suggested_improvement") or "",
    }


@router.post("/coach")
async def ai_coach(req: AICoachRequest, svc: AppServices = Depends(get_services)):
    now = datetime.now(timezone.utc)
    stats = svc.state.get_user_stats()
    weak_spots = compute_weak_spots(stats)
    due_srs = svc.state.list_due_srs_cards(now=now, limit=200)
    due_count = len(due_srs)

    # Deterministic baseline daily plan (always available, zero latency)
    archetype_spots = [s for s in weak_spots if s["dimension"] == "archetype"]
    recommended_drills = []
    if archetype_spots:
        for spot in archetype_spots[:3]:
            recommended_drills.append(
                {
                    "archetype": spot["label"],
                    "cefr": None,
                    "count": 10 if spot["accuracy"] < 0.7 else 6,
                    "accuracy": spot["accuracy"],
                    "reason_vi": (
                        f"Độ chính xác hiện tại {round(spot['accuracy'] * 100)}% "
                        f"qua {spot['attempts']} câu — cần luyện tập trung."
                    ),
                }
            )
    else:
        # Cold-start balanced Chuyên Anh warm-up plan
        recommended_drills = [
            {
                "archetype": "mcq",
                "cefr": "C1",
                "count": 10,
                "accuracy": None,
                "reason_vi": "Khởi động nhanh với Daily MCQ để đo chuẩn ngữ pháp & collocations.",
            },
            {
                "archetype": "keyword_transformation",
                "cefr": None,
                "count": 6,
                "accuracy": None,
                "reason_vi": "Luyện viết lại câu chuẩn cấu trúc Chuyên Anh.",
            },
            {
                "archetype": "guided_cloze",
                "cefr": "C1",
                "count": 10,
                "accuracy": None,
                "reason_vi": "Một bài Guided Cloze hoàn chỉnh rèn cảm nhận ngữ cảnh.",
            },
        ]

    plan = {
        "generated_at": now.isoformat(),
        "ai_enhanced": False,
        "provider": None,
        "model": None,
        "due_srs_count": due_count,
        "current_streak": stats.get("current_streak", 0),
        "weak_spots": weak_spots[:8],
        "headline_en": "Targeted Daily Chuyên Anh Session",
        "headline_vi": "Kế hoạch luyện tập Chuyên Anh hôm nay",
        "summary_vi": (
            f"Bạn có {due_count} thẻ SRS đến hạn. "
            + (
                f"Ưu tiên củng cố {recommended_drills[0]['archetype']} trước khi chuyển sang bài tập mới."
                if archetype_spots
                else "Hãy bắt đầu bằng một vòng khởi động đa kỹ năng để hệ thống xác định điểm yếu."
            )
        ),
        "recommended_drills": recommended_drills,
    }

    if req.use_ai_narrative and svc.ai.is_configured():
        user_prompt = (
            f"Target session length: {req.target_minutes} minutes\n"
            f"Due SRS cards: {due_count}\n"
            f"Current streak: {stats.get('current_streak', 0)} days\n"
            f"Weak spots: {weak_spots[:6]}\n"
            f"Baseline plan: {recommended_drills}"
        )
        try:
            completion = await svc.ai.complete(COACH_SYSTEM_PROMPT, user_prompt, json_mode=True)
            parsed = parse_json_response(completion.text)
            plan["ai_enhanced"] = True
            plan["provider"] = completion.provider
            plan["model"] = completion.model
            if parsed.get("headline_en"):
                plan["headline_en"] = parsed["headline_en"]
            if parsed.get("headline_vi"):
                plan["headline_vi"] = parsed["headline_vi"]
            if parsed.get("summary_vi"):
                plan["summary_vi"] = parsed["summary_vi"]
            if isinstance(parsed.get("recommended_drills"), list) and parsed["recommended_drills"]:
                plan["recommended_drills"] = parsed["recommended_drills"]
        except AIProviderError:
            # Graceful fallback to deterministic plan
            pass

    return plan
