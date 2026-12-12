"""Timed Mock Exam Simulator + 517 Past-Paper Archive endpoints (/api/exams/*)."""
from __future__ import annotations

import uuid
from typing import Any, Optional
from fastapi import APIRouter, Depends, HTTPException, Query

from ..corpus_db import ARCHETYPES_ORDERED
from ..deps import AppServices, get_services
from ..grading import grade_question
from ..schemas import (
    ExamSessionPatchRequest,
    ExamSessionSubmitRequest,
    MockGenerateRequest,
    MockSectionSpec,
    PastPaperScoreRequest,
)
from ..state_store import utc_now_iso

router = APIRouter(prefix="/api/exams", tags=["exams"])

MOCK_PROFILES: dict[str, dict[str, Any]] = {
    "chuyen_standard": {
        "title": "Chuyên Anh Timed Mock",
        "duration_min": 90,
        "sections": [
            MockSectionSpec(title="I. Phonetics & Stress", archetype="pronunciation", count=5, points_per_question=0.5),
            MockSectionSpec(title="II. Lexico-Grammar MCQ", archetype="mcq", count=10, points_per_question=0.5),
            MockSectionSpec(title="III. Discourse Transitions", archetype="sat_transition", count=3, points_per_question=0.5),
            MockSectionSpec(title="IV. Word Formation Cloze", archetype="word_form_cloze", count=10, points_per_question=0.5),
            MockSectionSpec(title="V. Error Identification", archetype="destination_error", count=5, points_per_question=1.0),
            MockSectionSpec(title="VI. Guided Cloze", archetype="guided_cloze", count=10, points_per_question=0.5),
            MockSectionSpec(title="VII. Reading Comprehension", archetype="reading", count=8, points_per_question=1.0),
            MockSectionSpec(title="VIII. Sentence Transformation", archetype="keyword_transformation", count=8, points_per_question=1.0),
        ],
    },
    "hsg_advanced": {
        "title": "HSG Quốc Gia / Tỉnh Timed Mock",
        "duration_min": 120,
        "sections": [
            MockSectionSpec(title="I. Authentic Listening", archetype="listening", count=6, points_per_question=1.0),
            MockSectionSpec(title="II. Lexico-Grammar & Trios", archetype="gapped_trio", count=6, points_per_question=1.0),
            MockSectionSpec(title="III. Register Cloze", archetype="register_cloze", count=10, points_per_question=1.0),
            MockSectionSpec(title="IV. Error Identification (Line Table)", archetype="error_identification", count=10, points_per_question=1.0),
            MockSectionSpec(title="V. Guided Cloze", archetype="guided_cloze", count=10, points_per_question=1.0),
            MockSectionSpec(title="VI. Reading Comprehension", archetype="reading", count=10, points_per_question=1.0),
            MockSectionSpec(title="VII. Sentence Transformation", archetype="keyword_transformation", count=10, points_per_question=1.0),
        ],
    },
    "quick_sprint": {
        "title": "20-Minute Speed Sprint",
        "duration_min": 20,
        "sections": [
            MockSectionSpec(title="I. Phonetics", archetype="pronunciation", count=3, points_per_question=1.0),
            MockSectionSpec(title="II. Daily MCQ", archetype="mcq", count=5, points_per_question=1.0),
            MockSectionSpec(title="III. Gapped Trios", archetype="gapped_trio", count=3, points_per_question=1.0),
            MockSectionSpec(title="IV. Error Correction", archetype="destination_error", count=3, points_per_question=1.0),
            MockSectionSpec(title="V. Sentence Transformation", archetype="keyword_transformation", count=4, points_per_question=1.0),
        ],
    },
}


@router.post("/mock/generate")
def generate_mock_exam(req: MockGenerateRequest, svc: AppServices = Depends(get_services)):
    if req.profile == "custom":
        if not req.sections:
            raise HTTPException(status_code=400, detail="Custom mock profile requires at least one section.")
        section_specs = req.sections
        default_title = "Custom Timed Mock"
        default_duration = 60
    else:
        preset = MOCK_PROFILES[req.profile]
        section_specs = req.sections or preset["sections"]
        default_title = preset["title"]
        default_duration = preset["duration_min"]

    built_sections: list[dict[str, Any]] = []
    all_question_ids: list[str] = []
    seen_qids: set[str] = set()
    max_score = 0.0

    for idx, spec in enumerate(section_specs, start=1):
        if spec.archetype not in ARCHETYPES_ORDERED:
            raise HTTPException(status_code=400, detail=f"Unknown archetype in section: {spec.archetype}")

        section_seed = (req.seed + idx * 97) if req.seed is not None else None
        drill = svc.corpus.query_drill_questions(
            archetype=spec.archetype,
            cefr=spec.cefr or req.cefr,
            subtype=spec.subtype,
            block=spec.block,
            include_unkeyed=False,
            include_flagged=False,
            limit=spec.count,
            shuffle=True,
            seed=section_seed,
        )

        # Deduplicate across sections if caller repeated an archetype
        qs = [q for q in drill["questions"] if q["id"] not in seen_qids]
        for q in qs:
            seen_qids.add(q["id"])
            all_question_ids.append(q["id"])

        passages = drill.get("passages") or []
        for p in passages:
            p["questions"] = [q for q in p.get("questions", []) if q["id"] in seen_qids]
            for asset in p.get("media_assets") or []:
                asset["url"] = svc.media.resolve_url(asset["rel_path"])

        sec_points = round(len(qs) * spec.points_per_question, 2)
        max_score = round(max_score + sec_points, 2)
        built_sections.append(
            {
                "ordinal": idx,
                "title": spec.title,
                "archetype": spec.archetype,
                "points_per_question": spec.points_per_question,
                "max_points": sec_points,
                "question_count": len(qs),
                "question_ids": [q["id"] for q in qs],
                "passages": passages,
                "questions": qs,
            }
        )

    session_id = f"mock:{uuid.uuid4().hex[:12]}"
    session_record = {
        "id": session_id,
        "kind": "dynamic_mock",
        "profile": req.profile,
        "exam_id": None,
        "title": req.title or default_title,
        "branch": "hsg" if req.profile == "hsg_advanced" else "chuyen",
        "duration_min": req.duration_min or default_duration,
        "started_at": utc_now_iso(),
        "submitted_at": None,
        "elapsed_sec": 0,
        "status": "in_progress",
        "question_ids": all_question_ids,
        "sections_meta": [
            {
                "ordinal": s["ordinal"],
                "title": s["title"],
                "archetype": s["archetype"],
                "points_per_question": s["points_per_question"],
                "max_points": s["max_points"],
                "question_ids": s["question_ids"],
            }
            for s in built_sections
        ],
        "answers": {},
        "identified_wrongs": {},
        "flagged_ids": [],
        "section_scores": [],
        "total_score": None,
        "max_score": max_score,
    }
    svc.state.save_exam_session(session_record)

    return {
        "session_id": session_id,
        "title": session_record["title"],
        "profile": req.profile,
        "duration_min": session_record["duration_min"],
        "started_at": session_record["started_at"],
        "status": session_record["status"],
        "total_questions": len(all_question_ids),
        "max_score": max_score,
        "sections": built_sections,
    }


@router.get("/sessions")
def list_exam_sessions(
    limit: int = Query(30, ge=1, le=100),
    svc: AppServices = Depends(get_services),
):
    sessions = svc.state.list_exam_sessions(limit=limit)
    return {"total": len(sessions), "items": sessions}


@router.get("/sessions/{session_id}")
def get_exam_session(session_id: str, svc: AppServices = Depends(get_services)):
    session = svc.state.get_exam_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Exam session not found: {session_id}")

    if session.get("kind") == "dynamic_mock":
        include_answers = session.get("status") == "submitted"
        qmap = svc.corpus.get_questions_by_ids(session.get("question_ids") or [], include_answer=include_answers)
        enriched = dict(session)
        enriched["questions"] = [qmap[qid] for qid in (session.get("question_ids") or []) if qid in qmap]
        return enriched
    return session


@router.patch("/sessions/{session_id}")
def patch_exam_session(
    session_id: str,
    req: ExamSessionPatchRequest,
    svc: AppServices = Depends(get_services),
):
    session = svc.state.get_exam_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Exam session not found: {session_id}")
    if session.get("status") == "submitted":
        raise HTTPException(status_code=409, detail="Cannot modify an already submitted exam session.")

    if req.answers is not None:
        answers = dict(session.get("answers") or {})
        answers.update(req.answers)
        session["answers"] = answers
    if req.identified_wrongs is not None:
        wrongs = dict(session.get("identified_wrongs") or {})
        wrongs.update(req.identified_wrongs)
        session["identified_wrongs"] = wrongs
    if req.flagged_ids is not None:
        session["flagged_ids"] = list(dict.fromkeys(req.flagged_ids))
    if req.elapsed_sec is not None:
        session["elapsed_sec"] = req.elapsed_sec

    svc.state.save_exam_session(session)
    return {
        "session_id": session_id,
        "status": session["status"],
        "answered_count": sum(1 for v in (session.get("answers") or {}).values() if str(v).strip()),
        "flagged_ids": session.get("flagged_ids") or [],
        "elapsed_sec": session.get("elapsed_sec", 0),
    }


@router.post("/sessions/{session_id}/submit")
def submit_exam_session(
    session_id: str,
    req: ExamSessionSubmitRequest,
    svc: AppServices = Depends(get_services),
):
    session = svc.state.get_exam_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Exam session not found: {session_id}")
    if session.get("kind") != "dynamic_mock":
        raise HTTPException(status_code=400, detail="Only dynamic_mock sessions support auto-graded submit.")

    answers = dict(session.get("answers") or {})
    if req.answers:
        answers.update(req.answers)
    wrongs = dict(session.get("identified_wrongs") or {})
    if req.identified_wrongs:
        wrongs.update(req.identified_wrongs)
    if req.elapsed_sec is not None:
        session["elapsed_sec"] = req.elapsed_sec

    qids = session.get("question_ids") or []
    qmap = svc.corpus.get_questions_by_ids(qids, include_answer=True)

    section_scores = []
    all_results = []
    total_score = 0.0
    max_score = 0.0
    total_correct = 0
    total_graded = 0

    for sec in session.get("sections_meta") or []:
        pts_per_q = float(sec.get("points_per_question", 1.0))
        sec_correct = 0
        sec_graded = 0
        sec_results = []

        for qid in sec.get("question_ids") or []:
            q = qmap.get(qid)
            if not q:
                continue
            ua = str(answers.get(qid, ""))
            iw = wrongs.get(qid)
            res = grade_question(q, ua, identified_wrong=iw)
            sec_results.append(res)
            all_results.append(res)

            if not res["is_unkeyed"]:
                sec_graded += 1
                total_graded += 1
                if res["correct"]:
                    sec_correct += 1
                    total_correct += 1

            sub_skill = (
                (q.get("metadata") or {}).get("subtype")
                or (q.get("metadata") or {}).get("block")
                or (q.get("skill_tags")[0] if q.get("skill_tags") else None)
            )
            svc.state.append_attempt(
                {
                    "question_id": q["id"],
                    "exam_id": session_id,
                    "archetype": q["archetype"],
                    "sub_skill": sub_skill,
                    "cefr": q.get("cefr"),
                    "user_answer": ua,
                    "correct": res["correct"],
                    "graded_by": res["graded_by"],
                }
            )
            svc.state.record_attempt_activity(
                archetype=q["archetype"],
                sub_skill=sub_skill,
                cefr=q.get("cefr"),
                correct=res["correct"],
            )

        sec_score = round(sec_correct * pts_per_q, 2)
        sec_max = round(sec_graded * pts_per_q, 2)
        total_score = round(total_score + sec_score, 2)
        max_score = round(max_score + sec_max, 2)
        section_scores.append(
            {
                "ordinal": sec["ordinal"],
                "title": sec["title"],
                "archetype": sec["archetype"],
                "correct": sec_correct,
                "total": sec_graded,
                "score": sec_score,
                "max_score": sec_max,
                "accuracy": round(sec_correct / sec_graded, 4) if sec_graded else 0.0,
            }
        )

    session.update(
        {
            "answers": answers,
            "identified_wrongs": wrongs,
            "status": "submitted",
            "submitted_at": utc_now_iso(),
            "section_scores": section_scores,
            "total_score": total_score,
            "max_score": max_score,
            "results": all_results,
        }
    )
    svc.state.save_exam_session(session)

    return {
        "session_id": session_id,
        "status": "submitted",
        "submitted_at": session["submitted_at"],
        "elapsed_sec": session.get("elapsed_sec", 0),
        "total_correct": total_correct,
        "total_graded": total_graded,
        "accuracy": round(total_correct / total_graded, 4) if total_graded else 0.0,
        "total_score": total_score,
        "max_score": max_score,
        "section_scores": section_scores,
        "results": all_results,
    }


# ----------------------------------------------------------------------
# 517 Past-Paper Archive
# ----------------------------------------------------------------------
@router.get("/archive")
def list_archive_exams(
    branch: Optional[str] = None,
    paired_only: bool = False,
    q: Optional[str] = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    svc: AppServices = Depends(get_services),
):
    return svc.corpus.list_archive_exams(
        branch=branch,
        paired_only=paired_only,
        q=q,
        limit=limit,
        offset=offset,
    )


@router.get("/archive/{exam_id:path}")
def get_archive_exam(exam_id: str, svc: AppServices = Depends(get_services)):
    exam = svc.corpus.get_archive_exam(exam_id)
    if not exam:
        raise HTTPException(status_code=404, detail=f"Past-paper exam not found: {exam_id}")
    # Include any previously logged self-graded attempts for this exam
    past_logs = [
        s
        for s in svc.state.list_exam_sessions(limit=200)
        if s.get("kind") == "past_paper" and s.get("exam_id") == exam_id
    ]
    exam["logged_attempts"] = past_logs
    return exam


@router.post("/archive/{exam_id:path}/log-score")
def log_past_paper_score(
    exam_id: str,
    req: PastPaperScoreRequest,
    svc: AppServices = Depends(get_services),
):
    exam = svc.corpus.get_archive_exam(exam_id)
    if not exam:
        raise HTTPException(status_code=404, detail=f"Past-paper exam not found: {exam_id}")

    session_id = f"past:{uuid.uuid4().hex[:12]}"
    now_iso = utc_now_iso()
    record = {
        "id": session_id,
        "kind": "past_paper",
        "exam_id": exam["id"],
        "title": exam["title"],
        "branch": exam["branch"],
        "duration_min": req.duration_taken_min or exam.get("duration_min"),
        "started_at": now_iso,
        "submitted_at": now_iso,
        "status": "self_graded",
        # Preserve native point scale per exam tier — never normalize across branches!
        "total_score": req.score,
        "max_score": req.max_score,
        "section_scores": req.section_scores,
        "self_graded_notes": req.notes,
    }
    svc.state.save_exam_session(record)
    svc.state.record_attempt_activity(
        archetype=f"past_paper:{exam['branch']}",
        sub_skill=exam["branch"],
        cefr=None,
        correct=None,
    )
    return record
