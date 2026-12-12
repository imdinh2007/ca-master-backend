"""Interactive skill drill endpoints for all 13 archetypes (/api/drills/*)."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from ..corpus_db import ARCHETYPES_ORDERED
from ..deps import AppServices, get_services
from ..grading import grade_question
from ..schemas import DrillGradeRequest, DrillSessionRequest

router = APIRouter(prefix="/api/drills", tags=["drills"])


@router.get("/archetypes")
def list_archetypes(svc: AppServices = Depends(get_services)):
    stats = svc.corpus.get_corpus_stats()
    facets = svc.corpus.get_facets()
    by_arch = {a["archetype"]: a for a in stats["archetypes"]}
    items = []
    for arch in ARCHETYPES_ORDERED:
        info = dict(by_arch.get(arch, {"archetype": arch, "total": 0, "keyed": 0, "unkeyed": 0, "needs_vision": 0}))
        if arch == "reading":
            info["subtypes"] = facets["reading_subtypes"]
        elif arch == "pronunciation":
            info["blocks"] = facets["pronunciation_blocks"]
        elif arch == "affix_paired_gap":
            info["affix_types"] = facets["affix_types"]
        items.append(info)
    return {"archetypes": items}


@router.post("/session")
def create_drill_session(req: DrillSessionRequest, svc: AppServices = Depends(get_services)):
    if req.archetype not in ARCHETYPES_ORDERED:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown archetype '{req.archetype}'. Valid archetypes: {', '.join(ARCHETYPES_ORDERED)}",
        )
    result = svc.corpus.query_drill_questions(
        archetype=req.archetype,
        cefr=req.cefr,
        subtype=req.subtype,
        affix_type=req.affix_type,
        block=req.block,
        passage_id=req.passage_id,
        include_unkeyed=req.include_unkeyed,
        include_flagged=req.include_flagged,
        limit=req.limit,
        shuffle=req.shuffle,
        seed=req.seed,
        group_by_passage=req.group_by_passage,
    )
    for passage in result.get("passages") or []:
        for asset in passage.get("media_assets") or []:
            asset["url"] = svc.media.resolve_url(asset["rel_path"])
    return result


@router.post("/grade")
def grade_drill_answers(req: DrillGradeRequest, svc: AppServices = Depends(get_services)):
    qids = [a.question_id for a in req.answers]
    qmap = svc.corpus.get_questions_by_ids(qids, include_answer=True)

    results = []
    graded_count = 0
    correct_count = 0
    unkeyed_count = 0

    for item in req.answers:
        q = qmap.get(item.question_id)
        if not q:
            raise HTTPException(status_code=404, detail=f"Question not found: {item.question_id}")

        res = grade_question(q, item.user_answer, identified_wrong=item.identified_wrong)
        results.append(res)

        if res["is_unkeyed"]:
            unkeyed_count += 1
        else:
            graded_count += 1
            if res["correct"]:
                correct_count += 1

        if req.record_attempts:
            sub_skill = (
                (q.get("metadata") or {}).get("subtype")
                or (q.get("metadata") or {}).get("block")
                or (q.get("metadata") or {}).get("affix_type")
                or (q.get("skill_tags")[0] if q.get("skill_tags") else None)
            )
            svc.state.append_attempt(
                {
                    "question_id": q["id"],
                    "exam_id": None,
                    "archetype": q["archetype"],
                    "sub_skill": sub_skill,
                    "cefr": q.get("cefr"),
                    "user_answer": item.user_answer,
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

    accuracy = round(correct_count / graded_count, 4) if graded_count else None
    return {
        "total": len(results),
        "graded": graded_count,
        "correct": correct_count,
        "unkeyed": unkeyed_count,
        "accuracy": accuracy,
        "results": results,
    }


@router.get("/listening")
def list_listening_exercises(svc: AppServices = Depends(get_services)):
    exercises = svc.corpus.list_listening_exercises()
    for ex in exercises:
        ex["audio_url"] = svc.media.resolve_url(ex["rel_path"])
    return {"total": len(exercises), "items": exercises}


@router.get("/listening/{exercise_id:path}")
def get_listening_exercise(
    exercise_id: str,
    include_answers: bool = False,
    svc: AppServices = Depends(get_services),
):
    ex = svc.corpus.get_listening_exercise(exercise_id, include_answers=include_answers)
    if not ex:
        raise HTTPException(status_code=404, detail=f"Listening exercise not found: {exercise_id}")
    ex["audio_url"] = svc.media.resolve_url(ex["rel_path"])
    return ex
