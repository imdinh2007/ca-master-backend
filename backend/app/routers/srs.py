"""FSRS-5 spaced repetition endpoints (/api/srs/*)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query

from ..deps import AppServices, get_services
from ..fsrs import make_new_card
from ..schemas import SRSReviewRequest, SRSSeedRequest
from ..state_store import parse_iso_dt

router = APIRouter(prefix="/api/srs", tags=["srs"])


@router.get("/queue")
def get_srs_queue(
    limit: int = Query(25, ge=1, le=100),
    mode: Optional[str] = None,
    kind: Optional[str] = None,
    cefr: Optional[str] = None,
    svc: AppServices = Depends(get_services),
):
    now = datetime.now(timezone.utc)
    due_cards = svc.state.list_due_srs_cards(now=now, limit=limit * 4)
    if mode:
        due_cards = [c for c in due_cards if c.get("mode") == mode]

    lex_map = svc.corpus.get_lexical_items_by_ids([c["lexical_item_id"] for c in due_cards])
    enriched = []
    for card in due_cards:
        lex = lex_map.get(card["lexical_item_id"])
        if not lex:
            continue
        if kind and lex.get("kind") != kind:
            continue
        if cefr and (lex.get("cefr") or "").upper() != cefr.upper():
            continue
        enriched.append(
            {
                "card": card,
                "lexical_item": lex,
                "preview_intervals": svc.fsrs.preview_ratings(card, now=now),
            }
        )
        if len(enriched) >= limit:
            break

    return {
        "due_count": len(enriched),
        "as_of": now.isoformat(),
        "items": enriched,
    }


@router.post("/seed")
def seed_srs_cards(req: SRSSeedRequest, svc: AppServices = Depends(get_services)):
    now = datetime.now(timezone.utc)
    if req.lexical_item_ids:
        lex_map = svc.corpus.get_lexical_items_by_ids(req.lexical_item_ids)
        candidates = [lex_map[i] for i in req.lexical_item_ids if i in lex_map]
    else:
        res = svc.corpus.query_lexical_items(
            kind=req.kind,
            cefr=req.cefr,
            tier=req.tier,
            particle=req.particle,
            affix_type=req.affix_type,
            unit=req.unit,
            limit=req.limit * 3,
            offset=0,
        )
        candidates = res["items"]

    created = []
    skipped_existing = 0
    for item in candidates:
        card_id = f"card:{item['id']}:{req.mode}"
        existing = svc.state.get_srs_card(card_id)
        if existing is not None:
            skipped_existing += 1
            continue
        card = make_new_card(item["id"], mode=req.mode, now=now)
        svc.state.upsert_srs_card(card)
        created.append({"card": card, "lexical_item": item})
        if len(created) >= req.limit:
            break

    return {
        "seeded_count": len(created),
        "skipped_existing": skipped_existing,
        "mode": req.mode,
        "cards": created,
    }


@router.post("/review")
def submit_srs_review(req: SRSReviewRequest, svc: AppServices = Depends(get_services)):
    card = svc.state.get_srs_card(req.card_id)
    if not card:
        raise HTTPException(status_code=404, detail=f"SRS card not found: {req.card_id}")

    now = datetime.now(timezone.utc)
    result = svc.fsrs.review(card, req.rating, now=now)
    svc.state.upsert_srs_card(result.card)
    saved_log = svc.state.append_review_log(result.review_log)
    stats = svc.state.record_review_activity(study_date=now.date())

    return {
        "card": result.card,
        "review_log": saved_log,
        "interval_label": result.interval_label,
        "streak": stats.get("current_streak", 0),
    }


@router.get("/stats")
def get_srs_stats(svc: AppServices = Depends(get_services)):
    now = datetime.now(timezone.utc)
    cards = svc.state.list_srs_cards()
    logs = svc.state.list_review_logs(limit=500)
    stats = svc.state.get_user_stats()

    by_state = {"new": 0, "learning": 0, "review": 0, "relearning": 0}
    due_now = 0
    mature = 0
    for c in cards:
        st = c.get("state") or "new"
        by_state[st] = by_state.get(st, 0) + 1
        due_dt = parse_iso_dt(c.get("due_at"))
        if due_dt is None or due_dt <= now:
            due_now += 1
        if float(c.get("scheduled_days") or 0) >= 21.0:
            mature += 1

    total_logs = len(logs)
    passed_logs = sum(1 for l in logs if int(l.get("rating", 0)) >= 2)
    retention_rate = round(passed_logs / total_logs, 4) if total_logs else None

    return {
        "total_cards": len(cards),
        "due_now": due_now,
        "mature_cards": mature,
        "by_state": by_state,
        "total_reviews": stats.get("total_reviews", total_logs),
        "recent_retention_rate": retention_rate,
        "current_streak": stats.get("current_streak", 0),
        "longest_streak": stats.get("longest_streak", 0),
        "recent_logs": logs[:25],
    }
