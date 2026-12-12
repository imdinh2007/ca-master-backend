"""Dashboard & weak-spot analytics endpoint (/api/stats/dashboard)."""
from __future__ import annotations

from datetime import datetime, timezone
from fastapi import APIRouter, Depends

from ..deps import AppServices, get_services
from ..state_store import compute_weak_spots, parse_iso_dt

router = APIRouter(prefix="/api/stats", tags=["stats"])


@router.get("/dashboard")
def get_dashboard_stats(svc: AppServices = Depends(get_services)):
    now = datetime.now(timezone.utc)
    stats = svc.state.get_user_stats()
    cards = svc.state.list_srs_cards()
    sessions = svc.state.list_exam_sessions(limit=10)
    recent_attempts = svc.state.list_attempts(limit=20)
    corpus_stats = svc.corpus.get_corpus_stats()

    due_srs = 0
    mature_srs = 0
    for c in cards:
        due_dt = parse_iso_dt(c.get("due_at"))
        if due_dt is None or due_dt <= now:
            due_srs += 1
        if float(c.get("scheduled_days") or 0) >= 21.0:
            mature_srs += 1

    total_attempts = int(stats.get("total_attempts", 0))
    total_correct = int(stats.get("total_correct", 0))

    return {
        "streak": {
            "current": stats.get("current_streak", 0),
            "longest": stats.get("longest_streak", 0),
            "last_study_date": stats.get("last_study_date"),
            "active_dates_count": len(stats.get("active_dates") or []),
        },
        "srs": {
            "total_cards": len(cards),
            "due_now": due_srs,
            "mature_cards": mature_srs,
            "total_reviews": stats.get("total_reviews", 0),
        },
        "accuracy": {
            "overall": round(total_correct / total_attempts, 4) if total_attempts else None,
            "total_attempts": total_attempts,
            "total_correct": total_correct,
            "by_archetype": stats.get("by_archetype") or {},
            "by_cefr": stats.get("by_cefr") or {},
            "by_sub_skill": stats.get("by_sub_skill") or {},
        },
        "weak_spots": compute_weak_spots(stats)[:8],
        "recent_sessions": [
            {
                "id": s["id"],
                "kind": s.get("kind"),
                "title": s.get("title"),
                "branch": s.get("branch"),
                "status": s.get("status"),
                "total_score": s.get("total_score"),
                "max_score": s.get("max_score"),
                "started_at": s.get("started_at"),
                "submitted_at": s.get("submitted_at"),
            }
            for s in sessions
        ],
        "recent_attempts_count": len(recent_attempts),
        "corpus_totals": corpus_stats["counts"],
    }
