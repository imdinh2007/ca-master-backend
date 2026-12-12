"""Hybrid dynamic state layer: Cloud Firestore (prod/emulator) + Local JSON fallback (dev/test).

Collections (keyed by stable deterministic corpus IDs):
  - srs_cards
  - review_logs
  - attempt_history
  - exam_sessions
  - ai_explanation_cache
  - user_stats
"""
from __future__ import annotations

import copy
import json
import os
import threading
import uuid
from abc import ABC, abstractmethod
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from .auth import ensure_firebase_app
from .config import Settings


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_iso_dt(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    s = str(value).replace("Z", "+00:00")
    dt = datetime.fromisoformat(s)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def safe_doc_id(raw_id: str) -> str:
    """Make a corpus ID safe as a Firestore document ID (no forward slashes)."""
    return raw_id.replace("/", "__")


def default_user_stats() -> dict[str, Any]:
    return {
        "current_streak": 0,
        "longest_streak": 0,
        "last_study_date": None,
        "active_dates": [],
        "total_reviews": 0,
        "total_attempts": 0,
        "total_correct": 0,
        "by_archetype": {},
        "by_sub_skill": {},
        "by_cefr": {},
        "updated_at": utc_now_iso(),
    }


def _update_streak_in_stats(stats: dict[str, Any], study_date: Optional[date] = None) -> None:
    today = study_date or datetime.now(timezone.utc).date()
    today_str = today.isoformat()
    active: list[str] = list(stats.get("active_dates") or [])
    if today_str not in active:
        active.append(today_str)
        active.sort()
        # Keep last 365 days
        stats["active_dates"] = active[-365:]

    last_str = stats.get("last_study_date")
    if last_str == today_str:
        if stats.get("current_streak", 0) == 0:
            stats["current_streak"] = 1
    elif last_str == (today - timedelta(days=1)).isoformat():
        stats["current_streak"] = int(stats.get("current_streak", 0)) + 1
    else:
        stats["current_streak"] = 1

    stats["longest_streak"] = max(int(stats.get("longest_streak", 0)), int(stats["current_streak"]))
    stats["last_study_date"] = today_str
    stats["updated_at"] = utc_now_iso()


def _bump_bucket(buckets: dict[str, Any], key: Optional[str], correct: Optional[bool]) -> None:
    if not key or correct is None:
        return
    entry = buckets.setdefault(key, {"attempts": 0, "correct": 0, "accuracy": 0.0})
    entry["attempts"] = int(entry.get("attempts", 0)) + 1
    if correct:
        entry["correct"] = int(entry.get("correct", 0)) + 1
    entry["accuracy"] = round(entry["correct"] / entry["attempts"], 4) if entry["attempts"] else 0.0


def compute_weak_spots(stats: dict[str, Any]) -> list[dict[str, Any]]:
    """Rank weakest archetypes & CEFR bands by low accuracy and attempt volume."""
    spots: list[dict[str, Any]] = []
    for dim_name, field in (("archetype", "by_archetype"), ("cefr", "by_cefr"), ("sub_skill", "by_sub_skill")):
        for label, rec in (stats.get(field) or {}).items():
            attempts = int(rec.get("attempts", 0))
            if attempts <= 0:
                continue
            correct = int(rec.get("correct", 0))
            acc = correct / attempts
            # Weakness score: higher means more urgent (low accuracy weighted by evidence)
            weakness_score = round((1.0 - acc) * min(1.0, 0.4 + 0.1 * attempts), 4)
            spots.append(
                {
                    "dimension": dim_name,
                    "label": label,
                    "attempts": attempts,
                    "correct": correct,
                    "accuracy": round(acc, 4),
                    "weakness_score": weakness_score,
                }
            )
    spots.sort(key=lambda x: (-x["weakness_score"], x["accuracy"], -x["attempts"]))
    return spots


class StateStore(ABC):
    """Abstract interface for dynamic user state (Firestore or local JSON)."""

    # --- SRS Cards ---
    @abstractmethod
    def get_srs_card(self, card_id: str) -> Optional[dict[str, Any]]: ...

    @abstractmethod
    def upsert_srs_card(self, card: dict[str, Any]) -> dict[str, Any]: ...

    @abstractmethod
    def list_srs_cards(self) -> list[dict[str, Any]]: ...

    def list_due_srs_cards(self, *, now: Optional[datetime] = None, limit: int = 50) -> list[dict[str, Any]]:
        cutoff = now or datetime.now(timezone.utc)
        cards = self.list_srs_cards()
        due: list[dict[str, Any]] = []
        for card in cards:
            due_dt = parse_iso_dt(card.get("due_at"))
            if due_dt is None or due_dt <= cutoff:
                due.append(card)
        due.sort(key=lambda c: (c.get("state") == "new", c.get("due_at") or ""))
        return due[:limit]

    # --- Review Logs ---
    @abstractmethod
    def append_review_log(self, log: dict[str, Any]) -> dict[str, Any]: ...

    @abstractmethod
    def list_review_logs(self, *, limit: int = 200) -> list[dict[str, Any]]: ...

    # --- Attempt History ---
    @abstractmethod
    def append_attempt(self, attempt: dict[str, Any]) -> dict[str, Any]: ...

    @abstractmethod
    def list_attempts(self, *, limit: int = 200, archetype: Optional[str] = None) -> list[dict[str, Any]]: ...

    # --- Exam Sessions ---
    @abstractmethod
    def save_exam_session(self, session: dict[str, Any]) -> dict[str, Any]: ...

    @abstractmethod
    def get_exam_session(self, session_id: str) -> Optional[dict[str, Any]]: ...

    @abstractmethod
    def list_exam_sessions(self, *, limit: int = 50) -> list[dict[str, Any]]: ...

    # --- AI Explanation Cache ---
    @abstractmethod
    def get_ai_cache(self, cache_key: str) -> Optional[dict[str, Any]]: ...

    @abstractmethod
    def put_ai_cache(self, entry: dict[str, Any]) -> dict[str, Any]: ...

    # --- User Stats ---
    @abstractmethod
    def get_user_stats(self) -> dict[str, Any]: ...

    @abstractmethod
    def save_user_stats(self, stats: dict[str, Any]) -> dict[str, Any]: ...

    def record_review_activity(self, *, study_date: Optional[date] = None) -> dict[str, Any]:
        stats = self.get_user_stats()
        stats["total_reviews"] = int(stats.get("total_reviews", 0)) + 1
        _update_streak_in_stats(stats, study_date=study_date)
        return self.save_user_stats(stats)

    def record_attempt_activity(
        self,
        *,
        archetype: Optional[str],
        sub_skill: Optional[str],
        cefr: Optional[str],
        correct: Optional[bool],
        study_date: Optional[date] = None,
    ) -> dict[str, Any]:
        stats = self.get_user_stats()
        if correct is not None:
            stats["total_attempts"] = int(stats.get("total_attempts", 0)) + 1
            if correct:
                stats["total_correct"] = int(stats.get("total_correct", 0)) + 1
        _bump_bucket(stats.setdefault("by_archetype", {}), archetype, correct)
        _bump_bucket(stats.setdefault("by_sub_skill", {}), sub_skill, correct)
        _bump_bucket(stats.setdefault("by_cefr", {}), cefr, correct)
        _update_streak_in_stats(stats, study_date=study_date)
        return self.save_user_stats(stats)


class LocalStateStore(StateStore):
    """Thread-safe local JSON (or pure in-memory when path is None) implementation."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path is not None else None
        self._lock = threading.RLock()
        self._data: dict[str, Any] = self._empty_state()
        if self.path and self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._data.update(loaded)
            except (OSError, json.JSONDecodeError):
                pass

    @staticmethod
    def _empty_state() -> dict[str, Any]:
        return {
            "srs_cards": {},
            "review_logs": [],
            "attempt_history": [],
            "exam_sessions": {},
            "ai_explanation_cache": {},
            "user_stats": default_user_stats(),
        }

    def _persist(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def get_srs_card(self, card_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            card = self._data["srs_cards"].get(card_id)
            return copy.deepcopy(card) if card else None

    def upsert_srs_card(self, card: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            stored = copy.deepcopy(card)
            self._data["srs_cards"][stored["id"]] = stored
            self._persist()
            return copy.deepcopy(stored)

    def list_srs_cards(self) -> list[dict[str, Any]]:
        with self._lock:
            return [copy.deepcopy(c) for c in self._data["srs_cards"].values()]

    def append_review_log(self, log: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            rec = copy.deepcopy(log)
            rec.setdefault("id", f"rev:{uuid.uuid4().hex[:12]}")
            rec.setdefault("reviewed_at", utc_now_iso())
            self._data["review_logs"].append(rec)
            self._persist()
            return copy.deepcopy(rec)

    def list_review_logs(self, *, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            logs = self._data["review_logs"][-limit:]
            return [copy.deepcopy(x) for x in reversed(logs)]

    def append_attempt(self, attempt: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            rec = copy.deepcopy(attempt)
            rec.setdefault("id", f"att:{uuid.uuid4().hex[:12]}")
            rec.setdefault("created_at", utc_now_iso())
            self._data["attempt_history"].append(rec)
            self._persist()
            return copy.deepcopy(rec)

    def list_attempts(self, *, limit: int = 200, archetype: Optional[str] = None) -> list[dict[str, Any]]:
        with self._lock:
            items = self._data["attempt_history"]
            if archetype:
                items = [a for a in items if a.get("archetype") == archetype]
            return [copy.deepcopy(x) for x in reversed(items[-limit:])]

    def save_exam_session(self, session: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            rec = copy.deepcopy(session)
            self._data["exam_sessions"][rec["id"]] = rec
            self._persist()
            return copy.deepcopy(rec)

    def get_exam_session(self, session_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            s = self._data["exam_sessions"].get(session_id)
            return copy.deepcopy(s) if s else None

    def list_exam_sessions(self, *, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            sessions = list(self._data["exam_sessions"].values())
            sessions.sort(key=lambda s: s.get("started_at") or "", reverse=True)
            return [copy.deepcopy(s) for s in sessions[:limit]]

    def get_ai_cache(self, cache_key: str) -> Optional[dict[str, Any]]:
        with self._lock:
            entry = self._data["ai_explanation_cache"].get(cache_key)
            return copy.deepcopy(entry) if entry else None

    def put_ai_cache(self, entry: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            rec = copy.deepcopy(entry)
            rec.setdefault("created_at", utc_now_iso())
            self._data["ai_explanation_cache"][rec["cache_key"]] = rec
            self._persist()
            return copy.deepcopy(rec)

    def get_user_stats(self) -> dict[str, Any]:
        with self._lock:
            base = default_user_stats()
            base.update(copy.deepcopy(self._data.get("user_stats") or {}))
            return base

    def save_user_stats(self, stats: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._data["user_stats"] = copy.deepcopy(stats)
            self._persist()
            return copy.deepcopy(stats)


class FirestoreStateStore(StateStore):
    """Cloud Firestore implementation (compatible with production & FIRESTORE_EMULATOR_HOST)."""

    def __init__(self, settings: Settings):
        if settings.firestore_emulator_host:
            os.environ.setdefault("FIRESTORE_EMULATOR_HOST", settings.firestore_emulator_host)
        ensure_firebase_app(settings)
        from firebase_admin import firestore

        self._db = firestore.client()
        self._firestore = firestore

    def get_srs_card(self, card_id: str) -> Optional[dict[str, Any]]:
        snap = self._db.collection("srs_cards").document(safe_doc_id(card_id)).get()
        return snap.to_dict() if snap.exists else None

    def upsert_srs_card(self, card: dict[str, Any]) -> dict[str, Any]:
        self._db.collection("srs_cards").document(safe_doc_id(card["id"])).set(card)
        return dict(card)

    def list_srs_cards(self) -> list[dict[str, Any]]:
        return [doc.to_dict() for doc in self._db.collection("srs_cards").stream()]

    def append_review_log(self, log: dict[str, Any]) -> dict[str, Any]:
        rec = dict(log)
        rec.setdefault("id", f"rev:{uuid.uuid4().hex[:12]}")
        rec.setdefault("reviewed_at", utc_now_iso())
        self._db.collection("review_logs").document(safe_doc_id(rec["id"])).set(rec)
        return rec

    def list_review_logs(self, *, limit: int = 200) -> list[dict[str, Any]]:
        q = (
            self._db.collection("review_logs")
            .order_by("reviewed_at", direction=self._firestore.Query.DESCENDING)
            .limit(limit)
        )
        return [doc.to_dict() for doc in q.stream()]

    def append_attempt(self, attempt: dict[str, Any]) -> dict[str, Any]:
        rec = dict(attempt)
        rec.setdefault("id", f"att:{uuid.uuid4().hex[:12]}")
        rec.setdefault("created_at", utc_now_iso())
        self._db.collection("attempt_history").document(safe_doc_id(rec["id"])).set(rec)
        return rec

    def list_attempts(self, *, limit: int = 200, archetype: Optional[str] = None) -> list[dict[str, Any]]:
        col = self._db.collection("attempt_history")
        if archetype:
            col = col.where("archetype", "==", archetype)
        q = col.order_by("created_at", direction=self._firestore.Query.DESCENDING).limit(limit)
        return [doc.to_dict() for doc in q.stream()]

    def save_exam_session(self, session: dict[str, Any]) -> dict[str, Any]:
        self._db.collection("exam_sessions").document(safe_doc_id(session["id"])).set(session)
        return dict(session)

    def get_exam_session(self, session_id: str) -> Optional[dict[str, Any]]:
        snap = self._db.collection("exam_sessions").document(safe_doc_id(session_id)).get()
        return snap.to_dict() if snap.exists else None

    def list_exam_sessions(self, *, limit: int = 50) -> list[dict[str, Any]]:
        q = (
            self._db.collection("exam_sessions")
            .order_by("started_at", direction=self._firestore.Query.DESCENDING)
            .limit(limit)
        )
        return [doc.to_dict() for doc in q.stream()]

    def get_ai_cache(self, cache_key: str) -> Optional[dict[str, Any]]:
        snap = self._db.collection("ai_explanation_cache").document(safe_doc_id(cache_key)).get()
        return snap.to_dict() if snap.exists else None

    def put_ai_cache(self, entry: dict[str, Any]) -> dict[str, Any]:
        rec = dict(entry)
        rec.setdefault("created_at", utc_now_iso())
        self._db.collection("ai_explanation_cache").document(safe_doc_id(rec["cache_key"])).set(rec)
        return rec

    def get_user_stats(self) -> dict[str, Any]:
        snap = self._db.collection("user_stats").document("summary").get()
        base = default_user_stats()
        if snap.exists:
            base.update(snap.to_dict() or {})
        return base

    def save_user_stats(self, stats: dict[str, Any]) -> dict[str, Any]:
        self._db.collection("user_stats").document("summary").set(stats)
        return dict(stats)


def create_state_store(settings: Settings) -> StateStore:
    if settings.use_local_state:
        return LocalStateStore(settings.resolved_local_state_path)
    return FirestoreStateStore(settings)
