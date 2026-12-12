"""Pure-Python FSRS-5 spaced repetition scheduler.

Implements the canonical 19-parameter FSRS-5 algorithm:
  - Ratings: 1=Again, 2=Hard, 3=Good, 4=Easy
  - Same-day short-term stability update (w17, w18)
  - Linear-damped difficulty update with mean reversion toward D0(4)
  - Power-law forgetting curve R(t, S) = (1 + FACTOR * t / S)^DECAY
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from .state_store import parse_iso_dt, utc_now_iso

# Canonical FSRS-5 default weights (w0..w18)
DEFAULT_FSRS5_WEIGHTS: tuple[float, ...] = (
    0.40255,  # w0: S0(Again)
    1.18385,  # w1: S0(Hard)
    3.17300,  # w2: S0(Good)
    15.69105,  # w3: S0(Easy)
    7.19490,  # w4: D0 base
    0.53450,  # w5: D0 rating slope
    1.46040,  # w6: delta D slope
    0.00460,  # w7: mean reversion weight
    1.54575,  # w8: recall stability exp
    0.11920,  # w9: recall stability S decay
    1.01925,  # w10: recall stability R gain
    1.93950,  # w11: forget stability scale
    0.11000,  # w12: forget stability D exp
    0.29605,  # w13: forget stability S exp
    2.26980,  # w14: forget stability R gain
    0.23150,  # w15: hard penalty
    2.98980,  # w16: easy bonus
    0.51655,  # w17: short-term stability scale
    0.66210,  # w18: short-term stability offset
)

DECAY = -0.5
FACTOR = 19.0 / 81.0
RATING_LABELS = {1: "Again", 2: "Hard", 3: "Good", 4: "Easy"}


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


@dataclass(frozen=True)
class ScheduleResult:
    card: dict[str, Any]
    review_log: dict[str, Any]
    interval_label: str


def format_interval(delta: timedelta) -> str:
    total_sec = max(0, int(delta.total_seconds()))
    if total_sec < 3600:
        mins = max(1, round(total_sec / 60))
        return f"{mins}m"
    days = round(total_sec / 86400)
    if days < 30:
        return f"{max(1, days)}d"
    if days < 365:
        months = round(days / 30, 1)
        return f"{months:g}mo"
    years = round(days / 365, 1)
    return f"{years:g}y"


def make_new_card(
    lexical_item_id: str,
    *,
    mode: str = "en_vi",
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    ts = (now or datetime.now(timezone.utc)).isoformat()
    return {
        "id": f"card:{lexical_item_id}:{mode}",
        "lexical_item_id": lexical_item_id,
        "mode": mode,
        "state": "new",
        "stability": 0.0,
        "difficulty": 0.0,
        "elapsed_days": 0.0,
        "scheduled_days": 0.0,
        "reps": 0,
        "lapses": 0,
        "due_at": ts,
        "last_review": None,
        "created_at": ts,
        "updated_at": ts,
    }


class FSRS5Scheduler:
    def __init__(
        self,
        *,
        weights: tuple[float, ...] = DEFAULT_FSRS5_WEIGHTS,
        desired_retention: float = 0.9,
        max_interval_days: int = 36500,
    ):
        if len(weights) != 19:
            raise ValueError("FSRS-5 requires exactly 19 weights.")
        self.w = weights
        self.desired_retention = _clamp(desired_retention, 0.7, 0.99)
        self.max_interval_days = max_interval_days

    def init_stability(self, rating: int) -> float:
        return max(0.1, self.w[rating - 1])

    def init_difficulty(self, rating: int) -> float:
        return _clamp(self.w[4] - math.exp(self.w[5] * (rating - 1)) + 1.0, 1.0, 10.0)

    def retrievability(self, elapsed_days: float, stability: float) -> float:
        if stability <= 0:
            return 0.0
        return (1.0 + FACTOR * max(0.0, elapsed_days) / stability) ** DECAY

    def next_interval_days(self, stability: float) -> int:
        raw = (stability / FACTOR) * (self.desired_retention ** (1.0 / DECAY) - 1.0)
        return int(_clamp(round(raw), 1, self.max_interval_days))

    def next_difficulty(self, current_d: float, rating: int) -> float:
        d0_easy = self.init_difficulty(4)
        delta_d = -self.w[6] * (rating - 3)
        damped = current_d + delta_d * (10.0 - current_d) / 9.0
        reverted = self.w[7] * d0_easy + (1.0 - self.w[7]) * damped
        return _clamp(reverted, 1.0, 10.0)

    def short_term_stability(self, stability: float, rating: int) -> float:
        return max(0.05, stability * math.exp(self.w[17] * (rating - 3 + self.w[18])))

    def next_recall_stability(self, d: float, s: float, r: float, rating: int) -> float:
        hard_penalty = self.w[15] if rating == 2 else 1.0
        easy_bonus = self.w[16] if rating == 4 else 1.0
        growth = (
            math.exp(self.w[8])
            * (11.0 - d)
            * (s ** -self.w[9])
            * (math.exp(self.w[10] * (1.0 - r)) - 1.0)
            * hard_penalty
            * easy_bonus
            + 1.0
        )
        return max(0.1, s * growth)

    def next_forget_stability(self, d: float, s: float, r: float) -> float:
        s_new = (
            self.w[11]
            * (d ** -self.w[12])
            * (((s + 1.0) ** self.w[13]) - 1.0)
            * math.exp(self.w[14] * (1.0 - r))
        )
        return max(0.05, min(s, s_new))

    def review(
        self,
        card: dict[str, Any],
        rating: int,
        *,
        now: Optional[datetime] = None,
    ) -> ScheduleResult:
        if rating not in (1, 2, 3, 4):
            raise ValueError("Rating must be 1 (Again), 2 (Hard), 3 (Good), or 4 (Easy).")

        review_time = now or datetime.now(timezone.utc)
        if review_time.tzinfo is None:
            review_time = review_time.replace(tzinfo=timezone.utc)

        prev_state = str(card.get("state") or "new")
        prev_reps = int(card.get("reps") or 0)
        prev_lapses = int(card.get("lapses") or 0)
        prev_s = float(card.get("stability") or 0.0)
        prev_d = float(card.get("difficulty") or 0.0)
        last_review_dt = parse_iso_dt(card.get("last_review"))

        elapsed_days = (
            max(0.0, (review_time - last_review_dt).total_seconds() / 86400.0)
            if last_review_dt is not None
            else 0.0
        )

        new_reps = prev_reps + 1
        new_lapses = prev_lapses

        if prev_state == "new" or prev_reps == 0 or prev_s <= 0.0:
            new_s = self.init_stability(rating)
            new_d = self.init_difficulty(rating)
            if rating == 1:
                next_state = "learning"
                delta = timedelta(minutes=5)
                scheduled_days = 0.0
            elif rating == 2:
                next_state = "learning"
                delta = timedelta(minutes=10)
                scheduled_days = 0.0
            elif rating == 3:
                next_state = "review"
                days = max(1, self.next_interval_days(new_s))
                delta = timedelta(days=days)
                scheduled_days = float(days)
            else:
                next_state = "review"
                good_days = max(1, self.next_interval_days(self.init_stability(3)))
                days = max(good_days + 1, self.next_interval_days(new_s))
                delta = timedelta(days=days)
                scheduled_days = float(days)
        else:
            r = self.retrievability(elapsed_days, prev_s)
            new_d = self.next_difficulty(prev_d, rating)

            if elapsed_days < 1.0:
                new_s = self.short_term_stability(prev_s, rating)
            elif rating == 1:
                new_s = self.next_forget_stability(prev_d, prev_s, r)
            else:
                new_s = self.next_recall_stability(prev_d, prev_s, r, rating)

            if rating == 1:
                next_state = "relearning"
                new_lapses += 1
                delta = timedelta(minutes=5)
                scheduled_days = 0.0
            else:
                next_state = "review"
                hard_s = (
                    self.short_term_stability(prev_s, 2)
                    if elapsed_days < 1.0
                    else self.next_recall_stability(prev_d, prev_s, r, 2)
                )
                good_s = (
                    self.short_term_stability(prev_s, 3)
                    if elapsed_days < 1.0
                    else self.next_recall_stability(prev_d, prev_s, r, 3)
                )
                hard_days = self.next_interval_days(hard_s)
                good_days = max(hard_days, self.next_interval_days(good_s))
                easy_days = max(good_days + 1, self.next_interval_days(new_s))

                if rating == 2:
                    days = hard_days
                elif rating == 3:
                    days = good_days
                else:
                    days = easy_days

                delta = timedelta(days=days)
                scheduled_days = float(days)

        due_dt = review_time + delta
        updated_card = dict(card)
        updated_card.update(
            {
                "state": next_state,
                "stability": round(new_s, 4),
                "difficulty": round(new_d, 4),
                "elapsed_days": round(elapsed_days, 4),
                "scheduled_days": round(scheduled_days, 4),
                "reps": new_reps,
                "lapses": new_lapses,
                "due_at": due_dt.isoformat(),
                "last_review": review_time.isoformat(),
                "updated_at": utc_now_iso(),
            }
        )

        review_log = {
            "card_id": updated_card["id"],
            "lexical_item_id": updated_card["lexical_item_id"],
            "rating": rating,
            "rating_label": RATING_LABELS[rating],
            "state_before": prev_state,
            "state_after": next_state,
            "elapsed_days": round(elapsed_days, 4),
            "scheduled_days": round(scheduled_days, 4),
            "stability": round(new_s, 4),
            "difficulty": round(new_d, 4),
            "reviewed_at": review_time.isoformat(),
        }
        return ScheduleResult(
            card=updated_card,
            review_log=review_log,
            interval_label=format_interval(delta),
        )

    def preview_ratings(self, card: dict[str, Any], *, now: Optional[datetime] = None) -> dict[str, str]:
        out: dict[str, str] = {}
        for r in (1, 2, 3, 4):
            res = self.review(card, r, now=now)
            out[str(r)] = res.interval_label
        return out
