"""Pydantic request/response schemas for Phase 3 API endpoints."""
from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


# --- SRS ---
class SRSSeedRequest(BaseModel):
    kind: Optional[str] = Field(
        default=None,
        description="vocab|idiom|phrasal_verb|collective_noun|affix|dialogue_phrase",
    )
    cefr: Optional[str] = Field(default=None, description="B1|B2|C1|C2|C1-C2|B2-C2")
    tier: Optional[str] = Field(default=None, description="coursebook|chuyen|hsg")
    particle: Optional[str] = Field(default=None, description="Phrasal verb particle e.g. out, up, off")
    affix_type: Optional[str] = Field(default=None, description="prefix|suffix")
    unit: Optional[int] = Field(default=None, ge=1, le=20, description="Close-up unit number")
    mode: Literal["en_vi", "cloze", "particle_fill", "word_form"] = "en_vi"
    limit: int = Field(default=20, ge=1, le=200)
    lexical_item_ids: Optional[list[str]] = Field(
        default=None,
        description="Optional explicit list of lexical_items.id to seed",
    )


class SRSReviewRequest(BaseModel):
    card_id: str
    rating: Literal[1, 2, 3, 4] = Field(description="1=Again, 2=Hard, 3=Good, 4=Easy")


# --- Drills ---
class DrillSessionRequest(BaseModel):
    archetype: str
    cefr: Optional[str] = None
    subtype: Optional[str] = None
    affix_type: Optional[str] = None
    block: Optional[str] = None
    passage_id: Optional[str] = None
    limit: int = Field(default=10, ge=1, le=100)
    shuffle: bool = True
    seed: Optional[int] = None
    group_by_passage: Optional[bool] = None
    include_unkeyed: bool = False
    include_flagged: bool = False


class DrillAnswerItem(BaseModel):
    question_id: str
    user_answer: str = ""
    identified_wrong: Optional[str] = None


class DrillGradeRequest(BaseModel):
    answers: list[DrillAnswerItem] = Field(min_length=1, max_length=200)
    record_attempts: bool = True


# --- Exams ---
class MockSectionSpec(BaseModel):
    title: str
    archetype: str
    count: int = Field(ge=1, le=40)
    cefr: Optional[str] = None
    subtype: Optional[str] = None
    block: Optional[str] = None
    points_per_question: float = Field(default=1.0, gt=0)


class MockGenerateRequest(BaseModel):
    profile: Literal["chuyen_standard", "hsg_advanced", "quick_sprint", "custom"] = "chuyen_standard"
    title: Optional[str] = None
    duration_min: Optional[int] = Field(default=None, ge=5, le=240)
    cefr: Optional[str] = None
    seed: Optional[int] = None
    sections: Optional[list[MockSectionSpec]] = None


class ExamSessionPatchRequest(BaseModel):
    answers: Optional[dict[str, str]] = None
    identified_wrongs: Optional[dict[str, str]] = None
    flagged_ids: Optional[list[str]] = None
    elapsed_sec: Optional[int] = Field(default=None, ge=0)


class ExamSessionSubmitRequest(BaseModel):
    answers: Optional[dict[str, str]] = None
    identified_wrongs: Optional[dict[str, str]] = None
    elapsed_sec: Optional[int] = Field(default=None, ge=0)


class PastPaperScoreRequest(BaseModel):
    score: float = Field(ge=0)
    max_score: float = Field(gt=0)
    duration_taken_min: Optional[int] = Field(default=None, ge=1, le=300)
    section_scores: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""


# --- AI ---
class AIExplainRequest(BaseModel):
    entity_type: Literal["question", "lexical_item"]
    entity_id: str
    user_answer: Optional[str] = None
    force_refresh: bool = False


class AIGradeOpenRequest(BaseModel):
    question_id: str
    user_answer: str = Field(min_length=1)
    record_attempt: bool = True


class AICoachRequest(BaseModel):
    target_minutes: int = Field(default=30, ge=10, le=180)
    use_ai_narrative: bool = True
