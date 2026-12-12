"""Canonical schema — SQLite (dev) / PostgreSQL (prod) portable via SQLModel.

All JSON payloads use SQLAlchemy JSON (TEXT on SQLite, JSONB-compatible on PG).
Table/column names follow the Phase-1 spec; Phase 3 adds Alembic migrations
and the FastAPI layer on top of these models without schema changes.
"""
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Column, JSON
from sqlmodel import Field, SQLModel


def now() -> datetime:
    return datetime.now(timezone.utc)


class LexicalItem(SQLModel, table=True):
    __tablename__ = "lexical_items"
    id: str = Field(primary_key=True)  # e.g. atom:closeup-b1-u10-001
    kind: str = Field(index=True)  # vocab|idiom|collocation|phrasal_verb|affix|particle|collective_noun|dialogue_phrase|discourse_marker
    headword: str = Field(index=True)
    headword_norm: str = Field(index=True)  # normalised for dedupe lookups
    pos: Optional[str] = None
    ipa: Optional[str] = None
    cefr: Optional[str] = None  # B1|B2|C1|C2
    tier: str = "coursebook"  # coursebook|chuyen|hsg|thpt|sat
    senses: list = Field(default_factory=list, sa_column=Column(JSON))  # [{gloss_en, gloss_vi, register, example}]
    relations: dict = Field(default_factory=dict, sa_column=Column(JSON))  # {derivatives, antonyms, synonyms, particle_class, particle_classes}
    skill_tags: list = Field(default_factory=list, sa_column=Column(JSON))
    source_file: str = ""
    source_zip: str = ""
    source_page: Optional[int] = None
    archetype: Optional[str] = None
    created_at: datetime = Field(default_factory=now)


class Passage(SQLModel, table=True):
    __tablename__ = "passages"
    id: str = Field(primary_key=True)
    title: str = ""
    body: str = ""
    cefr: Optional[str] = None
    source_file: str = ""
    source_zip: str = ""
    source_page: Optional[int] = None
    fingerprint: str = Field(index=True, unique=True)
    created_at: datetime = Field(default_factory=now)


class Question(SQLModel, table=True):
    __tablename__ = "questions"
    id: str = Field(primary_key=True)
    archetype: str = Field(index=True)  # trio_cloze|sat_transition|keyword_transformation|mcq|word_form_cloze|affix_paired_gap
    skill_tags: list = Field(default_factory=list, sa_column=Column(JSON))
    passage_id: Optional[str] = Field(default=None, foreign_key="passages.id", index=True)
    stem: str = ""
    options: Optional[list] = Field(default=None, sa_column=Column(JSON))  # [{letter, text}]
    keyword: Optional[str] = None  # (KEYWORD) for transformations
    lemma_bank: Optional[list] = Field(default=None, sa_column=Column(JSON))  # word-form cloze lemmas for the passage
    cefr: Optional[str] = None
    tier: str = "chuyen"
    qmeta: dict = Field(default_factory=dict, sa_column=Column("metadata", JSON))
    source_file: str = ""
    source_zip: str = ""
    source_page: Optional[int] = None
    fingerprint: str = Field(index=True)
    created_at: datetime = Field(default_factory=now)


class AnswerKey(SQLModel, table=True):
    __tablename__ = "answer_keys"
    id: str = Field(primary_key=True)
    question_id: str = Field(foreign_key="questions.id", index=True, unique=True)
    answer_text: str = ""  # literal/normalised key (may hold '/' alternatives)
    answer_letter: Optional[str] = None
    alternatives: list = Field(default_factory=list, sa_column=Column(JSON))
    explanation: Optional[str] = None  # EN rationale
    explanation_vi: Optional[str] = None
    source: str = ""  # inline|tail_key|paired_twin
    created_at: datetime = Field(default_factory=now)


class Exam(SQLModel, table=True):
    __tablename__ = "exams"
    id: str = Field(primary_key=True)
    title: str = ""
    branch: str = ""  # hsg|chuyen|thpt|lop|course|mock
    duration_min: Optional[int] = None
    total_points: Optional[float] = None
    qmeta: dict = Field(default_factory=dict, sa_column=Column("metadata", JSON))  # {key_file, key_sha256, hdc_tables, page_count, paired: bool}
    fingerprint: str = Field(index=True, unique=True)
    source_file: str = ""
    created_at: datetime = Field(default_factory=now)


class ExamSection(SQLModel, table=True):
    __tablename__ = "exam_sections"
    id: str = Field(primary_key=True)
    exam_id: str = Field(foreign_key="exams.id", index=True)
    ordinal: int = 0
    title: str = ""
    skill: str = ""
    time_limit_min: Optional[int] = None


class MediaAsset(SQLModel, table=True):
    __tablename__ = "media_assets"
    id: str = Field(primary_key=True)
    kind: str = ""  # audio|transcript|image
    rel_path: str = ""  # under /media (dev) or GCS key (prod); never raw PDFs
    exam_id: Optional[str] = Field(default=None, foreign_key="exams.id", index=True)
    passage_id: Optional[str] = Field(default=None, foreign_key="passages.id", index=True)
    duration_sec: Optional[float] = None
    fingerprint: str = Field(index=True, default="")
    created_at: datetime = Field(default_factory=now)


class SRSCard(SQLModel, table=True):
    __tablename__ = "srs_cards"
    id: str = Field(primary_key=True)
    lexical_item_id: str = Field(foreign_key="lexical_items.id", index=True)
    mode: str = "en_vi"  # en_vi|cloze|particle_fill|word_form
    state: dict = Field(default_factory=dict, sa_column=Column(JSON))  # FSRS: stability, difficulty, reps, lapses, due
    due_at: Optional[datetime] = Field(default=None, index=True)
    created_at: datetime = Field(default_factory=now)


class ReviewLog(SQLModel, table=True):
    __tablename__ = "review_logs"
    id: int = Field(primary_key=True)
    card_id: str = Field(foreign_key="srs_cards.id", index=True)
    rating: int = 0  # FSRS 1-4
    elapsed_days: float = 0.0
    scheduled_days: float = 0.0
    reviewed_at: datetime = Field(default_factory=now, index=True)


class AttemptHistory(SQLModel, table=True):
    __tablename__ = "attempt_history"
    id: int = Field(primary_key=True)
    question_id: Optional[str] = Field(default=None, foreign_key="questions.id", index=True)
    exam_id: Optional[str] = Field(default=None, foreign_key="exams.id", index=True)
    user_answer: str = ""
    correct: Optional[bool] = None
    graded_by: str = "exact"  # exact|key|ai_semantic
    created_at: datetime = Field(default_factory=now, index=True)


class AIExplanationCache(SQLModel, table=True):
    __tablename__ = "ai_explanation_cache"
    id: str = Field(primary_key=True)
    cache_key: str = Field(index=True, unique=True)  # sha256(provider|model|prompt-version|item fingerprint)
    provider: str = ""
    model: str = ""
    language: str = "en+vi"
    entity_type: str = ""  # question|lexical_item
    entity_id: str = Field(index=True)
    content: str = ""
    created_at: datetime = Field(default_factory=now)


class ContentFingerprint(SQLModel, table=True):
    __tablename__ = "content_fingerprints"
    id: int = Field(primary_key=True)
    kind: str = Field(index=True)  # file|passage|item|lexical
    hash: str = Field(index=True)
    entity_id: str = Field(index=True, default="")
    source_file: str = ""
    source_zip: str = ""
    size_bytes: int = 0
    status: str = "ok"  # ok|corrupt_unrepaired|duplicate
    created_at: datetime = Field(default_factory=now)


TABLES = [
    LexicalItem, Passage, Question, AnswerKey, Exam, ExamSection, MediaAsset,
    SRSCard, ReviewLog, AttemptHistory, AIExplanationCache, ContentFingerprint,
]
