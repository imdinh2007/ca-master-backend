"""Shared dependency wiring for FastAPI routes."""
from __future__ import annotations

from dataclasses import dataclass
from fastapi import Request

from .ai import AIProvider
from .config import Settings
from .corpus_db import CorpusDB
from .fsrs import FSRS5Scheduler
from .media import MediaResolver
from .state_store import StateStore


@dataclass
class AppServices:
    settings: Settings
    corpus: CorpusDB
    state: StateStore
    fsrs: FSRS5Scheduler
    media: MediaResolver
    ai: AIProvider


def get_services(request: Request) -> AppServices:
    return request.app.state.services
