"""FastAPI application entrypoint for Chuyên Anh & HSG Mastery (Phase 3)."""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .ai import AIProvider, build_ai_provider
from .auth import TokenVerifier, UserContext, build_auth_dependency, verify_firebase_id_token
from .config import Settings, get_settings
from .corpus_db import CorpusDB
from .deps import AppServices
from .fsrs import FSRS5Scheduler
from .media import MediaResolver
from .routers import ai as ai_router
from .routers import corpus as corpus_router
from .routers import drills as drills_router
from .routers import exams as exams_router
from .routers import srs as srs_router
from .routers import stats as stats_router
from .state_store import StateStore, create_state_store


def create_app(
    *,
    settings: Optional[Settings] = None,
    corpus_db: Optional[CorpusDB] = None,
    state_store: Optional[StateStore] = None,
    ai_provider: Optional[AIProvider] = None,
    token_verifier: TokenVerifier = verify_firebase_id_token,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        app.state.services.corpus.close()

    app = FastAPI(
        title="Chuyên Anh & HSG Mastery API",
        version="0.3.0",
        description="Read-only SQLite (+FTS5) corpus API + Firestore dynamic state + FSRS-5 + OpenCode AIProvider.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    corpus = corpus_db or CorpusDB(cfg.resolved_db_path)
    state = state_store or create_state_store(cfg)
    ai = ai_provider or build_ai_provider(cfg)
    media = MediaResolver(cfg)
    fsrs = FSRS5Scheduler()

    app.state.services = AppServices(
        settings=cfg,
        corpus=corpus,
        state=state,
        fsrs=fsrs,
        media=media,
        ai=ai,
    )

    auth_dep = build_auth_dependency(settings_provider=lambda: cfg, verifier=token_verifier)
    protected = [Depends(auth_dep)]

    # Public Cloud Run health probe
    @app.get("/health", tags=["system"])
    def health():
        counts = corpus.get_corpus_stats()["counts"]
        return {
            "status": "ok",
            "auth_mode": "dev_bypass" if cfg.dev_auth_bypass else "firebase_allowlist",
            "state_mode": "local_json" if cfg.use_local_state else "firestore",
            "media_mode": cfg.media_mode,
            "ai_configured": ai.is_configured(),
            "ai_primary": cfg.ai_provider,
            "corpus_counts": counts,
        }

    # Authenticated user identity endpoint
    @app.get("/api/me", tags=["system"])
    def get_me(user: UserContext = Depends(auth_dep)):
        return {
            "uid": user.uid,
            "email": user.email,
            "dev_bypass": user.dev_bypass,
        }

    # Local dev audio streaming (HTML5 <audio> supports HTTP Range via FileResponse)
    @app.get("/media/{rel_path:path}", tags=["media"])
    def serve_local_media(rel_path: str):
        if cfg.media_mode != "local":
            raise HTTPException(status_code=404, detail="Local media serving disabled when MEDIA_MODE != local.")
        file_path = media.resolve_local_file(rel_path)
        if not file_path:
            raise HTTPException(status_code=404, detail=f"Media file not found: {rel_path}")
        media_type = "audio/mpeg" if file_path.suffix.lower() == ".mp3" else "application/octet-stream"
        return FileResponse(file_path, media_type=media_type)

    # Protected API routers
    app.include_router(corpus_router.router, dependencies=protected)
    app.include_router(srs_router.router, dependencies=protected)
    app.include_router(drills_router.router, dependencies=protected)
    app.include_router(exams_router.router, dependencies=protected)
    app.include_router(ai_router.router, dependencies=protected)
    app.include_router(stats_router.router, dependencies=protected)

    return app


app = create_app()
