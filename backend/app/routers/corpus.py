"""Read-only corpus browsing & FTS5 instant search endpoints."""
from __future__ import annotations

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query

from ..deps import AppServices, get_services

router = APIRouter(prefix="/api/corpus", tags=["corpus"])


@router.get("/stats")
def corpus_stats(svc: AppServices = Depends(get_services)):
    return svc.corpus.get_corpus_stats()


@router.get("/facets")
def corpus_facets(svc: AppServices = Depends(get_services)):
    return svc.corpus.get_facets()


@router.get("/search")
def corpus_search(
    q: str = Query(..., min_length=1, max_length=200),
    scope: str = Query("all", pattern="^(all|lexical|questions)$"),
    archetype: Optional[str] = None,
    kind: Optional[str] = None,
    cefr: Optional[str] = None,
    include_unkeyed: bool = False,
    limit: int = Query(20, ge=1, le=100),
    svc: AppServices = Depends(get_services),
):
    return svc.corpus.search_fts(
        q,
        scope=scope,
        archetype=archetype,
        kind=kind,
        cefr=cefr,
        include_unkeyed=include_unkeyed,
        limit=limit,
    )


@router.get("/lexical")
def list_lexical_items(
    kind: Optional[str] = None,
    cefr: Optional[str] = None,
    tier: Optional[str] = None,
    particle: Optional[str] = None,
    affix_type: Optional[str] = None,
    unit: Optional[int] = Query(default=None, ge=1, le=20),
    q: Optional[str] = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    svc: AppServices = Depends(get_services),
):
    return svc.corpus.query_lexical_items(
        kind=kind,
        cefr=cefr,
        tier=tier,
        particle=particle,
        affix_type=affix_type,
        unit=unit,
        q=q,
        limit=limit,
        offset=offset,
    )


@router.get("/lexical/{item_id:path}")
def get_lexical_item(item_id: str, svc: AppServices = Depends(get_services)):
    item = svc.corpus.get_lexical_item(item_id)
    if not item:
        raise HTTPException(status_code=404, detail=f"Lexical item not found: {item_id}")
    return item


@router.get("/passages/{passage_id:path}")
def get_passage(
    passage_id: str,
    include_answers: bool = False,
    svc: AppServices = Depends(get_services),
):
    passage = svc.corpus.get_passage(passage_id, include_answers=include_answers)
    if not passage:
        raise HTTPException(status_code=404, detail=f"Passage not found: {passage_id}")
    for asset in passage.get("media_assets") or []:
        asset["url"] = svc.media.resolve_url(asset["rel_path"])
    return passage
