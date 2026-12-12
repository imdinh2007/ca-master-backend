"""Strictly read-only SQLite query layer for data/mastery.db (+ FTS5 search).

Guarantees zero writes to the static corpus database via:
  1. SQLite URI mode=ro
  2. PRAGMA query_only = ON
"""
from __future__ import annotations

import json
import random
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Optional

CEFR_ORDER = {"A2": 1, "B1": 2, "B1+": 3, "B2": 4, "C1": 5, "C2": 6}

ARCHETYPES_ORDERED = [
    "guided_cloze",
    "register_cloze",
    "error_identification",
    "destination_error",
    "keyword_transformation",
    "gapped_trio",
    "sat_transition",
    "mcq",
    "word_form_cloze",
    "affix_paired_gap",
    "reading",
    "listening",
    "pronunciation",
]

PASSAGE_GROUPED_ARCHETYPES = {
    "reading",
    "guided_cloze",
    "register_cloze",
    "word_form_cloze",
    "error_identification",
    "listening",
}


def parse_json_col(raw: Any, default: Any = None) -> Any:
    if raw is None:
        return default
    if not isinstance(raw, str):
        return raw
    s = raw.strip()
    if not s or s == "null":
        return default
    try:
        val = json.loads(s)
        return default if val is None else val
    except json.JSONDecodeError:
        return default


def _parse_cefr_bounds(raw: Optional[str]) -> Optional[tuple[int, int]]:
    if not raw:
        return None
    norm = raw.strip().upper().replace("C1C2", "C1-C2")
    if "-" in norm:
        parts = [p.strip() for p in norm.split("-", 1)]
        lo = CEFR_ORDER.get(parts[0])
        hi = CEFR_ORDER.get(parts[1])
        if lo is not None and hi is not None:
            return (min(lo, hi), max(lo, hi))
    single = CEFR_ORDER.get(norm)
    if single is not None:
        return (single, single)
    return None


def cefr_matches(item_cefr: Optional[str], target: Optional[str]) -> bool:
    """Match exact CEFR or check if a target single band (e.g. 'C1') falls inside item's CEFR range."""
    if not target:
        return True
    if not item_cefr:
        return False
    norm_item = item_cefr.strip().upper().replace("C1C2", "C1-C2")
    norm_target = target.strip().upper().replace("C1C2", "C1-C2")
    if norm_item == norm_target:
        return True
    item_bounds = _parse_cefr_bounds(norm_item)
    target_bounds = _parse_cefr_bounds(norm_target)
    if item_bounds and target_bounds:
        # Overlapping bands (e.g. target 'B2' inside 'B2-C1', or target 'C1-C2' overlaps 'C1')
        return item_bounds[0] <= target_bounds[1] and target_bounds[0] <= item_bounds[1]
    return norm_target in norm_item


def sanitize_fts_query(raw: str) -> str:
    """Turn arbitrary user input into a safe FTS5 MATCH query with prefix search on the last token."""
    tokens = re.findall(r"[A-Za-z0-9\u00C0-\u024F\u1E00-\u1EFF']+", raw.strip())
    if not tokens:
        return ""
    parts: list[str] = []
    for idx, tok in enumerate(tokens[:12]):
        clean = tok.replace('"', "")
        if not clean:
            continue
        if idx == len(tokens[:12]) - 1 and len(clean) >= 2:
            parts.append(f'"{clean}"*')
        else:
            parts.append(f'"{clean}"')
    return " ".join(parts)


def find_span_in_text(text: str, needle: str) -> Optional[dict[str, Any]]:
    """Find exact character span {text, start, end} of needle inside text (case-insensitive word-boundary first)."""
    if not text or not needle:
        return None
    escaped = re.escape(needle.strip())
    m = re.search(rf"(?<!\w){escaped}(?!\w)", text, flags=re.IGNORECASE)
    if not m:
        m = re.search(escaped, text, flags=re.IGNORECASE)
    if not m:
        return None
    return {"text": text[m.start() : m.end()], "start": m.start(), "end": m.end()}


def is_question_unkeyed(answer_text: Optional[str], answer_letter: Optional[str], source: Optional[str]) -> bool:
    if (source or "").lower() == "none":
        return True
    has_text = bool((answer_text or "").strip())
    has_letter = bool((answer_letter or "").strip())
    return not (has_text or has_letter)


def _extract_particles(relations: dict[str, Any]) -> list[str]:
    particles: list[str] = []
    pc = relations.get("particle_class")
    if isinstance(pc, dict):
        particles.extend(str(k).lower() for k in pc.keys())
    elif isinstance(pc, str) and pc.strip():
        particles.append(pc.strip().lower())
    pcs = relations.get("particle_classes")
    if isinstance(pcs, list):
        particles.extend(str(x).lower() for x in pcs if x)
    return particles


def _serialize_lexical(row: sqlite3.Row) -> dict[str, Any]:
    relations = parse_json_col(row["relations"], {})
    senses = parse_json_col(row["senses"], [])
    skill_tags = parse_json_col(row["skill_tags"], [])
    return {
        "id": row["id"],
        "kind": row["kind"],
        "headword": row["headword"],
        "headword_norm": row["headword_norm"],
        "pos": row["pos"],
        "ipa": row["ipa"],
        "cefr": row["cefr"],
        "tier": row["tier"],
        "senses": senses,
        "relations": relations,
        "particles": _extract_particles(relations),
        "affix_type": relations.get("affix_type") if isinstance(relations, dict) else None,
        "skill_tags": skill_tags,
        "source_file": row["source_file"],
        "archetype": row["archetype"],
    }


def _serialize_question(
    row: sqlite3.Row,
    *,
    include_answer: bool = False,
) -> dict[str, Any]:
    meta = parse_json_col(row["metadata"], {})
    options = parse_json_col(row["options"], None)
    lemma_bank = parse_json_col(row["lemma_bank"], None)
    skill_tags = parse_json_col(row["skill_tags"], [])

    answer_text = row["answer_text"] if "answer_text" in row.keys() else None
    answer_letter = row["answer_letter"] if "answer_letter" in row.keys() else None
    answer_source = row["answer_source"] if "answer_source" in row.keys() else None
    alternatives = parse_json_col(row["alternatives"], []) if "alternatives" in row.keys() else []
    explanation = row["explanation"] if "explanation" in row.keys() else None
    explanation_vi = row["explanation_vi"] if "explanation_vi" in row.keys() else None

    unkeyed = is_question_unkeyed(answer_text, answer_letter, answer_source)
    needs_vision = bool(meta.get("needs_vision"))

    # Build normalized underline metadata for error_identification & destination_error & pronunciation
    underline = meta.get("underline")
    if row["archetype"] == "error_identification" and not underline:
        line_text = meta.get("line_text") or ""
        wrong = meta.get("wrong") or ""
        if line_text and wrong:
            underline = find_span_in_text(line_text, wrong)

    # Strip answer-revealing keys from client-facing metadata when include_answer is False
    safe_meta = dict(meta)
    if not include_answer and row["archetype"] == "error_identification":
        # For error identification drills, reveal line_no & line_text; hide `wrong` until graded
        safe_meta.pop("wrong", None)

    payload: dict[str, Any] = {
        "id": row["id"],
        "archetype": row["archetype"],
        "skill_tags": skill_tags,
        "passage_id": row["passage_id"],
        "stem": row["stem"],
        "options": options,
        "keyword": row["keyword"],
        "lemma_bank": lemma_bank,
        "cefr": row["cefr"],
        "tier": row["tier"],
        "metadata": safe_meta,
        "underline": underline if (include_answer or row["archetype"] == "destination_error") else None,
        "underline_spans": meta.get("underline_spans") if row["archetype"] == "pronunciation" else None,
        "source_file": row["source_file"],
        "fingerprint": row["fingerprint"],
        "is_unkeyed": unkeyed,
        "needs_vision": needs_vision,
    }
    if include_answer:
        payload["answer_key"] = {
            "id": row["key_id"] if "key_id" in row.keys() else f"key:{row['id']}",
            "question_id": row["id"],
            "answer_text": answer_text or "",
            "answer_letter": answer_letter,
            "alternatives": alternatives,
            "explanation": explanation,
            "explanation_vi": explanation_vi,
            "source": answer_source or "",
        }
        if row["archetype"] == "error_identification":
            payload["metadata"] = meta
            payload["underline"] = underline
    return payload


class CorpusDB:
    """Thread-safe read-only gateway to data/mastery.db."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path).resolve()
        if not self.db_path.exists():
            raise FileNotFoundError(f"Corpus SQLite database not found: {self.db_path}")
        self._local = threading.local()

    def _conn(self) -> sqlite3.Connection:
        conn: Optional[sqlite3.Connection] = getattr(self._local, "conn", None)
        if conn is None:
            uri = f"file:{self.db_path}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only = ON;")
            conn.execute("PRAGMA temp_store = MEMORY;")
            self._local.conn = conn
        return conn

    def close(self) -> None:
        conn: Optional[sqlite3.Connection] = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    # ------------------------------------------------------------------
    # Stats & Facets
    # ------------------------------------------------------------------
    def get_corpus_stats(self) -> dict[str, Any]:
        c = self._conn()
        counts = {}
        for tbl in ("lexical_items", "questions", "answer_keys", "passages", "exams", "exam_sections", "media_assets"):
            counts[tbl] = c.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]

        archetypes = []
        for r in c.execute(
            """
            SELECT q.archetype,
                   COUNT(*) AS total,
                   SUM(CASE WHEN a.source = 'none' OR (TRIM(COALESCE(a.answer_text, '')) = '' AND TRIM(COALESCE(a.answer_letter, '')) = '') THEN 1 ELSE 0 END) AS unkeyed,
                   SUM(CASE WHEN q.metadata LIKE '%"needs_vision": true%' THEN 1 ELSE 0 END) AS needs_vision
            FROM questions q
            LEFT JOIN answer_keys a ON q.id = a.question_id
            GROUP BY q.archetype
            ORDER BY total DESC
            """
        ):
            archetypes.append(
                {
                    "archetype": r["archetype"],
                    "total": r["total"],
                    "keyed": r["total"] - r["unkeyed"],
                    "unkeyed": r["unkeyed"],
                    "needs_vision": r["needs_vision"],
                    "passage_grouped": r["archetype"] in PASSAGE_GROUPED_ARCHETYPES,
                }
            )

        lexical_by_kind = {
            r["kind"]: r["c"]
            for r in c.execute("SELECT kind, COUNT(*) AS c FROM lexical_items GROUP BY kind ORDER BY c DESC")
        }
        exams_by_branch = {
            r["branch"]: r["c"]
            for r in c.execute("SELECT branch, COUNT(*) AS c FROM exams GROUP BY branch ORDER BY c DESC")
        }
        total_unkeyed = sum(a["unkeyed"] for a in archetypes)
        total_needs_vision = sum(a["needs_vision"] for a in archetypes)

        return {
            "counts": counts,
            "archetypes": archetypes,
            "lexical_by_kind": lexical_by_kind,
            "exams_by_branch": exams_by_branch,
            "unkeyed_questions": total_unkeyed,
            "needs_vision_questions": total_needs_vision,
        }

    def get_facets(self) -> dict[str, Any]:
        c = self._conn()
        kinds = [r[0] for r in c.execute("SELECT DISTINCT kind FROM lexical_items ORDER BY kind")]
        lexical_cefr = [r[0] for r in c.execute("SELECT DISTINCT cefr FROM lexical_items WHERE cefr IS NOT NULL ORDER BY cefr")]
        question_cefr = [r[0] for r in c.execute("SELECT DISTINCT cefr FROM questions WHERE cefr IS NOT NULL ORDER BY cefr")]
        exam_branches = [r[0] for r in c.execute("SELECT DISTINCT branch FROM exams ORDER BY branch")]

        particles: set[str] = set()
        affix_types: set[str] = set()
        for r in c.execute("SELECT relations FROM lexical_items WHERE kind IN ('phrasal_verb', 'affix')"):
            rel = parse_json_col(r[0], {})
            if isinstance(rel, dict):
                particles.update(_extract_particles(rel))
                if rel.get("affix_type"):
                    affix_types.add(str(rel["affix_type"]))

        reading_subtypes: dict[str, int] = {}
        for r in c.execute("SELECT metadata FROM questions WHERE archetype = 'reading'"):
            st = parse_json_col(r[0], {}).get("subtype")
            if st:
                reading_subtypes[st] = reading_subtypes.get(st, 0) + 1

        pronunciation_blocks: dict[str, int] = {}
        for r in c.execute("SELECT metadata FROM questions WHERE archetype = 'pronunciation'"):
            blk = parse_json_col(r[0], {}).get("block")
            if blk:
                pronunciation_blocks[blk] = pronunciation_blocks.get(blk, 0) + 1

        return {
            "lexical_kinds": kinds,
            "lexical_cefr": lexical_cefr,
            "question_cefr": question_cefr,
            "archetypes": ARCHETYPES_ORDERED,
            "reading_subtypes": reading_subtypes,
            "pronunciation_blocks": pronunciation_blocks,
            "particle_classes": sorted(particles),
            "affix_types": sorted(affix_types),
            "exam_branches": exam_branches,
        }

    # ------------------------------------------------------------------
    # Lexical Items
    # ------------------------------------------------------------------
    def get_lexical_item(self, item_id: str) -> Optional[dict[str, Any]]:
        row = self._conn().execute("SELECT * FROM lexical_items WHERE id = ?", (item_id,)).fetchone()
        return _serialize_lexical(row) if row else None

    def get_lexical_items_by_ids(self, item_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not item_ids:
            return {}
        out: dict[str, dict[str, Any]] = {}
        chunk_size = 500
        c = self._conn()
        for i in range(0, len(item_ids), chunk_size):
            chunk = item_ids[i : i + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            for row in c.execute(f"SELECT * FROM lexical_items WHERE id IN ({placeholders})", chunk):
                out[row["id"]] = _serialize_lexical(row)
        return out

    def query_lexical_items(
        self,
        *,
        kind: Optional[str] = None,
        cefr: Optional[str] = None,
        tier: Optional[str] = None,
        particle: Optional[str] = None,
        affix_type: Optional[str] = None,
        unit: Optional[int] = None,
        q: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        c = self._conn()
        sql = "SELECT * FROM lexical_items WHERE 1=1"
        params: list[Any] = []
        if kind:
            sql += " AND kind = ?"
            params.append(kind)
        if tier:
            sql += " AND tier = ?"
            params.append(tier)
        if unit is not None:
            sql += " AND id LIKE ?"
            params.append(f"atom:closeup-%-u{unit}-%")
        if q:
            like = f"%{q.strip()}%"
            sql += " AND (headword LIKE ? OR headword_norm LIKE ? OR senses LIKE ?)"
            params.extend([like, like, like])
        sql += " ORDER BY id ASC"

        rows = c.execute(sql, params).fetchall()
        matched: list[dict[str, Any]] = []
        particle_norm = particle.strip().lower() if particle else None
        affix_norm = affix_type.strip().lower() if affix_type else None

        for row in rows:
            item = _serialize_lexical(row)
            if cefr and not cefr_matches(item["cefr"], cefr):
                continue
            if particle_norm and particle_norm not in item["particles"]:
                continue
            if affix_norm and (item["affix_type"] or "").lower() != affix_norm:
                continue
            matched.append(item)

        total = len(matched)
        page = matched[offset : offset + limit]
        return {"total": total, "limit": limit, "offset": offset, "items": page}

    # ------------------------------------------------------------------
    # FTS5 Instant Search
    # ------------------------------------------------------------------
    def search_fts(
        self,
        query: str,
        *,
        scope: str = "all",
        archetype: Optional[str] = None,
        kind: Optional[str] = None,
        cefr: Optional[str] = None,
        include_unkeyed: bool = False,
        limit: int = 20,
    ) -> dict[str, Any]:
        fts_expr = sanitize_fts_query(query)
        if not fts_expr:
            return {"query": query, "lexical": [], "questions": []}

        c = self._conn()
        lexical_hits: list[dict[str, Any]] = []
        question_hits: list[dict[str, Any]] = []

        if scope in ("all", "lexical"):
            sql = """
                SELECT l.*,
                       snippet(lexical_fts, 1, '<mark>', '</mark>', '…', 18) AS snippet,
                       bm25(lexical_fts) AS rank
                FROM lexical_fts
                JOIN lexical_items l ON l.rowid = lexical_fts.rowid
                WHERE lexical_fts MATCH ?
            """
            params: list[Any] = [fts_expr]
            if kind:
                sql += " AND l.kind = ?"
                params.append(kind)
            sql += " ORDER BY rank LIMIT ?"
            params.append(limit * 3 if cefr else limit)

            for row in c.execute(sql, params):
                item = _serialize_lexical(row)
                if cefr and not cefr_matches(item["cefr"], cefr):
                    continue
                item["snippet"] = row["snippet"]
                item["rank"] = row["rank"]
                lexical_hits.append(item)
                if len(lexical_hits) >= limit:
                    break

        if scope in ("all", "questions"):
            sql = """
                SELECT q.*,
                       a.id AS key_id,
                       a.answer_text,
                       a.answer_letter,
                       a.alternatives,
                       a.explanation,
                       a.explanation_vi,
                       a.source AS answer_source,
                       snippet(questions_fts, 0, '<mark>', '</mark>', '…', 20) AS snippet,
                       bm25(questions_fts) AS rank
                FROM questions_fts
                JOIN questions q ON q.rowid = questions_fts.rowid
                LEFT JOIN answer_keys a ON a.question_id = q.id
                WHERE questions_fts MATCH ?
            """
            params = [fts_expr]
            if archetype:
                sql += " AND q.archetype = ?"
                params.append(archetype)
            sql += " ORDER BY rank LIMIT ?"
            params.append(limit * 4)

            for row in c.execute(sql, params):
                item = _serialize_question(row, include_answer=False)
                if not include_unkeyed and item["is_unkeyed"]:
                    continue
                if cefr and not cefr_matches(item["cefr"], cefr):
                    continue
                item["snippet"] = row["snippet"]
                item["rank"] = row["rank"]
                question_hits.append(item)
                if len(question_hits) >= limit:
                    break

        return {
            "query": query,
            "fts_expr": fts_expr,
            "lexical": lexical_hits,
            "questions": question_hits,
        }

    # ------------------------------------------------------------------
    # Questions & Passages
    # ------------------------------------------------------------------
    def get_question(self, question_id: str, *, include_answer: bool = True) -> Optional[dict[str, Any]]:
        row = (
            self._conn()
            .execute(
                """
                SELECT q.*,
                       a.id AS key_id,
                       a.answer_text,
                       a.answer_letter,
                       a.alternatives,
                       a.explanation,
                       a.explanation_vi,
                       a.source AS answer_source
                FROM questions q
                LEFT JOIN answer_keys a ON a.question_id = q.id
                WHERE q.id = ?
                """,
                (question_id,),
            )
            .fetchone()
        )
        return _serialize_question(row, include_answer=include_answer) if row else None

    def get_questions_by_ids(
        self,
        question_ids: list[str],
        *,
        include_answer: bool = True,
    ) -> dict[str, dict[str, Any]]:
        if not question_ids:
            return {}
        out: dict[str, dict[str, Any]] = {}
        c = self._conn()
        for i in range(0, len(question_ids), 500):
            chunk = question_ids[i : i + 500]
            placeholders = ",".join("?" for _ in chunk)
            for row in c.execute(
                f"""
                SELECT q.*,
                       a.id AS key_id,
                       a.answer_text,
                       a.answer_letter,
                       a.alternatives,
                       a.explanation,
                       a.explanation_vi,
                       a.source AS answer_source
                FROM questions q
                LEFT JOIN answer_keys a ON a.question_id = q.id
                WHERE q.id IN ({placeholders})
                """,
                chunk,
            ):
                out[row["id"]] = _serialize_question(row, include_answer=include_answer)
        return out

    def get_passage(self, passage_id: str, *, include_answers: bool = False) -> Optional[dict[str, Any]]:
        c = self._conn()
        prow = c.execute("SELECT * FROM passages WHERE id = ?", (passage_id,)).fetchone()
        if not prow:
            return None
        qrows = c.execute(
            """
            SELECT q.*,
                   a.id AS key_id,
                   a.answer_text,
                   a.answer_letter,
                   a.alternatives,
                   a.explanation,
                   a.explanation_vi,
                   a.source AS answer_source
            FROM questions q
            LEFT JOIN answer_keys a ON a.question_id = q.id
            WHERE q.passage_id = ?
            ORDER BY q.id ASC
            """,
            (passage_id,),
        ).fetchall()
        mrows = c.execute("SELECT * FROM media_assets WHERE passage_id = ?", (passage_id,)).fetchall()
        return {
            "id": prow["id"],
            "title": prow["title"],
            "body": prow["body"],
            "cefr": prow["cefr"],
            "source_file": prow["source_file"],
            "fingerprint": prow["fingerprint"],
            "questions": [_serialize_question(r, include_answer=include_answers) for r in qrows],
            "media_assets": [dict(m) for m in mrows],
        }

    def query_drill_questions(
        self,
        *,
        archetype: str,
        cefr: Optional[str] = None,
        subtype: Optional[str] = None,
        affix_type: Optional[str] = None,
        block: Optional[str] = None,
        passage_id: Optional[str] = None,
        include_unkeyed: bool = False,
        include_flagged: bool = False,
        limit: int = 10,
        shuffle: bool = True,
        seed: Optional[int] = None,
        group_by_passage: Optional[bool] = None,
    ) -> dict[str, Any]:
        c = self._conn()
        sql = """
            SELECT q.*,
                   a.id AS key_id,
                   a.answer_text,
                   a.answer_letter,
                   a.alternatives,
                   a.explanation,
                   a.explanation_vi,
                   a.source AS answer_source
            FROM questions q
            LEFT JOIN answer_keys a ON a.question_id = q.id
            WHERE q.archetype = ?
        """
        params: list[Any] = [archetype]
        if passage_id:
            sql += " AND q.passage_id = ?"
            params.append(passage_id)
        sql += " ORDER BY q.id ASC"

        rows = c.execute(sql, params).fetchall()
        filtered: list[dict[str, Any]] = []
        for row in rows:
            item = _serialize_question(row, include_answer=False)
            if not include_unkeyed and item["is_unkeyed"]:
                continue
            if not include_flagged and item["needs_vision"]:
                continue
            if cefr and not cefr_matches(item["cefr"], cefr):
                continue
            if subtype and (item["metadata"].get("subtype") or "").lower() != subtype.lower():
                continue
            if affix_type and (item["metadata"].get("affix_type") or "").lower() != affix_type.lower():
                continue
            if block and (item["metadata"].get("block") or "").lower() != block.lower():
                continue
            filtered.append(item)

        rng = random.Random(seed) if seed is not None else random.Random()
        use_passage_grouping = (
            group_by_passage
            if group_by_passage is not None
            else (archetype in PASSAGE_GROUPED_ARCHETYPES)
        )

        if use_passage_grouping and any(q["passage_id"] for q in filtered):
            groups: dict[str, list[dict[str, Any]]] = {}
            for q in filtered:
                pid = q["passage_id"] or f"standalone:{q['id']}"
                groups.setdefault(pid, []).append(q)

            pids = list(groups.keys())
            if shuffle:
                rng.shuffle(pids)

            selected_passages: list[dict[str, Any]] = []
            selected_questions: list[dict[str, Any]] = []
            for pid in pids:
                qs = groups[pid]
                # Sort by gap_no / item_no / line_no when present
                qs.sort(
                    key=lambda x: (
                        x["metadata"].get("gap_no")
                        or x["metadata"].get("item_no")
                        or x["metadata"].get("line_no")
                        or 0,
                        x["id"],
                    )
                )
                passage_row = (
                    c.execute("SELECT * FROM passages WHERE id = ?", (pid,)).fetchone()
                    if not pid.startswith("standalone:")
                    else None
                )
                media_rows = (
                    c.execute("SELECT * FROM media_assets WHERE passage_id = ?", (pid,)).fetchall()
                    if not pid.startswith("standalone:")
                    else []
                )
                selected_passages.append(
                    {
                        "id": pid,
                        "title": passage_row["title"] if passage_row else (qs[0]["metadata"].get("title") or ""),
                        "body": passage_row["body"] if passage_row else "",
                        "cefr": passage_row["cefr"] if passage_row else qs[0]["cefr"],
                        "source_file": passage_row["source_file"] if passage_row else qs[0]["source_file"],
                        "media_assets": [dict(m) for m in media_rows],
                        "questions": qs,
                    }
                )
                selected_questions.extend(qs)
                if len(selected_questions) >= limit:
                    break

            return {
                "archetype": archetype,
                "grouped": True,
                "total_available": len(filtered),
                "count": len(selected_questions),
                "passages": selected_passages,
                "questions": selected_questions,
            }

        if shuffle:
            rng.shuffle(filtered)
        selected = filtered[:limit]
        return {
            "archetype": archetype,
            "grouped": False,
            "total_available": len(filtered),
            "count": len(selected),
            "passages": [],
            "questions": selected,
        }

    # ------------------------------------------------------------------
    # Listening Triples (24 exercises)
    # ------------------------------------------------------------------
    def list_listening_exercises(self) -> list[dict[str, Any]]:
        c = self._conn()
        rows = c.execute(
            """
            SELECT m.*, p.title AS passage_title, p.cefr AS passage_cefr, p.source_file,
                   LENGTH(p.body) AS transcript_chars,
                   (SELECT COUNT(*) FROM questions q WHERE q.passage_id = m.passage_id) AS question_count
            FROM media_assets m
            LEFT JOIN passages p ON p.id = m.passage_id
            WHERE m.kind = 'audio'
            ORDER BY m.id ASC
            """
        ).fetchall()
        out = []
        for r in rows:
            out.append(
                {
                    "id": r["id"],
                    "passage_id": r["passage_id"],
                    "title": r["passage_title"] or r["id"],
                    "rel_path": r["rel_path"],
                    "duration_sec": r["duration_sec"],
                    "fingerprint": r["fingerprint"],
                    "cefr": r["passage_cefr"],
                    "source_file": r["source_file"],
                    "transcript_chars": r["transcript_chars"] or 0,
                    "question_count": r["question_count"] or 0,
                }
            )
        return out

    def get_listening_exercise(self, exercise_id: str, *, include_answers: bool = False) -> Optional[dict[str, Any]]:
        c = self._conn()
        mrow = c.execute(
            "SELECT * FROM media_assets WHERE id = ? OR passage_id = ?",
            (exercise_id, exercise_id),
        ).fetchone()
        if not mrow:
            return None
        passage = self.get_passage(mrow["passage_id"], include_answers=include_answers) if mrow["passage_id"] else None
        return {
            "id": mrow["id"],
            "passage_id": mrow["passage_id"],
            "rel_path": mrow["rel_path"],
            "duration_sec": mrow["duration_sec"],
            "fingerprint": mrow["fingerprint"],
            "title": passage["title"] if passage else mrow["id"],
            "cefr": passage["cefr"] if passage else None,
            "transcript": passage["body"] if passage else "",
            "questions": passage["questions"] if passage else [],
        }

    # ------------------------------------------------------------------
    # 517 Past-Paper Archive
    # ------------------------------------------------------------------
    def list_archive_exams(
        self,
        *,
        branch: Optional[str] = None,
        paired_only: bool = False,
        q: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        c = self._conn()
        sql = "SELECT * FROM exams WHERE 1=1"
        params: list[Any] = []
        if branch:
            sql += " AND branch = ?"
            params.append(branch)
        if q:
            like = f"%{q.strip()}%"
            sql += " AND (title LIKE ? OR source_file LIKE ?)"
            params.extend([like, like])
        sql += " ORDER BY branch ASC, title ASC, id ASC"

        rows = c.execute(sql, params).fetchall()
        section_counts = {
            r["exam_id"]: r["c"]
            for r in c.execute("SELECT exam_id, COUNT(*) AS c FROM exam_sections GROUP BY exam_id")
        }

        items: list[dict[str, Any]] = []
        for r in rows:
            meta = parse_json_col(r["metadata"], {})
            paired = bool(meta.get("paired"))
            if paired_only and not paired:
                continue
            hdc_tables = meta.get("hdc_tables") or []
            items.append(
                {
                    "id": r["id"],
                    "title": r["title"],
                    "branch": r["branch"],
                    "duration_min": r["duration_min"],
                    "total_points": r["total_points"],
                    "source_file": r["source_file"],
                    "fingerprint": r["fingerprint"],
                    "paired": paired,
                    "has_hdc_tables": len(hdc_tables) > 0,
                    "hdc_table_count": len(hdc_tables),
                    "key_file": meta.get("key_file"),
                    "section_count": section_counts.get(r["id"], 0),
                }
            )
        total = len(items)
        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "items": items[offset : offset + limit],
        }

    def get_archive_exam(self, exam_id: str) -> Optional[dict[str, Any]]:
        c = self._conn()
        row = c.execute("SELECT * FROM exams WHERE id = ?", (exam_id,)).fetchone()
        if not row:
            return None
        meta = parse_json_col(row["metadata"], {})
        sections = [
            dict(s)
            for s in c.execute(
                "SELECT id, exam_id, ordinal, title, skill, time_limit_min FROM exam_sections WHERE exam_id = ? ORDER BY ordinal ASC",
                (exam_id,),
            ).fetchall()
        ]
        return {
            "id": row["id"],
            "title": row["title"],
            "branch": row["branch"],
            "duration_min": row["duration_min"],
            "total_points": row["total_points"],
            "source_file": row["source_file"],
            "fingerprint": row["fingerprint"],
            "paired": bool(meta.get("paired")),
            "key_file": meta.get("key_file"),
            "key_sha256": meta.get("key_sha256"),
            "hdc_tables": meta.get("hdc_tables") or [],
            "metadata": meta,
            "sections": sections,
        }
