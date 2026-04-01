"""
Cashflo NLP-SQL — FastAPI Application
======================================
REST API for the NLP-to-SQL pipeline.

Endpoints:
  POST /ask              Generate SQL + results from a natural-language question
  POST /ask/clarify      Re-run after the user picks a clarification option
  GET  /schema           Semantic layer summary (tables, metrics, synonyms)
  GET  /cache/stats      Cache hit/miss statistics for a session
  POST /session/reset    Clear conversation history for a session
  GET  /health           Liveness probe

Run:
    cd cashflo-nlp-sql
    uvicorn src.app:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# ── ensure project root is on sys.path ────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

load_dotenv(_PROJECT_ROOT / ".env")

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.query_engine import QueryPipeline

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# ── Config ─────────────────────────────────────────────────────────────────────

_DB_PATH     = _PROJECT_ROOT / os.getenv("DB_PATH", "db/cashflo_sample.db")
_CONFIG_PATH = _PROJECT_ROOT / os.getenv("SEMANTIC_LAYER_PATH", "config/semantic_layer.yaml")
_MAX_SESSIONS = 100
_SESSION_TTL  = 3600 * 4   # 4 hours

# ── Session store ──────────────────────────────────────────────────────────────

class _SessionEntry:
    __slots__ = ("pipeline", "last_used")

    def __init__(self, pipeline: QueryPipeline) -> None:
        self.pipeline  = pipeline
        self.last_used = time.monotonic()

    def touch(self) -> None:
        self.last_used = time.monotonic()


_sessions: dict[str, _SessionEntry] = {}
_sessions_lock = threading.Lock()


def _get_or_create_session(session_id: str) -> QueryPipeline:
    """Return the pipeline for a session, creating one if needed."""
    with _sessions_lock:
        if len(_sessions) >= _MAX_SESSIONS:
            now = time.monotonic()
            stale = [k for k, v in _sessions.items() if now - v.last_used > _SESSION_TTL]
            evict = stale or [sorted(_sessions, key=lambda k: _sessions[k].last_used)[0]]
            for k in evict:
                del _sessions[k]

        if session_id not in _sessions:
            log.info("Creating pipeline session: %s", session_id)
            _sessions[session_id] = _SessionEntry(
                QueryPipeline(db_path=_DB_PATH, config_path=_CONFIG_PATH)
            )
        else:
            _sessions[session_id].touch()

        return _sessions[session_id].pipeline


# ── FastAPI app ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Cashflo NLP-SQL API",
    description="Convert plain-English questions into SQL for the Cashflo AP database.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _timing_middleware(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Processing-Time-Ms"] = str(round((time.perf_counter() - t0) * 1000, 1))
    return response


# ── Pydantic models ────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question:    str  = Field(..., min_length=3, max_length=500)
    session_id:  str  = Field(default="default", max_length=64)
    interactive: bool = False


class ClarifyRequest(BaseModel):
    question:      str = Field(..., min_length=3, max_length=500)
    clarification: str = Field(..., min_length=1, max_length=200)
    session_id:    str = Field(default="default", max_length=64)


class ResetRequest(BaseModel):
    session_id: str = Field(default="default", max_length=64)


# ── Response builder ───────────────────────────────────────────────────────────

def _to_response(result: dict[str, Any], ms: float) -> dict[str, Any]:
    return {
        "question":            result["question"],
        "sql":                 result["sql"],
        "assumption":          result["assumption"],
        "explanation":         result["explanation"],
        "result":              result["result"],
        "visualization":       result["visualization"],
        "ambiguity": {
            "is_ambiguous":        result["ambiguity"].get("is_ambiguous", False),
            "ambiguity_type":      result["ambiguity"].get("ambiguity_type"),
            "clarifying_question": result["ambiguity"].get("clarifying_question"),
            "options":             result["ambiguity"].get("options"),
            "default_assumption":  result["ambiguity"].get("default_assumption"),
            "confidence":          result["ambiguity"].get("confidence", 1.0),
        },
        "followup":            result.get("followup", {}),
        "from_cache":          result["from_cache"],
        "needs_clarification": result.get("needs_clarification", False),
        "retry_count":         result["retry_count"],
        "validation_passed":   result["validation_passed"],
        "processing_time_ms":  ms,
        "error":               result.get("error"),
    }


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """Liveness probe."""
    return {"status": "ok", "db_exists": _DB_PATH.exists(), "active_sessions": len(_sessions)}


@app.post("/ask")
def ask(req: AskRequest):
    """
    Convert a natural-language question to SQL and execute it.

    Set `interactive=true` to receive a clarification prompt for ambiguous questions
    instead of proceeding with the default assumption.
    """
    t0 = time.perf_counter()
    if not _DB_PATH.exists():
        raise HTTPException(503, detail=f"Database not found at {_DB_PATH}.")

    pipeline = _get_or_create_session(req.session_id)
    try:
        result = pipeline.ask(req.question, interactive=req.interactive)
    except EnvironmentError as e:
        raise HTTPException(503, detail=str(e))
    except Exception as e:
        log.exception("Pipeline error: %s", req.question)
        raise HTTPException(500, detail=f"Internal error: {e}")

    return _to_response(result, round((time.perf_counter() - t0) * 1000, 1))


@app.post("/ask/clarify")
def ask_clarify(req: ClarifyRequest):
    """Re-run a question after the user selects a clarification option."""
    t0 = time.perf_counter()
    if not _DB_PATH.exists():
        raise HTTPException(503, detail="Database not found.")

    pipeline = _get_or_create_session(req.session_id)
    combined = f"{req.question.rstrip('.')} (specifically: {req.clarification})"
    try:
        result = pipeline.ask(combined, interactive=False)
    except EnvironmentError as e:
        raise HTTPException(503, detail=str(e))
    except Exception as e:
        log.exception("Clarify error: %s", req.question)
        raise HTTPException(500, detail=f"Internal error: {e}")

    return _to_response(result, round((time.perf_counter() - t0) * 1000, 1))


@app.get("/schema")
def schema():
    """Return the semantic layer summary: tables, metrics, synonyms."""
    pipeline = _get_or_create_session("__schema__")
    sl = pipeline.semantic_layer
    stats = sl.stats()
    return {
        "tables": {
            name: {
                "description": info.get("description", ""),
                "columns":     list(info.get("columns", {}).keys()),
            }
            for name, info in sl.tables.items()
        },
        "metrics": {
            name: {"description": m.get("description", ""), "format": m.get("format", "number")}
            for name, m in sl.metrics.items()
        },
        "synonym_count":        stats.get("total_synonyms", 0),
        "temporal_expressions": list(sl.temporal.keys()),
        "ambiguity_rules":      list(sl.ambiguity_rules.keys()),
    }


@app.get("/cache/stats")
def cache_stats(session_id: str = "default"):
    """Return cache statistics for a session."""
    with _sessions_lock:
        if session_id not in _sessions:
            return {"session_id": session_id, "message": "No active session.", "stats": {}}
        pipeline = _sessions[session_id].pipeline
    return {"session_id": session_id, "stats": pipeline.cache.get_stats()}


@app.post("/session/reset")
def session_reset(req: ResetRequest):
    """Clear conversation history for a session (cache is preserved)."""
    pipeline = _get_or_create_session(req.session_id)
    pipeline.reset_conversation()
    return {
        "session_id":  req.session_id,
        "message":     "Conversation cleared.",
        "cache_stats": pipeline.cache.get_stats(),
    }


@app.get("/sessions")
def list_sessions():
    """List active sessions with idle time and cache size."""
    now = time.monotonic()
    with _sessions_lock:
        return {
            "count": len(_sessions),
            "sessions": [
                {
                    "session_id":   k,
                    "idle_seconds": round(now - v.last_used),
                    "cache_size":   v.pipeline.cache.get_stats()["size"],
                }
                for k, v in _sessions.items()
                if k != "__schema__"
            ],
        }
