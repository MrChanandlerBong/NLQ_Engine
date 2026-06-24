"""
api/routes.py — FastAPI server for the NLQ engine.

Endpoints:
  POST /connect   — kick off setup (crawl + enrich + index)
  POST /learn     — re-run setup
  POST /ask       — ask a natural language question
  GET  /status    — health + system state
  GET  /export/excel   — Excel export of last result
  GET  /export/csv     — CSV export of last result (export_utils; ?raw=true for original column names)
  GET  /export/docx    — DOCX export of last result (export_utils; ?raw=true, ?analysis=true for LLM narration)
  POST /reset     — clear conversation history (S6)
  GET  /history   — view current conversation history (S6)

Changes:
  S5: index_columns() called during setup alongside index_descriptions()
  S6: /reset and /history endpoints, conversation state management
  S7: /export/excel fixed to GET (was POST — the frontend's <a download> link always
      sends GET, so it 405'd); CSV + DOCX export delegated to export_utils.py (enrichment
      based column renaming, optional raw mode, optional LLM-narrated DOCX analysis);
      last_sql added to in-memory state so DOCX/Excel exports can show the audit trail.
"""

import io
import logging
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional

import openpyxl
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend.core.db_connector import set_db_url, set_table_whitelist
from backend.core.schema_crawler import crawl_schema
from backend.core.schema_enricher import enrich_schema
from backend.heads.query_head import ask as run_query_pipeline
from backend.heads.query_head import reset_conversation, get_conversation_history
from backend.knowledge.store import index_descriptions, index_columns
from training_runner import run as run_training
from backend.heads.response_head import polish

# export_csv aliased to avoid clashing with the /export/csv route function name below.
# Adjust this import path if export_utils.py doesn't live at api/export_utils.py in your tree.
from api.export_utils import (
    export_csv as export_csv_logic,
    export_docx,
    compute_stats,
    build_analysis_prompt,
    rename_columns,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="NLQ Engine", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# In-memory state
# ---------------------------------------------------------------------------

_state: dict = {
    "setup_complete": False,
    "setup_running": False,
    "setup_error": None,
    "setup_finished_at": None,
    "connected_db": None,
    "last_result": None,
    "last_question": None,
    "last_sql": None,
    "last_queried_at": None,
}


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class ConnectRequest(BaseModel):
    db_url: str = Field(
        ...,
        example="postgresql://user:password@localhost:5432/mydb",
        description="SQLAlchemy connection string for the target database.",
    )
    force_refresh: bool = Field(
        False,
        description="If True, re-enrich all tables from scratch.",
    )
    tables: Optional[list[str]] = Field(
        None,
        example=["CUSTOMERMASTER", "ITEMMASTER", "SALESINVOICE"],
        description="Optional whitelist of table names. If provided, only these tables are crawled and enriched. If null/empty, all tables are used.",
    )

class ConnectResponse(BaseModel):
    message: str
    db_url: str

class LearnResponse(BaseModel):
    message: str
    db_url: Optional[str] = None

class AskRequest(BaseModel):
    question: str = Field(..., example="Who are the customers in Chennai?")
    session_id: str = Field("default", description="Session ID for multi-turn conversation isolation.")

class AskResponse(BaseModel):
    question: str
    ok: bool
    sql: Optional[str] = None
    result: Optional[list] = None
    user_message: Optional[str] = None
    history_length: int = 0  # S6: how many turns in conversation so far
    needs_clarification: bool = False  # disambiguation: user should pick an option
    suggestions: Optional[list[str]] = None  # disambiguation: clickable interpretations
    is_meta: bool = False  # disambiguation: answered from schema, not SQL

class StatusResponse(BaseModel):
    setup_complete: bool
    setup_running: bool
    setup_error: Optional[str]
    setup_finished_at: Optional[str]
    connected_db: Optional[str] = None
    last_queried_at: Optional[str]


# ---------------------------------------------------------------------------
# Background task: setup phase
# ---------------------------------------------------------------------------

def _run_setup(force_refresh: bool = True) -> None:
    """Enrich schema + (re-)index it into the vector store."""
    _state["setup_running"] = True
    _state["setup_complete"] = False
    _state["setup_error"] = None

    try:
        # Crawl the schema first (needed for column-level RAG)
        logger.info("[setup] Crawling schema…")
        schema = crawl_schema()

        logger.info("[setup] Enriching schema…")
        enrichment = enrich_schema(force_refresh=force_refresh)

        logger.info("[setup] Indexing table descriptions…")
        index_descriptions(enrichment)

        # S5: Index columns alongside tables
        logger.info("[setup] Indexing column descriptions…")
        index_columns(schema, enrichment)

        # Training pairs: validate against DB and index into ChromaDB
        logger.info("[setup] Validating and indexing training pairs…")
        try:
            training_result = run_training(validate_only=False)
            logger.info(
                "[setup] Training pairs: %d valid, %d failed, %d indexed",
                training_result["valid"], training_result["failed"], training_result["indexed"],
            )
        except Exception as tp_exc:
            logger.warning("[setup] Training pairs failed (non-fatal): %s", tp_exc)

        _state["setup_complete"] = True
        _state["setup_finished_at"] = datetime.utcnow().isoformat()
        logger.info("[setup] Done ✓")
    except Exception as exc:
        _state["setup_error"] = str(exc)
        logger.error("[setup] Failed: %s\n%s", exc, traceback.format_exc())
    finally:
        _state["setup_running"] = False


# ---------------------------------------------------------------------------
# Frontend
# ---------------------------------------------------------------------------

_FRONTEND = Path(__file__).parent / "frontend.html"

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_frontend():
    """Serve the browser UI."""
    if not _FRONTEND.exists():
        raise HTTPException(404, "frontend.html not found next to routes.py")
    return HTMLResponse(_FRONTEND.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.post("/connect", response_model=ConnectResponse, status_code=202)
async def connect(req: ConnectRequest, background_tasks: BackgroundTasks):
    """
    Accept a database connection string, point the engine at it, then kick off
    schema crawl → enrich → embed in the background.
    Poll /status to track progress.
    """
    if _state["setup_running"]:
        raise HTTPException(409, "Setup is already running. Poll /status.")
    set_db_url(req.db_url)
    set_table_whitelist(req.tables if req.tables else None)
    _state["connected_db"] = req.db_url
    _state["setup_complete"] = False
    table_count = len(req.tables) if req.tables else "all"
    background_tasks.add_task(_run_setup, req.force_refresh)
    return ConnectResponse(
        message=f"Connected. Setup started for {table_count} tables — poll /status for progress.",
        db_url=req.db_url,
    )


@app.post("/learn", response_model=LearnResponse, status_code=202)
async def learn(background_tasks: BackgroundTasks):
    """
    Re-run setup against the already-connected database.
    Useful when the schema changes and the system needs to re-learn.
    Returns 400 if no DB has been connected yet.
    """
    if _state["setup_running"]:
        raise HTTPException(409, "Setup is already running.")
    if not _state["connected_db"]:
        raise HTTPException(400, "No database connected. Call /connect first.")
    background_tasks.add_task(_run_setup, True)
    return LearnResponse(
        message="Re-learning started. Poll /status.",
        db_url=_state["connected_db"],
    )


@app.post("/ask", response_model=AskResponse)
async def ask_endpoint(req: AskRequest):
    """Run the full pipeline on a natural language question."""
    if not _state["setup_complete"]:
        raise HTTPException(400, "Setup not complete.")
    try:
        result = run_query_pipeline(req.question, session_id=req.session_id)
    except Exception:
        logger.error("[ask] Unhandled error:\n%s", traceback.format_exc())
        raise HTTPException(
            500,
            "Something went wrong while processing your question. Please try again.",
        )

    _state["last_question"] = req.question
    _state["last_result"] = result.get("result")
    _state["last_sql"] = result.get("sql")
    _state["last_queried_at"] = datetime.utcnow().isoformat()

    # Disambiguation short-circuits — no SQL was generated, skip polish
    if result.get("needs_clarification") or result.get("is_meta"):
        return AskResponse(
            question=req.question,
            ok=result.get("ok", False),
            sql=None,
            result=result.get("result"),
            user_message=result.get("user_message"),
            history_length=len(get_conversation_history(req.session_id)),
            needs_clarification=result.get("needs_clarification", False),
            suggestions=result.get("suggestions"),
            is_meta=result.get("is_meta", False),
        )

    # Response head — polish raw results into natural language
    user_message = None
    if result.get("ok") and result.get("result") is not None:
        try:
            user_message = polish(req.question, result.get("sql"), result.get("result"))
        except Exception:
            logger.warning("[ask] Response head failed, skipping polish")

    return AskResponse(
        question=req.question,
        ok=result.get("ok", False),
        sql=result.get("sql"),
        result=result.get("result"),
        user_message=user_message or result.get("user_message"),
        history_length=len(get_conversation_history(req.session_id)),
    )


@app.get("/status", response_model=StatusResponse)
async def status():
    return StatusResponse(
        setup_complete=_state["setup_complete"],
        setup_running=_state["setup_running"],
        setup_error=_state["setup_error"],
        setup_finished_at=_state["setup_finished_at"],
        connected_db=_state["connected_db"],
        last_queried_at=_state["last_queried_at"],
    )


# S6: Conversation management endpoints
class ResetRequest(BaseModel):
    session_id: Optional[str] = Field(None, description="Session to clear. None = clear all sessions.")

@app.post("/reset")
async def reset(req: ResetRequest = ResetRequest()):
    """Clear conversation history for a session (or all sessions)."""
    reset_conversation(req.session_id)
    return {"message": "Conversation history cleared.", "history_length": 0}


@app.get("/history")
async def history(session_id: str = "default"):
    """View conversation history for a session."""
    h = get_conversation_history(session_id)
    return {"history": h, "history_length": len(h)}


# ── Export helpers ─────────────────────────────────────────────────────────────

def _get_export_data():
    """Returns (question, sql, rows) for the last successful query, or 400s."""
    rows = _state.get("last_result")
    if not rows:
        raise HTTPException(400, "No result to export. Ask a question first.")
    return _state.get("last_question"), _state.get("last_sql"), rows


def _llm_generate(prompt: str) -> str:
    """
    Thin wrapper around the LLM call used to narrate DOCX analysis sections.

    TODO: point this at whatever completion function the rest of the app
    already uses internally (e.g. whatever query_head/response_head call
    under the hood). Left unwired on purpose since that helper isn't part
    of the files I was given — until you wire it up, ?analysis=true exports
    fall back to the raw computed stats below instead of an LLM narration.
    """
    raise NotImplementedError(
        "Wire _llm_generate() in routes.py to your project's LLM call "
        "(prompt -> text) to enable ?analysis=true narration on /export/docx."
    )


@app.get("/export/excel")
async def export_excel(raw: bool = False):
    question, sql, rows = _get_export_data()
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Query Result"

    n_cols = len(rows[0]) if isinstance(rows[0], dict) else len(list(rows[0]))
    can_merge = isinstance(rows[0], dict) and n_cols > 1

    if question:
        ws.append([question])
        ws.cell(row=ws.max_row, column=1).font = openpyxl.styles.Font(bold=True)
        if can_merge:
            ws.merge_cells(start_row=ws.max_row, start_column=1, end_row=ws.max_row, end_column=n_cols)

    if sql:
        ws.append([sql])
        ws.cell(row=ws.max_row, column=1).font = openpyxl.styles.Font(italic=True)
        if can_merge:
            ws.merge_cells(start_row=ws.max_row, start_column=1, end_row=ws.max_row, end_column=n_cols)

    if question or sql:
        ws.append([])

    if isinstance(rows[0], dict):
        raw_headers = list(rows[0].keys())
        ws.append(rename_columns(raw_headers, raw=raw))
        for r in rows:
            ws.append([r.get(h) for h in raw_headers])
    else:
        for r in rows:
            ws.append(list(r))

    for col_idx, col_cells in enumerate(ws.columns, start=1):
        width = max((len(str(c.value or "")) for c in col_cells), default=10)
        ws.column_dimensions[openpyxl.utils.get_column_letter(col_idx)].width = min(width + 4, 60)

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    fname = f"nlq_export_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.xlsx"
    return StreamingResponse(
        buf,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.get("/export/csv")
async def export_csv(raw: bool = False):
    question, _sql, rows = _get_export_data()
    csv_text = export_csv_logic(question, rows, raw=raw)
    fname = f"nlq_export_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.csv"
    return StreamingResponse(
        io.BytesIO(csv_text.encode("utf-8")),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.get("/export/docx")
async def export_docx_endpoint(raw: bool = False, analysis: bool = False):
    question, sql, rows = _get_export_data()

    analysis_text = None
    if analysis:
        stats = compute_stats(rows)
        try:
            prompt = build_analysis_prompt(question, sql or "(no SQL recorded)", stats, rows)
            analysis_text = _llm_generate(prompt)
        except Exception as exc:
            logger.warning("[export/docx] LLM narration unavailable (%s) — using raw stats instead", exc)
            analysis_text = stats

    docx_bytes = export_docx(question, sql or "", rows, analysis_text=analysis_text, raw=raw)
    fname = f"nlq_export_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.docx"
    return StreamingResponse(
        io.BytesIO(docx_bytes),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("routes:app", host="0.0.0.0", port=8000, reload=True)
