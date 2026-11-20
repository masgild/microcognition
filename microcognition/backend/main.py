import asyncio
import base64
import binascii
import json
import os
import subprocess
import threading
import time
from contextlib import asynccontextmanager
from urllib.parse import unquote
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Request as HttpRequest
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.components.orchestrator import DEFAULTS, POLICIES, Orchestrator
from backend.components.tool_registry import TOOL_REGISTRY
from backend.goals.api import router as goal_router
from backend.goals.reminders import ReminderWorker, configured_bot
from backend.memory import Memory
from backend.models.runtime import ROOT, Runtime
from backend.schemas.messages import (
    BudgetState,
    DatasetJob,
    DatasetJobCreate,
    DatasetJobStepRequest,
    DocumentManifest,
    ExtractPdfRequest,
    ProgressState,
    Request,
    Settings,
    WorkflowState,
)


@asynccontextmanager
async def lifespan(app):
    runtime = Runtime(DEFAULTS["cpu_threads"])
    app.state.memory = Memory(
        os.environ.get("MICROCOGNITION_DB", ROOT.parent / ".cache/conversations.sqlite")
    )
    app.state.controller = Orchestrator(runtime, memory=app.state.memory)
    app.state.lock = asyncio.Lock()
    app.state.goal_bot = configured_bot()
    worker = ReminderWorker(app.state.memory, app.state.goal_bot)
    worker.thread.start()
    try:
        yield
    finally:
        worker.stop.set()
        await asyncio.to_thread(worker.thread.join)
        app.state.controller.close()
        runtime.llm.close()


app = FastAPI(lifespan=lifespan)
app.include_router(goal_router)
origins = [s for s in os.getenv("MICROCOGNITION_ORIGINS", "").split(",") if s]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "X-Filename", "Authorization"],
)


@app.get("/api/status")
def status():
    return {
        **app.state.controller.runtime.metadata(),
        "defaults": Settings(**DEFAULTS).model_dump(),
        "policies": POLICIES,
    }


@app.get("/api/conversations/{key}")
def read(key: UUID):
    return app.state.memory.read(key)


@app.delete("/api/conversations/{key}")
async def clear(key: UUID):
    async with app.state.lock:
        app.state.memory.clear(key)
    return {"cleared": True}


@app.post("/api/extract-pdf")
async def extract_pdf(request: HttpRequest):
    content_type = (request.headers.get("content-type") or "").lower()
    if "application/json" in content_type:
        body = ExtractPdfRequest.model_validate(await request.json())
        filename = body.filename
        try:
            pdf_bytes = base64.b64decode(body.data_base64, validate=True)
        except (binascii.Error, ValueError) as err:
            raise HTTPException(422, "Invalid base64 PDF payload.") from err
    else:
        raw_name = request.headers.get("x-filename", "document.pdf")
        filename = unquote(raw_name)[:255] or "document.pdf"
        pdf_bytes = await request.body()
    try:
        from backend.components.pdf_pipeline import ingest_pdf
        result = await asyncio.to_thread(ingest_pdf, pdf_bytes, filename, app.state.memory)
    except ValueError as err:
        raise HTTPException(422, str(err)) from err
    except RuntimeError as err:
        raise HTTPException(500, str(err)) from err
    manifest = result["manifest"]
    chunks = result.get("chunks") or []
    preview_text = "\n\n".join(c["text"] for c in chunks[:4])
    return {
        "filename": manifest["filename"],
        "page_count": manifest["pages"],
        "manifest": manifest,
        "chunk_count": len(chunks),
        "cached": result.get("cached", False),
        "ocr_needed": result.get("ocr_needed", False),
        "preview_text": preview_text,
    }


@app.post("/api/dataset-recommend")
async def dataset_recommend(request: HttpRequest):
    payload = await request.json()
    doc_hash = str(payload.get("doc_hash") or "").strip()
    if not doc_hash:
        raise HTTPException(422, "doc_hash is required.")
    total_tokens = int(payload.get("total_tokens") or 40000)
    reserved_tokens = int(payload.get("reserved_tokens") or 4000)
    budget = BudgetState(
        total_tokens=total_tokens,
        reserved_tokens=reserved_tokens,
        remaining_tokens=total_tokens,
    )
    try:
        from backend.components.dataset_runner import recommend_datasets
        recs, updated_budget, cached = await asyncio.to_thread(
            recommend_datasets,
            doc_hash,
            app.state.controller.runtime,
            app.state.memory,
            budget,
        )
    except ValueError as err:
        raise HTTPException(404, str(err)) from err
    return {
        "recommendations": recs,
        "budget": updated_budget.model_dump(),
        "cached": cached,
    }


@app.post("/api/dataset-jobs")
async def create_dataset_job(body: DatasetJobCreate):
    cached = app.state.memory.get_document_cache(body.doc_hash)
    if not cached:
        raise HTTPException(404, "Indexed document not found. Upload the PDF first.")
    manifest = DocumentManifest.model_validate(cached["manifest"])
    job = DatasetJob(
        job_id=str(uuid4()),
        conversation_id=body.conversation_id,
        document=manifest,
        workflow=WorkflowState(
            phase="PLANNED",
            completed_steps=["index", "analyze", "recommend"],
            pending_steps=["preview", "generate_batch", "export"],
            current_step="preview",
            selected_dataset_type=body.selected_dataset_type,
        ),
        progress=ProgressState(
            target_examples=body.target_examples,
            batch_size=body.batch_size,
        ),
        budget=BudgetState(
            total_tokens=body.total_tokens,
            reserved_tokens=body.reserved_tokens,
            remaining_tokens=body.total_tokens,
        ),
        prompt=body.prompt,
        format=body.format,
        recommendations=cached.get("recommendations") or [],
        status="pending",
        updated_at=time.time(),
    )
    kg_data = cached.get("knowledge_graph") or {}
    kg_nodes = kg_data.get("nodes") or {}
    kg_edges = sum(len(n.get("relationships", [])) for n in kg_nodes.values())
    job.knowledge_graph = {
        "status": "complete" if kg_nodes else "empty",
        "nodes": len(kg_nodes),
        "edges": kg_edges,
    }
    job.resources["tokens_remaining"] = job.budget.remaining_tokens
    from backend.components.dataset_runner import create_generation_plan
    job.plan = create_generation_plan(job)
    async with app.state.lock:
        app.state.memory.save_job(job)
    return job.model_dump()


@app.get("/api/dataset-jobs/{conversation_id}")
def get_dataset_job(conversation_id: UUID):
    job = app.state.memory.get_latest_job(conversation_id)
    return {"job": job.model_dump() if job else None}


@app.delete("/api/dataset-jobs/{job_id}")
async def delete_dataset_job(job_id: str):
    async with app.state.lock:
        app.state.memory.delete_job(job_id)
    return {"deleted": True}


@app.post("/api/dataset-jobs/{job_id}/step")
async def step_dataset_job(job_id: str, body: DatasetJobStepRequest):
    async with app.state.lock:
        job = app.state.memory.get_job(job_id)
        if not job:
            raise HTTPException(404, "Dataset job not found.")
        from backend.components.dataset_runner import run_dataset_step
        max_out = body.settings.generator_max_tokens or 640
        updated = await asyncio.to_thread(
            run_dataset_step,
            job,
            body.action,
            app.state.controller,
            app.state.memory,
            max_out,
        )
        return {"job": updated.model_dump()}


@app.get("/api/dataset-jobs/{job_id}/export")
def export_dataset_job(job_id: str):
    job = app.state.memory.get_job(job_id)
    if not job:
        raise HTTPException(404, "Dataset job not found.")
    from backend.components.dataset_runner import export_dataset
    return export_dataset(job)


@app.get("/api/dataset-jobs/{job_id}/quality")
def get_dataset_job_quality(job_id: str):
    job = app.state.memory.get_job(job_id)
    if not job:
        raise HTTPException(404, "Dataset job not found.")
    return {
        "knowledge_graph": job.knowledge_graph,
        "tool_execution": job.tool_execution,
        "dataset_quality": job.dataset_quality,
        "resources": job.resources,
    }


@app.get("/api/knowledge-graph/{doc_hash}")
def get_knowledge_graph(doc_hash: str):
    cached = app.state.memory.get_document_cache(doc_hash)
    if not cached:
        raise HTTPException(404, "Document not found in cache.")
    return cached.get("knowledge_graph") or {"nodes": {}, "edges": 0}


@app.get("/api/tools")
def list_tools():
    return {"tools": TOOL_REGISTRY.list_tools()}


@app.get("/api/email/knowledge/{conversation_id}")
def get_email_knowledge(conversation_id: UUID):
    return {"knowledge": app.state.memory.get_email_knowledge(conversation_id)}


@app.get("/api/email/drafts/{conversation_id}")
def list_email_drafts(conversation_id: UUID):
    return {"drafts": app.state.memory.list_email_drafts(conversation_id)}


@app.get("/api/email/ledger/{conversation_id}")
def get_email_ledger(conversation_id: UUID):
    return {"ledger": app.state.memory.get_email_ledger(conversation_id)}


@app.get("/api/chat/knowledge/{conversation_id}")
def get_chat_knowledge(conversation_id: UUID):
    return {"knowledge": app.state.memory.get_chat_knowledge(conversation_id)}


@app.get("/api/chat/ledger/{conversation_id}")
def get_chat_ledger(conversation_id: UUID):
    return {"ledger": app.state.memory.get_chat_ledger(conversation_id)}


@app.post("/api/turn")
async def turn(body: Request, request: HttpRequest):
    async with app.state.lock:
        stop = threading.Event()
        prior = app.state.memory.read(body.conversation_id)
        job = asyncio.create_task(
            asyncio.to_thread(app.state.controller.run, body, prior, "full", stop)
        )
        try:
            while not job.done():
                if await request.is_disconnected():
                    stop.set()
                await asyncio.wait({job}, timeout=0.1)
            result = await job
            app.state.memory.commit_turn(body.conversation_id, result, cancelled=stop.is_set())
            return result
        except ValueError as err:
            raise HTTPException(422, str(err)) from err
        finally:
            stop.set()
            if not job.done():
                await asyncio.shield(job)


dist = ROOT / "frontend/dist"


if dist.exists():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
