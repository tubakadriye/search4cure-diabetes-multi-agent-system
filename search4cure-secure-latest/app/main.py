from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, UploadFile, File, Request, HTTPException, Depends, Response
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import UploadFile as StarletteUploadFile
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from redis.asyncio import Redis
from sqlalchemy import func, select
from sqlalchemy.orm import joinedload
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.config import (
    BASE_DIR, UPLOAD_DIR, PAGE_DIR, MAX_UPLOAD_MB, MAX_UPLOAD_FILES,
    MAX_IMAGE_PIXELS, COOKIE_SECURE, SESSION_COOKIE_NAME, SESSION_TTL_HOURS,
    REDIS_URL, PUBLIC_ORIGIN, ALLOWED_HOSTS, APP_ENV, OIDC_ENABLED,
    LOCAL_PASSWORD_LOGIN_ENABLED, validate_runtime_config,
)
from app.db.session import init_db, get_db, get_db_readonly
from app.db.security_migrations import apply_owner_rls
from app.db.models import (
    Review, User, AuthSession, ArticlePage, IngestionJob, AuditEvent, Document,
    ResearchProject, ResearchStudy,
)
from app.ingestion.pipeline import (
    ingest_pdf_bytes, ingest_image_bytes, ingest_tabular_bytes,
    search_arxiv_pdf_bytes, search_pmc_pdf_bytes,
)
from app.services.retrieval import get_dataset_schema
from app.services.literature_synthesis import run_literature_synthesis
from app.agents.coordinator import (
    run_coordinator, delete_agent_session, purge_expired_agent_sessions,
    close_agent_session_service,
)
from app.security.bootstrap import bootstrap_admin
from app.security.passwords import verify_password
from app.security.oidc import begin_oidc_login, finish_oidc_login
from app.security.audit import record_audit
from app.security.clamav import scan_bytes
from app.security.retention import purge_expired_data
from app.ingestion.queue import enqueue_file
from app.security.sessions import (
    Principal, create_session, require_principal, require_csrf,
    revoke_session,
)
from app.security.rate_limit import (
    enforce_login_rate_limit, clear_login_rate_limit, enforce_api_rate_limit, enforce_ip_rate_limit,
)
from app.security.request_limits import RequestBodyLimitMiddleware
from app.ingestion.file_utils import validate_upload_payload
from app.observability import configure_tracing, metrics_response, record_http_request

logger = logging.getLogger("search4cure")

app = FastAPI(
    title="Search4Cure.AI",
    version="2.1.0",
    description="Private multimodal diabetes research assistant",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
app.mount("/static", StaticFiles(directory=BASE_DIR / "app" / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "app" / "templates")
configure_tracing(app)

app.add_middleware(
    RequestBodyLimitMiddleware,
    upload_limit_bytes=MAX_UPLOAD_MB * 1024 * 1024 + 2 * 1024 * 1024,
    api_limit_bytes=160 * 1024,
)
if ALLOWED_HOSTS:
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    app.state.public_origin = PUBLIC_ORIGIN
    started_at = asyncio.get_running_loop().time()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
            "connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
        )
        response.headers["Cache-Control"] = "no-store"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["X-Permitted-Cross-Domain-Policies"] = "none"
        if COOKIE_SECURE:
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        return response
    finally:
        route = getattr(request.scope.get("route"), "path", "unmatched")
        record_http_request(request.method, route, status_code, asyncio.get_running_loop().time() - started_at)


class LoginPayload(BaseModel):
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1, max_length=1024)


class ChatPayload(BaseModel):
    query: str = Field(default="", max_length=4000)
    image_file_id: str | None = Field(default=None, max_length=36)


class ApprovalPayload(BaseModel):
    answer: str = Field(min_length=1, max_length=30000)


class ImportPayload(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    max_docs: int = Field(default=3, ge=1, le=5)


class ResearchProjectPayload(BaseModel):
    query: str = Field(min_length=5, max_length=2000)
    max_articles: int = Field(default=500, ge=1, le=500)


def _same_origin_or_reject(request: Request) -> None:
    from app.security.origin import origin_tuple
    origin = request.headers.get("origin")
    if not origin:
        raise HTTPException(status_code=403, detail="Origin header required")
    expected = PUBLIC_ORIGIN or f"{request.url.scheme}://{request.headers.get('host', '')}"
    if origin_tuple(origin) is None or origin_tuple(origin) != origin_tuple(expected):
        raise HTTPException(status_code=403, detail="Cross-origin request rejected")
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(status_code=403, detail="Cross-site request rejected")


def _check_mutation(request: Request, principal: Principal) -> None:
    require_csrf(request, principal)


def _safe_exception(exc: Exception, action: str) -> None:
    # Do not echo parser/driver exception messages: they may contain user data or secrets.
    logger.error("%s failed (%s)", action, type(exc).__name__)


async def _retention_loop() -> None:
    """Run scheduled retention from the trusted web control plane, not the ingestion worker."""
    while True:
        try:
            await run_in_threadpool(purge_expired_data)
            await purge_expired_agent_sessions()
        except Exception as exc:
            _safe_exception(exc, "Scheduled retention")
        await asyncio.sleep(24 * 60 * 60)


@app.on_event("startup")
async def startup() -> None:
    validate_runtime_config()
    init_db()
    bootstrap_admin()
    apply_owner_rls()
    with get_db(is_admin=True) as db:
        interrupted_projects = db.scalars(select(ResearchProject).where(
            ResearchProject.status.in_(["queued", "running"])
        )).all()
        for project in interrupted_projects:
            project.status = "interrupted"
            project.error_code = "web_restarted"
        interrupted_studies = db.scalars(select(ResearchStudy).where(
            ResearchStudy.status == "running"
        )).all()
        for study in interrupted_studies:
            study.status = "queued"
    redis_client = Redis.from_url(REDIS_URL, encoding="utf-8", decode_responses=True,
                                  socket_connect_timeout=3, socket_timeout=3)
    await redis_client.ping()
    app.state.redis = redis_client
    app.state.research_tasks = set()
    app.state.retention_task = asyncio.create_task(_retention_loop())


@app.on_event("shutdown")
async def shutdown() -> None:
    retention_task = getattr(app.state, "retention_task", None)
    if retention_task:
        retention_task.cancel()
        try:
            await retention_task
        except asyncio.CancelledError:
            pass
    await close_agent_session_service()
    redis_client = getattr(app.state, "redis", None)
    if redis_client:
        await redis_client.aclose()


@app.get("/health")
def health():
    # Liveness only; intentionally does not expose dependency status or configuration.
    return {"status": "ok"}


@app.get("/internal/metrics")
def metrics(request: Request):
    return metrics_response(request)


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    try:
        require_principal(request)
        return RedirectResponse("/", status_code=303)
    except HTTPException:
        return templates.TemplateResponse(
            request=request,
            name="login.html",
            context={"oidc_enabled": OIDC_ENABLED,
                     "local_login_enabled": LOCAL_PASSWORD_LOGIN_ENABLED},
        )


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    try:
        principal = require_principal(request)
    except HTTPException:
        return RedirectResponse("/login", status_code=303)
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"email": principal.email},
    )


@app.post("/api/auth/login")
async def login(payload: LoginPayload, request: Request, response: Response):
    _same_origin_or_reject(request)
    email = payload.email.strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    await enforce_login_rate_limit(request, email)
    with get_db() as db:
        user = db.scalar(select(User).where(User.email == email))
        password_ok = verify_password(user.password_hash if user else None, payload.password)
        if not LOCAL_PASSWORD_LOGIN_ENABLED or not user or not user.is_active or not password_ok:
            raise HTTPException(status_code=401, detail="Invalid email or password")
        # Rotate all sessions on a successful interactive login to reduce replay exposure.
        stale_session_ids = list(db.scalars(select(AuthSession.id).where(AuthSession.user_id == user.id)).all())
        db.query(AuthSession).filter(AuthSession.user_id == user.id).delete(synchronize_session=False)
    for stale_session_id in stale_session_ids:
        try:
            await delete_agent_session(str(user.id), str(stale_session_id))
        except Exception as exc:
            logger.error("Rotated agent session cleanup failed (%s)", type(exc).__name__)
    token, csrf_token, _expires = create_session(user)
    response.set_cookie(
        key=SESSION_COOKIE_NAME, value=token, httponly=True, secure=COOKIE_SECURE,
        samesite="strict", max_age=SESSION_TTL_HOURS * 3600, path="/",
    )
    await clear_login_rate_limit(request, email)
    with get_db(user_id=user.id, is_admin=user.is_admin) as db:
        record_audit(db, type("P", (), {"user_id": user.id})(), "auth.login", outcome="success", request=request)
    return {"authenticated": True, "email": email, "csrf_token": csrf_token}


@app.get("/auth/oidc/login")
async def oidc_login(request: Request):
    if not OIDC_ENABLED:
        raise HTTPException(404, "OIDC login is not enabled")
    await enforce_ip_rate_limit(request, "oidc-login", limit=12, window_seconds=300)
    return await begin_oidc_login(request)


@app.get("/auth/oidc/callback")
async def oidc_callback(request: Request, code: str | None = None, state: str | None = None):
    if not OIDC_ENABLED:
        raise HTTPException(404, "OIDC login is not enabled")
    await enforce_ip_rate_limit(request, "oidc-callback", limit=30, window_seconds=300)
    return await finish_oidc_login(request, code, state)


@app.get("/api/auth/me")
def who_am_i(principal: Principal = Depends(require_principal)):
    return {"authenticated": True, "email": principal.email, "csrf_token": principal.csrf_token}


@app.post("/api/auth/logout")
async def logout(request: Request, response: Response, principal: Principal = Depends(require_principal)):
    _check_mutation(request, principal)
    revoke_session(principal)
    try:
        await delete_agent_session(str(principal.user_id), str(principal.session_id))
    except Exception as exc:
        logger.error("Logout agent session cleanup failed (%s)", type(exc).__name__)
    response.delete_cookie(SESSION_COOKIE_NAME, path="/", secure=COOKIE_SECURE, httponly=True, samesite="strict")
    return {"authenticated": False}


def _validate_file(file: UploadFile, content: bytes) -> None:
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File exceeds {MAX_UPLOAD_MB} MB limit")
    try:
        validate_upload_payload(file.filename or "upload", content, max_image_pixels=MAX_IMAGE_PIXELS)
    except ValueError as exc:
        raise HTTPException(415, str(exc)) from exc


@app.post("/api/upload")
async def upload_files(
    request: Request,
    principal: Principal = Depends(require_principal),
):
    _check_mutation(request, principal)
    await enforce_api_rate_limit(request, principal, "upload", 10, 60)
    async with request.form(max_files=MAX_UPLOAD_FILES, max_fields=1, max_part_size=1024 * 1024) as form:
        files = form.getlist("files")
        if not files or len(files) > MAX_UPLOAD_FILES or any(not isinstance(f, StarletteUploadFile) for f in files):
            raise HTTPException(413, f"Upload between 1 and {MAX_UPLOAD_FILES} files at a time")
        has_tabular = any(Path(f.filename or "").suffix.lower() in {".csv", ".xlsx", ".xls", ".json"} for f in files)
        if has_tabular and form.get("privacy_attestation") != "deidentified":
            raise HTTPException(400, "Confirm that tabular uploads contain no direct patient identifiers")
        job_ids = []
        total_bytes = 0
        for file in files:
            name = Path(file.filename or "upload").name[:180]
            content = await file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
            total_bytes += len(content)
            _validate_file(file, content)
            if total_bytes > MAX_UPLOAD_MB * 1024 * 1024:
                raise HTTPException(413, f"Combined upload size exceeds {MAX_UPLOAD_MB} MB")
            suffix = Path(name).suffix.lower()
            if suffix in {".csv", ".xlsx", ".xls", ".json"}:
                try:
                    from app.ingestion.privacy_preview import validate_tabular_headers
                    validate_tabular_headers(name, content)
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from None
            try:
                file_type = "pdf" if suffix == ".pdf" else "image" if suffix in {".png", ".jpg", ".jpeg", ".webp"} else "tabular"
                job_id = await enqueue_file(request.app.state.redis, principal.user_id, name, file_type, content)
                job_ids.append(job_id)
                with get_db(user_id=principal.user_id, is_admin=principal.is_admin) as db:
                    record_audit(db, principal, "file.upload_queued", "ingestion_job", job_id, request=request)
            except HTTPException:
                raise
            except Exception as exc:
                _safe_exception(exc, "File upload queue")
                raise HTTPException(503, "Secure ingestion queue is unavailable") from None
            finally:
                await file.close()
        return {"queued": len(job_ids), "job_ids": job_ids}

@app.post("/api/chat")
async def chat(payload: ChatPayload, request: Request, principal: Principal = Depends(require_principal)):
    _check_mutation(request, principal)
    await enforce_api_rate_limit(request, principal, "chat", 12, 60)
    query = payload.query.strip()
    image_file_id = payload.image_file_id
    if not query and not image_file_id:
        raise HTTPException(400, "Please enter a research question")
    if image_file_id:
        try:
            uuid.UUID(image_file_id)
        except ValueError:
            raise HTTPException(400, "Invalid uploaded image reference") from None
        query = f"User uploaded image ID: {image_file_id}. Use ImageAgent image-to-image search. User question: {query or 'Find similar scientific-paper pages and figures.'}"
    session_id = str(principal.session_id)
    user_id = str(principal.user_id)
    try:
        answer = await run_coordinator(query, user_id, session_id, principal.is_admin)
    except Exception as exc:
        _safe_exception(exc, "Coordinator request")
        raise HTTPException(502, "The research service is temporarily unavailable") from None
    finally:
        if image_file_id:
            user_upload_dir = (UPLOAD_DIR / str(principal.user_id)).resolve()
            for candidate in user_upload_dir.glob(f"{image_file_id}.*"):
                try:
                    safe_path = candidate.resolve()
                    if safe_path.is_relative_to(user_upload_dir):
                        safe_path.unlink(missing_ok=True)
                except OSError:
                    logger.warning("Temporary query image cleanup failed")
    with get_db(user_id=principal.user_id, is_admin=principal.is_admin) as db:
        review = Review(owner_user_id=principal.user_id, user_id=user_id,
                       session_id=session_id, query=query, draft_answer=answer)
        db.add(review)
        db.flush()
        review_id = str(review.id)
        record_audit(db, principal, "research.search", "review", review_id, request=request)
    return {"answer": answer, "review_id": review_id}


@app.post("/api/image-query")
async def image_query(request: Request, file: UploadFile = File(...), principal: Principal = Depends(require_principal)):
    _check_mutation(request, principal)
    await enforce_api_rate_limit(request, principal, "image-query", 20, 60)
    try:
        content = await file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
        _validate_file(file, content)
        await run_in_threadpool(scan_bytes, content)
        suffix = Path(file.filename or "query.png").suffix.lower()
        if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
            raise HTTPException(415, "Upload PNG, JPG, JPEG or WEBP image")
    finally:
        await file.close()
    import time
    cutoff = time.time() - 24 * 60 * 60
    user_upload_dir = (UPLOAD_DIR / str(principal.user_id)).resolve()
    if user_upload_dir.is_relative_to(UPLOAD_DIR.resolve()) and user_upload_dir.exists():
        for old_file in user_upload_dir.iterdir():
            try:
                if old_file.is_file() and old_file.stat().st_mtime < cutoff:
                    old_file.unlink(missing_ok=True)
            except OSError:
                continue
    file_id = str(uuid.uuid4())
    user_upload_dir = (UPLOAD_DIR / str(principal.user_id)).resolve()
    if not user_upload_dir.is_relative_to(UPLOAD_DIR.resolve()):
        raise HTTPException(400, "Invalid user storage scope")
    user_upload_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = user_upload_dir / f"{file_id}{suffix}"
    path.write_bytes(content)
    path.chmod(0o600)
    with get_db(user_id=principal.user_id, is_admin=principal.is_admin) as db:
        record_audit(db, principal, "image.query_upload", "query_image", file_id, request=request)
    return {"file_id": file_id, "file_name": Path(file.filename or "image").name[:180]}


@app.post("/api/reviews/{review_id}/approve")
async def approve_review(
    review_id: str, payload: ApprovalPayload, request: Request,
    principal: Principal = Depends(require_principal),
):
    _check_mutation(request, principal)
    await enforce_api_rate_limit(request, principal, "review-approve", 30, 60)
    try:
        review_uuid = uuid.UUID(review_id)
    except ValueError:
        raise HTTPException(404, "Review not found") from None
    with get_db(user_id=principal.user_id, is_admin=principal.is_admin) as db:
        review = db.scalar(select(Review).where(
            Review.id == review_uuid,
            Review.user_id == str(principal.user_id),
            Review.session_id == str(principal.session_id),
        ))
        if not review:
            raise HTTPException(404, "Review not found")
        review.approved_answer = payload.answer.strip()
        review.approved = True
        record_audit(db, principal, "review.approve", "review", review_id, request=request)
    return {"status": "approved"}


async def _run_import(kind: str, query: str, max_docs: int, principal: Principal, request: Request):
    fetcher = search_arxiv_pdf_bytes if kind == "arxiv" else search_pmc_pdf_bytes
    sources = await run_in_threadpool(fetcher, query, max_docs)
    jobs = []
    for filename, content, url in sources:
        if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
            continue
        try:
            job_id = await enqueue_file(request.app.state.redis, principal.user_id, filename, "pdf", content, source_url=url)
            jobs.append(job_id)
        except Exception as exc:
            _safe_exception(exc, "Open-access import queue")
    with get_db(user_id=principal.user_id, is_admin=principal.is_admin) as db:
        record_audit(db, principal, "research.import", "ingestion", None, request=request)
    return {"source": kind, "downloaded": len(sources), "queued_jobs": jobs}


@app.post("/api/import/{source}")
async def import_open_research(
    source: str, payload: ImportPayload, request: Request,
    principal: Principal = Depends(require_principal),
):
    _check_mutation(request, principal)
    await enforce_api_rate_limit(request, principal, "import", 3, 300)
    if source not in {"arxiv", "pmc"}:
        raise HTTPException(404, "Source not found")
    try:
        return await _run_import(source, payload.query.strip(), payload.max_docs, principal, request)
    except Exception as exc:
        _safe_exception(exc, "Open-access import")
        raise HTTPException(502, "Research import is temporarily unavailable") from None


@app.get("/api/jobs/{job_id}")
def ingestion_job_status(job_id: str, principal: Principal = Depends(require_principal)):
    try:
        job_uuid = uuid.UUID(job_id)
    except ValueError:
        raise HTTPException(404, "Ingestion job not found") from None
    with get_db_readonly(principal.user_id, principal.is_admin) as db:
        job = db.scalar(select(IngestionJob).where(IngestionJob.id == job_uuid))
        if not job:
            raise HTTPException(404, "Ingestion job not found")
        return {"job_id": str(job.id), "status": job.status, "file_name": job.file_name,
                "result": job.result, "error_code": job.error_code}


@app.get("/api/admin/audit-events")
def audit_events(principal: Principal = Depends(require_principal)):
    if not principal.is_admin:
        raise HTTPException(403, "Administrator permission required")
    with get_db_readonly(principal.user_id, True) as db:
        rows = db.scalars(select(AuditEvent).order_by(AuditEvent.created_at.desc()).limit(200)).all()
        return {"events": [{"created_at": event.created_at.isoformat(), "actor_user_id": str(event.actor_user_id) if event.actor_user_id else None,
                            "action": event.action, "resource_type": event.resource_type,
                            "resource_id": event.resource_id, "outcome": event.outcome,
                            "request_id": event.request_id} for event in rows]}


@app.get("/api/datasets")
def datasets(principal: Principal = Depends(require_principal)):
    return {"datasets": get_dataset_schema(principal.user_id, principal.is_admin)}


def _research_project_json(project: ResearchProject, studies: list[ResearchStudy] | None = None) -> dict:
    try:
        summary = json.loads(project.summary) if project.summary else None
    except (TypeError, json.JSONDecodeError):
        summary = {"summary": project.summary}
    result = {
        "project_id": str(project.id),
        "query": project.research_question,
        "status": project.status,
        "progress_done": project.progress_done,
        "progress_total": project.progress_total,
        "summary": summary,
        "evidence_gaps": project.evidence_gaps or [],
        "error_code": project.error_code,
        "created_at": project.created_at.isoformat() if project.created_at else None,
        "updated_at": project.updated_at.isoformat() if project.updated_at else None,
    }
    if studies is not None:
        result["studies"] = [{
            "study_id": str(study.id),
            "document_id": str(study.document_id),
            "title": study.document.source_name,
            "source_url": study.document.source_url,
            "status": study.status,
            "error_code": study.error_code,
            "analysis": study.analysis,
        } for study in studies]
    return result


def _schedule_literature_synthesis(request: Request, project_id: uuid.UUID, owner_user_id: uuid.UUID) -> None:
    tasks = getattr(request.app.state, "research_tasks", None)
    if tasks is None:
        tasks = set()
        request.app.state.research_tasks = tasks
    task = asyncio.create_task(run_literature_synthesis(project_id, owner_user_id))
    tasks.add(task)
    task.add_done_callback(tasks.discard)


@app.post("/api/research/projects")
async def start_literature_synthesis(
    payload: ResearchProjectPayload,
    request: Request,
    principal: Principal = Depends(require_principal),
):
    _check_mutation(request, principal)
    query = payload.query.strip()
    if len(query) < 5:
        raise HTTPException(422, "Enter a more specific research question")

    # Do not consume the expensive-job quota for a request that cannot run yet.
    # Earlier no-indexed-PDF 409 responses were counted and quickly turned into 429s.
    with get_db_readonly(principal.user_id, principal.is_admin) as db:
        document_ids = db.scalars(
            select(Document.id)
            .where(Document.owner_user_id == principal.user_id,
                   Document.source_type == "pdf",
                   Document.pages.any())
            .order_by(Document.created_at.desc())
            .limit(payload.max_articles)
        ).all()
    if not document_ids:
        raise HTTPException(
            409,
            "No indexed PDF articles found yet. Import or upload PDFs, wait until each ingestion job says completed, then retry."
        )

    await enforce_api_rate_limit(request, principal, "literature-synthesis", 3, 300)
    with get_db(user_id=principal.user_id, is_admin=principal.is_admin) as db:
        documents = db.scalars(
            select(Document)
            .where(Document.id.in_(document_ids), Document.owner_user_id == principal.user_id)
            .order_by(Document.created_at.desc())
        ).all()
        if not documents:
            raise HTTPException(409, "No indexed PDF articles found. Import or upload PDFs and wait for ingestion to complete first.")
        project = ResearchProject(
            owner_user_id=principal.user_id,
            research_question=query,
            status="queued",
            progress_total=len(documents),
            progress_done=0,
        )
        db.add(project)
        db.flush()
        for document in documents:
            db.add(ResearchStudy(owner_user_id=principal.user_id,
                                 project_id=project.id, document_id=document.id, status="queued"))
        db.flush()
        project_id = project.id
        record_audit(db, principal, "research.synthesis_started", "research_project", str(project_id), request=request)

    _schedule_literature_synthesis(request, project_id, principal.user_id)
    return {"project_id": str(project_id), "status": "queued", "progress_total": len(documents),
            "message": "Analysis queued. It processes indexed papers sequentially; large libraries may take a long time."}


@app.get("/api/research/projects")
def list_literature_syntheses(principal: Principal = Depends(require_principal)):
    with get_db_readonly(principal.user_id, principal.is_admin) as db:
        projects = db.scalars(
            select(ResearchProject)
            .where(ResearchProject.owner_user_id == principal.user_id)
            .order_by(ResearchProject.created_at.desc())
            .limit(50)
        ).all()
        return {"projects": [_research_project_json(project) for project in projects]}


@app.get("/api/research/projects/{project_id}")
def get_literature_synthesis(
    project_id: str,
    include_studies: bool = True,
    principal: Principal = Depends(require_principal),
):
    try:
        project_uuid = uuid.UUID(project_id)
    except ValueError:
        raise HTTPException(404, "Research project not found") from None
    with get_db_readonly(principal.user_id, principal.is_admin) as db:
        project = db.scalar(select(ResearchProject).where(
            ResearchProject.id == project_uuid,
            ResearchProject.owner_user_id == principal.user_id,
        ))
        if project is None:
            raise HTTPException(404, "Research project not found")
        studies = None
        if include_studies:
            studies = db.scalars(
                select(ResearchStudy)
                .options(joinedload(ResearchStudy.document))
                .where(ResearchStudy.project_id == project_uuid,
                       ResearchStudy.owner_user_id == principal.user_id)
                .order_by(ResearchStudy.created_at, ResearchStudy.id)
            ).unique().all()
        return _research_project_json(project, studies)


@app.post("/api/research/projects/{project_id}/resume")
async def resume_literature_synthesis(
    project_id: str,
    request: Request,
    principal: Principal = Depends(require_principal),
):
    _check_mutation(request, principal)
    await enforce_api_rate_limit(request, principal, "literature-synthesis-resume", 3, 300)
    try:
        project_uuid = uuid.UUID(project_id)
    except ValueError:
        raise HTTPException(404, "Research project not found") from None
    with get_db(user_id=principal.user_id, is_admin=principal.is_admin) as db:
        project = db.scalar(select(ResearchProject).where(
            ResearchProject.id == project_uuid,
            ResearchProject.owner_user_id == principal.user_id,
        ))
        if project is None:
            raise HTTPException(404, "Research project not found")
        if project.status not in {"interrupted", "failed", "completed_with_errors"}:
            raise HTTPException(409, "Only interrupted or partially failed reviews can be resumed")
        pending = db.scalars(select(ResearchStudy).where(
            ResearchStudy.project_id == project_uuid,
            ResearchStudy.owner_user_id == principal.user_id,
            ResearchStudy.status != "completed",
        )).all()
        if not pending:
            raise HTTPException(409, "This review has no unfinished study rows")
        for study in pending:
            study.status = "queued"
            study.error_code = None
        project.status = "queued"
        project.error_code = None
        project.summary = None
        project.progress_done = db.scalar(select(func.count()).select_from(ResearchStudy).where(
            ResearchStudy.project_id == project_uuid,
            ResearchStudy.owner_user_id == principal.user_id,
            ResearchStudy.status == "completed",
        )) or 0
    _schedule_literature_synthesis(request, project_uuid, principal.user_id)
    return {"project_id": str(project_uuid), "status": "queued", "message": "Review resumed from unfinished paper rows."}


@app.get("/api/research/projects/{project_id}/export.csv")
def export_literature_synthesis_csv(
    project_id: str,
    principal: Principal = Depends(require_principal),
):
    try:
        project_uuid = uuid.UUID(project_id)
    except ValueError:
        raise HTTPException(404, "Research project not found") from None
    with get_db_readonly(principal.user_id, principal.is_admin) as db:
        project = db.scalar(select(ResearchProject).where(
            ResearchProject.id == project_uuid,
            ResearchProject.owner_user_id == principal.user_id,
        ))
        if project is None:
            raise HTTPException(404, "Research project not found")
        studies = db.scalars(
            select(ResearchStudy)
            .options(joinedload(ResearchStudy.document))
            .where(ResearchStudy.project_id == project_uuid,
                   ResearchStudy.owner_user_id == principal.user_id)
            .order_by(ResearchStudy.created_at, ResearchStudy.id)
        ).unique().all()

    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["research_question", "title", "source_url", "external_id", "status",
                     "population", "study_design", "sample_size", "intervention_or_exposure",
                     "comparator", "outcomes", "key_findings", "limitations", "relevance_score",
                     "relevance_reason", "evidence_citations", "evidence_quotes"])
    for study in studies:
        analysis = study.analysis or {}
        evidence = analysis.get("evidence", []) if isinstance(analysis, dict) else []
        writer.writerow([
            project.research_question,
            study.document.source_name,
            study.document.source_url or "",
            study.document.external_id or "",
            study.status,
            analysis.get("population", "") if isinstance(analysis, dict) else "",
            analysis.get("study_design", "") if isinstance(analysis, dict) else "",
            analysis.get("sample_size", "") if isinstance(analysis, dict) else "",
            analysis.get("intervention_or_exposure", "") if isinstance(analysis, dict) else "",
            analysis.get("comparator", "") if isinstance(analysis, dict) else "",
            analysis.get("outcomes", "") if isinstance(analysis, dict) else "",
            " | ".join(analysis.get("key_findings", [])) if isinstance(analysis, dict) else "",
            " | ".join(analysis.get("limitations", [])) if isinstance(analysis, dict) else "",
            analysis.get("relevance_score", "") if isinstance(analysis, dict) else "",
            analysis.get("relevance_reason", "") if isinstance(analysis, dict) else "",
            " | ".join(item.get("citation", "") for item in evidence),
            " | ".join(item.get("quote", "") for item in evidence),
        ])
    csv_content = "\ufeff" + buffer.getvalue()
    filename = f"search4cure-research-{project_uuid}.csv"
    return StreamingResponse(
        iter([csv_content]), media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/pages/{page_id}")
def get_page(page_id: str, principal: Principal = Depends(require_principal)):
    try:
        page_uuid = uuid.UUID(page_id)
    except ValueError:
        raise HTTPException(404, "Page not found") from None
    with get_db_readonly(principal.user_id, principal.is_admin) as db:
        page = db.get(ArticlePage, page_uuid)
        if not page:
            raise HTTPException(404, "Page not found")
        doc = page.document
        return {"title": doc.source_name, "page_number": page.page_number,
                "text": (page.page_text or "")[:10000], "source_url": doc.source_url,
                "image_url": f"/api/pages/{page.id}/image" if page.image_path else None}


@app.get("/api/pages/{page_id}/image")
def get_page_image(page_id: str, principal: Principal = Depends(require_principal)):
    try:
        page_uuid = uuid.UUID(page_id)
    except ValueError:
        raise HTTPException(404, "Image not found") from None
    with get_db_readonly(principal.user_id, principal.is_admin) as db:
        page = db.get(ArticlePage, page_uuid)
        if not page or not page.image_path:
            raise HTTPException(404, "Image not found")
        image_path = Path(page.image_path).resolve()
        if not image_path.is_relative_to(PAGE_DIR.resolve()) or not image_path.is_file():
            raise HTTPException(404, "Image not found")
    return FileResponse(image_path, media_type="image/png", headers={"Cache-Control": "private, no-store"})
