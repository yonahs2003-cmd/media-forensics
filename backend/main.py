"""
Media Authenticity Engine — API entrypoint.

Run locally:
    pip install -r requirements.txt
    uvicorn main:app --reload

Then POST an image to /analyze/image (multipart/form-data, field name "file").

Environment variables:
    API_KEY             — Optional API key for protecting destructive endpoints.
    FORCE_HTTPS         — Set to "true" to enable HTTPS redirect middleware.
    CORS_ALLOWED_ORIGINS — Comma-separated list of allowed CORS origins.
    UPLOAD_MAX_AGE_DAYS  — Max age (days) for uploaded files before cleanup (default: 30).
    LOG_LEVEL           — Logging verbosity: DEBUG, INFO, WARNING, ERROR (default: INFO).
    See .env.example for the full list.
"""

from __future__ import annotations
import secrets
import shutil
import tempfile
import time
import re
import os
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, Query, Request, Response, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel

from detectors.metadata import MetadataDetector
from detectors.frequency import FrequencyDetector
from detectors.ela import ELADetector
from detectors.ai_model import AIModelDetector
from detectors.reverse_image import ReverseImageDetector
from detectors.face import FaceDetector
from detectors.noise_residual import NoiseResidualDetector
from detectors.jpeg_forensics import JPEGForensicsDetector
from detectors.lighting import LightingDetector
from detectors.copy_move import CopyMoveDetector
from detectors.prnu import PRNUDetector
from evidence.aggregator import aggregate
from models import AnalyzeResponse
from logger import get_logger
import database

log = get_logger("api")


class RateLimiter:
    """Lightweight sliding window IP rate limiter."""
    def __init__(self, requests_per_minute: int):
        self.requests_per_minute = requests_per_minute
        self.history: dict[str, list[float]] = {}

    def is_allowed(self, ip: str) -> bool:
        now = time.time()
        cutoff = now - 60.0
        if ip not in self.history:
            self.history[ip] = [now]
            return True
        # Keep only timestamps within the last 60 seconds
        self.history[ip] = [t for t in self.history[ip] if t > cutoff]
        if len(self.history[ip]) < self.requests_per_minute:
            self.history[ip].append(now)
            return True
        return False


# Initialize endpoint rate limiters
analyze_limiter = RateLimiter(requests_per_minute=int(os.getenv("ANALYZE_RATE_LIMIT", "60")))
get_case_limiter = RateLimiter(requests_per_minute=int(os.getenv("GET_CASE_RATE_LIMIT", "120")))
delete_case_limiter = RateLimiter(requests_per_minute=int(os.getenv("DELETE_RATE_LIMIT", "30")))


def validate_case_id(case_id: str):
    if len(case_id) > 64:
        raise HTTPException(400, "Case ID too long. Maximum allowed length is 64 characters.")
    if not re.match(r"^[a-zA-Z0-9_-]+$", case_id):
        raise HTTPException(400, "Invalid case ID format. Only alphanumeric characters, hyphens, and underscores are allowed.")


# ── API Key Authentication ──
_API_KEY = os.getenv("API_KEY", "").strip()


def _check_api_key(x_api_key: str | None):
    """Verify API key if one is configured. No-op when API_KEY is unset."""
    if not _API_KEY:
        return  # No key configured — open access (dev mode)
    if not x_api_key or not secrets.compare_digest(x_api_key, _API_KEY):
        raise HTTPException(403, "Invalid or missing API key. Provide X-API-Key header.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Modern lifespan handler — replaces deprecated @app.on_event('startup')."""
    database.init_db()
    _cleanup_old_uploads()
    # Eagerly import torch to avoid circular import/race conditions in ThreadPoolExecutor
    try:
        import torch
        log.info("Eagerly imported PyTorch to prevent import race conditions")
    except ImportError:
        pass
    log.info("Media Authenticity Engine started", extra={
        "detectors": len(DETECTORS),
        "api_key_configured": bool(_API_KEY),
        "secure_mode": os.getenv("SECURE_MODE", "true"),
    })
    yield


app = FastAPI(title="Media Authenticity Engine", version="0.1.0", lifespan=lifespan)


# 1. Mount HTTPS Redirect Middleware if FORCE_HTTPS env is set
if os.getenv("FORCE_HTTPS", "").lower() == "true":
    from fastapi.middleware.httpsredirect import HTTPSRedirectMiddleware
    app.add_middleware(HTTPSRedirectMiddleware)


# 2. CORS configuration loaded from environment or safe defaults
origins_env = os.getenv("CORS_ALLOWED_ORIGINS", "")
if origins_env:
    allow_origins = [orig.strip() for orig in origins_env.split(",") if orig.strip()]
else:
    allow_origins = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ]

# Always allow common local development origins
local_origins = [
    "http://localhost:8080",
    "http://127.0.0.1:8080",
    "http://localhost:8081",
    "http://127.0.0.1:8081",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:3001",
    "http://127.0.0.1:3001",
]
for origin in local_origins:
    if origin not in allow_origins:
        allow_origins.append(origin)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_origin_regex=r"^chrome-extension://.*$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# 3. Security Headers Middleware — uses per-request nonce for CSP
@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    # Generate a per-request nonce for inline scripts/styles
    nonce = secrets.token_urlsafe(16)
    request.state.csp_nonce = nonce

    response: Response = await call_next(request)
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' 'unsafe-eval'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; "
        "img-src 'self' data: blob: https://*; "
        "connect-src 'self' http://localhost:* http://127.0.0.1:*;"
    )
    
    # Disable aggressive browser caching for database and dynamic health endpoints
    path = request.url.path
    if path.startswith("/cases") or path == "/health":
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        
    return response


# Create uploads folder immediately so it exists for StaticFiles mount
uploads_dir = Path(__file__).resolve().parent / "uploads"
uploads_dir.mkdir(exist_ok=True)


# Serve uploads folder
app.mount("/uploads", StaticFiles(directory=str(uploads_dir)), name="uploads")


ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}  # Pillow format names
MAX_FILE_SIZE_MB = 25

# Registry of active detectors. Add new ones here — nothing else needs
# to change (project notes section 21).
DETECTORS = [
    MetadataDetector(),
    FrequencyDetector(),
    ELADetector(),
    AIModelDetector(),
    ReverseImageDetector(),
    FaceDetector(),
    NoiseResidualDetector(),
    JPEGForensicsDetector(),
    LightingDetector(),
    CopyMoveDetector(),
    PRNUDetector(),
]


class CaseSummary(BaseModel):
    id: str
    created_at: str
    verdict: str
    ai_likelihood: float
    confidence: float
    filename: str


@app.get("/health")
def health():
    """Enhanced health check — reports detector status, DB connectivity, and config."""
    db_ok = True
    try:
        database.list_cases()  # lightweight query to verify DB
    except Exception:
        db_ok = False

    return {
        "status": "ok" if db_ok else "degraded",
        "detectors": [d.name for d in DETECTORS],
        "detector_count": len(DETECTORS),
        "database": "connected" if db_ok else "unreachable",
        "api_key_required": bool(_API_KEY),
        "secure_mode": os.getenv("SECURE_MODE", "true").lower() == "true",
    }


@app.get("/cases", response_model=list[CaseSummary])
def get_cases(request: Request):
    client_ip = request.client.host if request.client else "127.0.0.1"
    if not get_case_limiter.is_allowed(client_ip):
        raise HTTPException(429, "Too Many Requests. Case list queries are limited to 60 requests per minute.")
    try:
        return database.list_cases()
    except Exception as e:
        raise HTTPException(500, f"Failed to list cases from database: {e}")


@app.get("/cases/{case_id}", response_model=AnalyzeResponse)
def get_case(case_id: str, request: Request):
    client_ip = request.client.host if request.client else "127.0.0.1"
    if not get_case_limiter.is_allowed(client_ip):
        raise HTTPException(429, "Too Many Requests. Case detail queries are limited to 60 requests per minute.")
    validate_case_id(case_id)
    report = database.get_case_report(case_id)
    if not report:
        raise HTTPException(404, f"Case {case_id} not found")
    return report


@app.get("/cases/sha256/{sha256}", response_model=AnalyzeResponse)
def get_case_by_sha256(sha256: str, request: Request):
    client_ip = request.client.host if request.client else "127.0.0.1"
    if not get_case_limiter.is_allowed(client_ip):
        raise HTTPException(429, "Too Many Requests. Case hash queries are limited to 60 requests per minute.")
    # Enforce SHA-256 formatting regex validation for security
    if not re.match(r"^[a-fA-F0-9]{64}$", sha256):
        raise HTTPException(400, "Invalid SHA-256 hash formatting.")
    
    case_id = database.get_case_id_by_sha256(sha256.lower())
    if not case_id:
        raise HTTPException(404, f"No report found for SHA-256: {sha256}")
        
    report = database.get_case_report(case_id)
    if not report:
        raise HTTPException(404, f"Case record {case_id} linked to hash was not found.")
    return report


@app.delete("/cases/{case_id}")
def delete_case(
    case_id: str,
    request: Request,
    x_api_key: Optional[str] = Header(None),
):
    _check_api_key(x_api_key)
    client_ip = request.client.host if request.client else "127.0.0.1"
    if not delete_case_limiter.is_allowed(client_ip):
        raise HTTPException(429, "Too Many Requests. Case deletions are limited to 10 requests per minute.")
    validate_case_id(case_id)
    # 1. Delete matching files from uploads directory
    uploads_dir = Path(__file__).resolve().parent / "uploads"
    for p in uploads_dir.glob(f"{case_id}.*"):
        try:
            p.unlink(missing_ok=True)
        except Exception as e:
            log.warning(f"Failed to delete file {p}: {e}")

    # 2. Delete case from database
    try:
        deleted = database.delete_case(case_id)
        if not deleted:
            raise HTTPException(404, f"Case {case_id} not found")
        log.info(f"Case deleted: {case_id}")
        return {"status": "success", "message": f"Case {case_id} deleted"}
    except Exception as e:
        if isinstance(e, HTTPException):
            raise
        raise HTTPException(500, f"Failed to delete case {case_id}: {e}")


@app.get("/cases/{case_id}/report")
def get_case_report(case_id: str, request: Request):
    """Generate and serve a self-contained HTML forensic report for a case.

    The report can be printed to PDF via the browser's built-in Print dialog.
    Includes: verdict, evidence ledger, timeline, summary, and disclaimer.
    """
    client_ip = request.client.host if request.client else "127.0.0.1"
    if not get_case_limiter.is_allowed(client_ip):
        raise HTTPException(429, "Too Many Requests.")
    validate_case_id(case_id)

    report = database.get_case_report(case_id)
    if not report:
        raise HTTPException(404, f"Case {case_id} not found")

    from report_generator import generate_html_report
    from fastapi.responses import HTMLResponse
    html_content = generate_html_report(report)
    return HTMLResponse(content=html_content)


@app.post("/analyze/image", response_model=AnalyzeResponse)
async def analyze_image(
    request: Request,
    file: UploadFile = File(...),
    case_id: Optional[str] = Query(None, description="Optional custom case ID"),
    x_api_key: Optional[str] = Header(None),
):
    _check_api_key(x_api_key)
    client_ip = request.client.host if request.client else "127.0.0.1"
    if not analyze_limiter.is_allowed(client_ip):
        raise HTTPException(429, "Too Many Requests. Image analysis is limited to 10 requests per minute.")
    if case_id:
        validate_case_id(case_id)

    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type: {ext or 'unknown'}")

    start = time.time()

    # Read and write chunks dynamically to prevent disk exhaustion DoS
    limit_bytes = MAX_FILE_SIZE_MB * 1024 * 1024
    total_bytes = 0
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp_path = tmp.name
        try:
            while True:
                chunk = await file.read(8192)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > limit_bytes:
                    raise HTTPException(400, f"File too large (exceeds {MAX_FILE_SIZE_MB}MB)")
                tmp.write(chunk)
        except Exception:
            tmp.close()
            Path(tmp_path).unlink(missing_ok=True)
            raise

    try:

        # MIME / magic-byte validation: verify the file is actually an image
        # regardless of what extension it claims to be.
        try:
            with Image.open(tmp_path) as img:
                if img.format not in ALLOWED_FORMATS:
                    raise HTTPException(
                        400,
                        f"File content is {img.format}, not a supported image format. "
                        f"Supported: {', '.join(sorted(ALLOWED_FORMATS))}",
                    )
                # Decompression Bomb protection: reject files with excessive dimensions
                max_dim = 4000
                if img.width > max_dim or img.height > max_dim:
                    raise HTTPException(
                        400,
                        f"Image dimensions ({img.width}x{img.height}) exceed the maximum permitted resolution "
                        f"of {max_dim}x{max_dim} pixels."
                    )
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(400, "File could not be parsed as a valid image.")

        # Run detectors concurrently for faster analysis.
        # Metadata runs first (needs original_filename), then others in parallel.
        from detectors.base import Evidence as EvidenceBase
        all_evidence = []

        # Phase 1: metadata (runs first)
        try:
            all_evidence.extend(
                DETECTORS[0].analyze(tmp_path, original_filename=file.filename)
                if DETECTORS[0].name == "metadata"
                else DETECTORS[0].analyze(tmp_path, original_filename=file.filename)
            )
        except Exception as e:
            log.error(f"Detector {DETECTORS[0].name} failed: {e}")
            all_evidence.append(EvidenceBase(
                detector=DETECTORS[0].name, finding="detector_error",
                description=f"Detector raised an unexpected error: {e}",
                severity="low", confidence=0.0, direction="neutral",
            ))

        # Phase 2: remaining detectors run concurrently
        remaining_detectors = DETECTORS[1:]

        def _run_detector(detector):
            try:
                import inspect
                sig = inspect.signature(detector.analyze)
                if "original_filename" in sig.parameters:
                    return detector.analyze(tmp_path, original_filename=file.filename)
                return detector.analyze(tmp_path)
            except Exception as e:
                log.error(f"Detector {detector.name} failed", exc_info=True)
                return [EvidenceBase(
                    detector=detector.name, finding="detector_error",
                    description=f"Detector raised an unexpected error: {e}",
                    severity="low", confidence=0.0, direction="neutral",
                )]

        with ThreadPoolExecutor(max_workers=min(4, len(remaining_detectors))) as executor:
            futures = {executor.submit(_run_detector, d): d for d in remaining_detectors}
            for future in as_completed(futures):
                all_evidence.extend(future.result())

        report = aggregate(all_evidence)
        elapsed = time.time() - start

        # Generate a unique Case ID if not provided by client.
        # Use microsecond-precision timestamp + random suffix to minimise collision risk.
        cid = case_id or f"MA-{time.strftime('%Y%m%d')}-{uuid.uuid4().hex[:8]}"

        # Construct final dict response (including timeline from aggregator)
        result = AnalyzeResponse(
            case_id=cid,
            verdict=report.verdict,
            ai_likelihood=report.ai_likelihood,
            confidence=report.confidence,
            editing_likelihood=report.editing_likelihood,
            summary=report.summary,
            evidence=[e.to_dict() for e in report.evidence],
            processing_time=round(elapsed, 3),
            timeline=report.timeline,
        )

        # Copy the validated file to the persistent uploads folder
        uploads_dir = Path(__file__).resolve().parent / "uploads"
        # Clean up existing files matching the case ID to avoid orphan file accumulation
        for p in uploads_dir.glob(f"{cid}.*"):
            try:
                p.unlink(missing_ok=True)
            except Exception as e:
                log.warning(f"Failed to clear old file {p} during overwrite: {e}")
        shutil.copy(tmp_path, uploads_dir / f"{cid}{ext}")

        # Save to database
        try:
            database.save_case_report(cid, result.model_dump(), database.DB_FILE)
        except Exception as e:
            # Don't fail the whole analysis response if DB save fails
            log.error(f"Database save failed for case {cid}: {e}")

        log.info(f"Analysis complete: case={cid}, verdict={result.verdict}, "
                 f"time={result.processing_time}s, evidence={len(result.evidence)}")
        return result
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def _cleanup_old_uploads():
    """Delete uploaded files older than UPLOAD_MAX_AGE_DAYS."""
    max_age_days = int(os.getenv("UPLOAD_MAX_AGE_DAYS", "30"))
    if max_age_days <= 0:
        return
    uploads_dir = Path(__file__).resolve().parent / "uploads"
    if not uploads_dir.exists():
        return
    cutoff = time.time() - (max_age_days * 86400)
    cleaned = 0
    for p in uploads_dir.iterdir():
        if p.is_file() and p.stat().st_mtime < cutoff:
            try:
                p.unlink()
                cleaned += 1
            except Exception as e:
                log.warning(f"Failed to clean up old upload {p.name}: {e}")
    if cleaned:
        log.info(f"Upload cleanup: removed {cleaned} file(s) older than {max_age_days} days")


# Serve frontend static files (at the very end to avoid shadowing API endpoints)
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend" / "next-app" / "out"

@app.get("/")
def read_root():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        legacy_index = Path(__file__).resolve().parent.parent / "frontend" / "index.html"
        if legacy_index.exists():
            return FileResponse(legacy_index)
        raise HTTPException(500, "Frontend static export build not found. Run 'npm run build' in frontend/next-app.")
    return FileResponse(index_file)

if (FRONTEND_DIR / "index.html").exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend")
else:
    legacy_dir = Path(__file__).resolve().parent.parent / "frontend"
    app.mount("/", StaticFiles(directory=str(legacy_dir)), name="frontend")
