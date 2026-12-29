import logging
import time
from uuid import uuid4

from fastapi import FastAPI, Request
from app.api.documents import router as documents_router
from app.api.usage import router as usage_router
from app.api.reviews import router as reviews_router
from pathlib import Path
from fastapi.responses import FileResponse
from app.services.request_context import request_id

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Contract & Invoice AI",
    description="AI-powered document verification system",
    version="1.0.0"
)


@app.middleware("http")
async def log_document_request(request: Request, call_next):
    if request.url.path not in {"/documents/reconcile", "/documents/analyze-invoice"}:
        return await call_next(request)
    correlation_id = uuid4().hex[:12]
    token = request_id.set(correlation_id)
    started = time.monotonic()
    logger.warning("Document request started: request_id=%s path=%s", correlation_id, request.url.path)
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = correlation_id
        logger.warning(
            "Document request finished: request_id=%s status=%s duration_ms=%s",
            correlation_id, response.status_code, int((time.monotonic() - started) * 1000),
        )
        return response
    except Exception:
        logger.warning(
            "Document request failed unexpectedly: request_id=%s duration_ms=%s",
            correlation_id, int((time.monotonic() - started) * 1000),
        )
        raise
    finally:
        request_id.reset(token)

@app.get("/dashboard", include_in_schema=False)
def dashboard():
    return FileResponse(
        Path(__file__).resolve().parent / "dashboard.html",
        media_type="text/html",
    )


@app.get("/")
def root():
    return {
        "message": "Contract & Invoice AI API is running"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


app.include_router(documents_router)
app.include_router(usage_router)
app.include_router(reviews_router)


