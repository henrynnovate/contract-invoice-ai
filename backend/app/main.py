from fastapi import FastAPI
from app.api.documents import router as documents_router
from app.api.usage import router as usage_router
from app.api.reviews import router as reviews_router
from pathlib import Path
from fastapi.responses import FileResponse

app = FastAPI(
    title="Contract & Invoice AI",
    description="AI-powered document verification system",
    version="1.0.0"
)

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


