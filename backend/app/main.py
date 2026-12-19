from fastapi import FastAPI
from app.api.documents import router as documents_router

app = FastAPI(
    title="Contract & Invoice AI",
    description="AI-powered document verification system",
    version="1.0.0"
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