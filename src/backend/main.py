from src.backend.media import router as media_router
from src.backend.inspector import router as inspector_router
from fastapi import FastAPI

app = FastAPI(
    title="VERITAS API",
    description="AI-Powered Digital Trust Platform",
    version="1.0.0"
)

app.include_router(media_router, prefix="/api/media", tags=["Media"])

app.include_router(
    inspector_router,
    prefix="/api/inspect",
    tags=["Image Inspection"]
)

@app.get("/")
def home():
    return {
        "project": "VERITAS",
        "message": "Digital Trust Platform is running!",
        "status": "online"
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }