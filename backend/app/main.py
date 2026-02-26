"""
FastAPI main application entry point.
AI-Powered SME Credit Risk Intelligence & Early Warning Engine.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes import scoring, portfolio, alerts, auth
from app.models.ml_model import train_model

app = FastAPI(
    title="SME Credit Risk Intelligence Engine",
    description="AI-powered credit risk scoring, explainability, and early warning system for SME portfolios",
    version="1.0.0",
)

# CORS — allow Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount routers
app.include_router(scoring.router)
app.include_router(portfolio.router)
app.include_router(alerts.router)
app.include_router(auth.router)


@app.on_event("startup")
async def startup():
    """Train ML model on startup if not already trained."""
    print("🚀 Training ML model...")
    train_model()
    print("✅ Model ready. API is live.")


@app.get("/")
async def root():
    return {
        "service": "SME Credit Risk Intelligence Engine",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health")
async def health():
    return {"status": "healthy"}
