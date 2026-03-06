"""
api.py — FastAPI REST API layer for the sentiment analysis system.

Endpoints
─────────
POST  /analyze           — analyze a single text
POST  /analyze/bulk      — analyze a list of texts
GET   /stats/distribution — sentiment label distribution
GET   /stats/thread/{id} — thread-level rollup
GET   /stats/trends      — time-series sentiment
GET   /stats/topics      — per-topic heatmap data
GET   /stats/recent      — most recently analyzed posts
GET   /dashboard         — serve the live HTML dashboard
GET   /health            — health check
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from config import API_HOST, API_PORT, BASE_DIR
from sentiment_engine import get_engine
from storage import get_storage

# ─────────────────────────────────────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Forum Sentiment Analysis API",
    description="Scalable sentiment analysis engine for discussion forums.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# Request / Response schemas
# ─────────────────────────────────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to analyze")

class BulkItem(BaseModel):
    text: str = Field(..., min_length=1)

class BulkAnalyzeRequest(BaseModel):
    posts: List[BulkItem] = Field(..., min_length=1, max_length=500)

class SentimentResponse(BaseModel):
    label: str
    compound_score: float
    lexicon_score: float
    ml_score: float
    confidence: float

class BulkSentimentResponse(BaseModel):
    results: List[SentimentResponse]
    count: int


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    return {"status": "ok", "service": "forum-sentiment-api"}


@app.post("/analyze", response_model=SentimentResponse)
def analyze_single(req: AnalyzeRequest):
    """Analyze sentiment of a single text."""
    engine = get_engine()
    result = engine.analyze(req.text)
    return result.to_dict()


@app.post("/analyze/bulk", response_model=BulkSentimentResponse)
def analyze_bulk(req: BulkAnalyzeRequest):
    """Analyze sentiment of multiple texts in one call (batch-optimized)."""
    engine = get_engine()
    texts   = [item.text for item in req.posts]
    results = engine.analyze_batch(texts)
    return {
        "results": [r.to_dict() for r in results],
        "count": len(results),
    }


@app.get("/stats/distribution")
def stats_distribution():
    """Get overall sentiment label distribution."""
    storage = get_storage()
    dist = storage.get_sentiment_distribution()
    total = sum(dist.values()) or 1
    return {
        "distribution": dist,
        "total": total,
        "percentages": {k: round(v / total * 100, 1) for k, v in dist.items()},
    }


@app.get("/stats/thread/{thread_id}")
def stats_thread(thread_id: str):
    """Get sentiment analysis for an entire thread."""
    storage = get_storage()
    data = storage.get_thread_sentiment(thread_id)
    if not data.get("posts"):
        raise HTTPException(404, f"Thread '{thread_id}' not found or not analyzed.")
    return data


@app.get("/stats/trends")
def stats_trends(granularity: str = Query("hour", regex="^(hour|day)$")):
    """Time-series sentiment data for trend charts."""
    storage = get_storage()
    return {"granularity": granularity, "data": storage.get_time_series(granularity)}


@app.get("/stats/topics")
def stats_topics():
    """Per-topic sentiment aggregation for heatmap."""
    storage = get_storage()
    return {"topics": storage.get_topic_stats()}


@app.get("/stats/recent")
def stats_recent(
    limit: int = Query(20, ge=1, le=100),
    topic: str = Query(None),
    label: str = Query(None, regex="^(positive|negative|neutral)$")
):
    """Most recently analyzed posts with optional topic and label filtering."""
    storage = get_storage()
    return {"posts": storage.get_recent_posts(limit, topic, label)}


@app.get("/search")
def search_posts(q: str = Query(..., min_length=2), limit: int = Query(50, ge=1, le=100)):
    """Search posts by keyword."""
    storage = get_storage()
    results = storage.search_posts(q, limit)
    return {"query": q, "results": results, "count": len(results)}


@app.get("/dashboard", response_class=HTMLResponse)
def serve_dashboard():
    """Serve the live HTML dashboard."""
    dashboard_path = BASE_DIR / "dashboard" / "index.html"
    if not dashboard_path.exists():
        raise HTTPException(404, "Dashboard file not found.")
    return HTMLResponse(dashboard_path.read_text(encoding="utf-8"))


# ─────────────────────────────────────────────────────────────────────────────
# Run with:  uvicorn api:app --reload --port 8000
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host=API_HOST, port=API_PORT, reload=True)
