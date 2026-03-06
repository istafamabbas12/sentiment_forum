"""
config.py — Central configuration for the Sentiment Analysis System.

All environment-specific settings live here so every other module stays
clean.  In production you would load these from environment variables or a
secrets manager (e.g. AWS SSM / GCP Secret Manager).
"""

import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "data"
DB_PATH    = DATA_DIR / "sentiment.db"
SAMPLE_CSV = DATA_DIR / "sample_forum.csv"

# ── Pipeline ───────────────────────────────────────────────────────────────
NUM_WORKERS  = 4          # parallel sentiment workers
BATCH_SIZE   = 256        # posts per batch chunk
QUEUE_MAXSIZE = 10_000    # bounded in-memory queue

# ── Sentiment Engine ────────────────────────────────────────────────────────
# Weights for ensemble: lexicon score vs ML score (must sum to 1)
LEXICON_WEIGHT = 0.55
ML_WEIGHT      = 0.45

# Neutral zone: compound score between -NEUTRAL_THRESHOLD and +NEUTRAL_THRESHOLD
NEUTRAL_THRESHOLD = 0.05

# ── API ─────────────────────────────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000
API_RELOAD = True          # set False in production

# ── Data Generator ───────────────────────────────────────────────────────────
GENERATE_N_POSTS  = 5_000  # default synthetic dataset size
RANDOM_SEED       = 42
