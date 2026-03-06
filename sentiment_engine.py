"""
sentiment_engine.py — Two-layer sentiment engine with ensemble output.

Layer 1: Lexicon-based (VADER via NLTK)
────────────────────────────────────────
VADER (Valence Aware Dictionary and sEntiment Reasoner) is a rule-based model
specifically tuned for social media and short texts. It handles:
  • ALL CAPS emphasis
  • Punctuation amplifiers ("great!!!")
  • Degree modifiers ("very", "kind of")
  • Negation ("not good")

Layer 2: ML classifier (TF-IDF → Logistic Regression)
───────────────────────────────────────────────────────
Trained on a small synthetic labelled corpus at startup.  This is the
"baseline ML model" — in production you'd replace it with a fine-tuned
transformer (BERT / RoBERTa).

Ensemble
────────
final_score = LEXICON_WEIGHT * lexicon_score + ML_WEIGHT * ml_score
Label is derived from final_score vs NEUTRAL_THRESHOLD.

Design for scale
────────────────
• SentimentEngine is safe to multiprocess.fork() since sklearn models
  are picklable.
• The nltk data download happens once per machine; workers reuse the cache.
"""

from __future__ import annotations

import os
import random
import warnings
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

# ── Optional NLTK (graceful fallback to pure-lexicon if unavailable) ─────────
try:
    import nltk
    from nltk.sentiment.vader import SentimentIntensityAnalyzer

    _NLTK_DATA_PATH = os.path.join(os.path.expanduser("~"), "nltk_data")
    # Download vader_lexicon silently if missing
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)

    _VADER_AVAILABLE = True
except Exception:  # noqa: BLE001
    _VADER_AVAILABLE = False
    warnings.warn(
        "NLTK / VADER not available – falling back to custom lexicon only.",
        stacklevel=2,
    )

# ── ML imports ────────────────────────────────────────────────────────────────
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline as SKPipeline

from config import LEXICON_WEIGHT, ML_WEIGHT, NEUTRAL_THRESHOLD
from preprocessor import TextPreprocessor


# ─────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SentimentResult:
    text: str
    label: str              # "positive" | "negative" | "neutral"
    compound_score: float   # [-1, 1]  — ensemble final score
    lexicon_score: float    # raw VADER compound
    ml_score: float         # logistic regression probability (positive class)
    confidence: float       # how far from neutral zone [0, 1]
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "compound_score": round(self.compound_score, 4),
            "lexicon_score": round(self.lexicon_score, 4),
            "ml_score": round(self.ml_score, 4),
            "confidence": round(self.confidence, 4),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Fallback custom lexicon (used when VADER is unavailable)
# ─────────────────────────────────────────────────────────────────────────────

_POSITIVE_WORDS = {
    "good": 0.6, "great": 0.8, "excellent": 0.9, "amazing": 0.85,
    "awesome": 0.85, "fantastic": 0.9, "love": 0.8, "liked": 0.6,
    "helpful": 0.65, "brilliant": 0.85, "outstanding": 0.9, "nice": 0.55,
    "wonderful": 0.85, "perfect": 0.95, "best": 0.8, "happy": 0.75,
    "enjoy": 0.65, "recommend": 0.65, "easy": 0.5, "clear": 0.45,
    "useful": 0.6, "impressive": 0.8, "beautiful": 0.75, "superb": 0.9,
    "delighted": 0.8, "pleased": 0.7, "thanks": 0.5, "thank": 0.5,
}

_NEGATIVE_WORDS = {
    "bad": -0.6, "terrible": -0.9, "awful": -0.85, "horrible": -0.9,
    "worst": -0.95, "hate": -0.85, "dislike": -0.65, "useless": -0.75,
    "disappointed": -0.7, "frustrating": -0.75, "boring": -0.5,
    "slow": -0.4, "broken": -0.7, "ugly": -0.6, "annoying": -0.65,
    "confusing": -0.55, "complicated": -0.45, "waste": -0.7,
    "poor": -0.65, "fail": -0.7, "failed": -0.7, "bug": -0.5,
    "crash": -0.75, "error": -0.55, "wrong": -0.5, "problem": -0.5,
    "issue": -0.4, "missing": -0.45, "difficult": -0.4,
}

_NEGATORS = {"not", "no", "never", "neither", "nor", "nobody", "nothing",
             "nowhere", "hardly", "scarcely", "barely", "cannot", "can't",
             "won't", "don't", "doesn't", "didn't"}

_AMPLIFIERS = {"very": 1.3, "extremely": 1.5, "absolutely": 1.4,
               "totally": 1.3, "really": 1.2, "quite": 1.1,
               "somewhat": 0.8, "kind": 0.8, "sort": 0.8, "little": 0.7}


def _custom_lexicon_score(tokens: List[str]) -> float:
    """Compute a compound score [-1, 1] using hand-crafted lexicon + rules."""
    scores = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        score = _POSITIVE_WORDS.get(tok, _NEGATIVE_WORDS.get(tok, None))
        if score is not None:
            # Look back for negators (window = 3)
            negated = any(tokens[max(0, i - 3):i][j] in _NEGATORS
                          for j in range(min(3, i)))
            # Look back for amplifiers (window = 2)
            amp = 1.0
            for bt in tokens[max(0, i - 2):i]:
                amp = _AMPLIFIERS.get(bt, amp)
            if negated:
                score = -score * 0.9
            score *= amp
            scores.append(score)
        i += 1

    if not scores:
        return 0.0
    raw = sum(scores) / (1 + abs(sum(scores)))  # normalise to (-1, 1)
    return max(-1.0, min(1.0, raw))


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic training corpus for the ML baseline
# ─────────────────────────────────────────────────────────────────────────────

_TRAIN_CORPUS = [
    # Positive examples
    ("This thread was incredibly helpful, solved my problem immediately!", 1),
    ("Great discussion, I learned so much from this forum post.", 1),
    ("Absolutely love the community here, everyone is so supportive.", 1),
    ("Best answer I have ever seen on this topic, perfectly explained.", 1),
    ("The solution worked perfectly, thank you so much!", 1),
    ("Amazing breakdown, very easy to follow and understand.", 1),
    ("This is exactly what I needed, brilliant explanation!", 1),
    ("Wonderful discussion, everyone contributed excellent points.", 1),
    ("The post was clear, concise and really useful.", 1),
    ("Highly recommend reading this thread if you're struggling.", 1),
    ("Outstanding contribution to the community, keep it up!", 1),
    ("I enjoy reading posts like this, very informative.", 1),
    ("Fantastic question and even better answers provided here.", 1),
    ("This forum has the best support community I've encountered.", 1),
    ("Simple and elegant solution, I am impressed!", 1),
    # Negative examples
    ("This is terrible advice, completely wrong and misleading.", 0),
    ("Worst thread I have ever read, total waste of time.", 0),
    ("Absolutely useless information, doesn't solve the problem at all.", 0),
    ("I hate when people post wrong solutions without testing them.", 0),
    ("Horrible explanation, I'm more confused than I was before.", 0),
    ("The suggested approach failed completely on my machine.", 0),
    ("Very disappointed with the quality of answers in this forum.", 0),
    ("This solution crashes the application, do not use it.", 0),
    ("Terrible community, nobody helps and questions go unanswered.", 0),
    ("I've never seen such a badly explained tutorial.", 0),
    ("Annoying and confusing, this just made my problem worse.", 0),
    ("Boring and repetitive, nothing new or useful here.", 0),
    ("The code has serious bugs and nobody seems to care.", 0),
    ("Poor quality post with missing and incorrect information.", 0),
    ("Do NOT follow this guide, it broke my entire setup.", 0),
    # Neutral / mixed
    ("The post was okay, some parts were helpful others not so much.", 0),
    ("I tried the solution, it works for some cases but not all.", 0),
    ("Interesting thread, no strong opinion either way.", 0),
    ("The information exists here but could be better organized.", 0),
    ("Average discussion, nothing special but nothing wrong either.", 0),
]


# ─────────────────────────────────────────────────────────────────────────────
# Main engine class
# ─────────────────────────────────────────────────────────────────────────────

class SentimentEngine:
    """
    Ensemble sentiment engine combining VADER (lexicon) with an
    sklearn TF-IDF + Logistic Regression classifier.

    Thread-safe after __init__ since both sub-models are stateless at
    inference time.
    """

    def __init__(self):
        self._preprocessor = TextPreprocessor(remove_stopwords=False)

        # ── Layer 1: VADER ────────────────────────────────────────────────
        if _VADER_AVAILABLE:
            self._vader = SentimentIntensityAnalyzer()
        else:
            self._vader = None  # fallback to custom lexicon

        # ── Layer 2: ML baseline ──────────────────────────────────────────
        self._ml_pipeline = self._build_and_train_ml()

    # ─────────────────────────────────────────────────────────────────────
    # Public methods
    # ─────────────────────────────────────────────────────────────────────

    def analyze(self, text: str) -> SentimentResult:
        """Analyze a single text string and return a SentimentResult."""
        cleaned  = self._preprocessor.clean(text)
        tokens   = cleaned.split()

        lex_score = self._lexicon_score(cleaned, tokens)
        ml_score  = self._ml_score(cleaned)

        compound = (LEXICON_WEIGHT * lex_score) + (ML_WEIGHT * ml_score)
        compound  = max(-1.0, min(1.0, compound))

        label, confidence = self._classify(compound)

        return SentimentResult(
            text=text,
            label=label,
            compound_score=compound,
            lexicon_score=lex_score,
            ml_score=ml_score,
            confidence=confidence,
        )

    def analyze_batch(self, texts: List[str]) -> List[SentimentResult]:
        """Analyze a list of texts. Optimised for bulk ML inference."""
        cleaned_texts = [self._preprocessor.clean(t) for t in texts]

        # Vectorised ML probabilities
        ml_probs = self._ml_pipeline.predict_proba(cleaned_texts)[:, 1]
        # ML prob is [0,1] positive; map to [-1, 1]
        ml_scores = (ml_probs * 2) - 1

        results = []
        for i, text in enumerate(texts):
            tokens    = cleaned_texts[i].split()
            lex_score = self._lexicon_score(cleaned_texts[i], tokens)
            ml_score  = float(ml_scores[i])
            compound  = (LEXICON_WEIGHT * lex_score) + (ML_WEIGHT * ml_score)
            compound  = max(-1.0, min(1.0, compound))
            label, confidence = self._classify(compound)
            results.append(SentimentResult(
                text=text,
                label=label,
                compound_score=compound,
                lexicon_score=lex_score,
                ml_score=ml_score,
                confidence=confidence,
            ))
        return results

    # ─────────────────────────────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────────────────────────────

    def _lexicon_score(self, cleaned: str, tokens: List[str]) -> float:
        if self._vader is not None:
            return self._vader.polarity_scores(cleaned)["compound"]
        return _custom_lexicon_score(tokens)

    def _ml_score(self, cleaned: str) -> float:
        """Return ML opinion score mapped to [-1, 1]."""
        prob_positive = self._ml_pipeline.predict_proba([cleaned])[0, 1]
        return float((prob_positive * 2) - 1)

    @staticmethod
    def _classify(compound: float) -> Tuple[str, float]:
        """Map compound score to (label, confidence)."""
        if compound >= NEUTRAL_THRESHOLD:
            label      = "positive"
            confidence = min(1.0, (compound - NEUTRAL_THRESHOLD) / (1 - NEUTRAL_THRESHOLD))
        elif compound <= -NEUTRAL_THRESHOLD:
            label      = "negative"
            confidence = min(1.0, (-compound - NEUTRAL_THRESHOLD) / (1 - NEUTRAL_THRESHOLD))
        else:
            label      = "neutral"
            confidence = 1.0 - (abs(compound) / NEUTRAL_THRESHOLD)
        return label, round(confidence, 4)

    @staticmethod
    def _build_and_train_ml() -> SKPipeline:
        """
        Build a TF-IDF → Logistic Regression pipeline and train it on the
        synthetic corpus.  At inference time this is just matrix multiply +
        sigmoid — O(vocab) per sample.
        """
        texts  = [t for t, _ in _TRAIN_CORPUS]
        labels = [l for _, l in _TRAIN_CORPUS]

        pipeline = SKPipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=5_000,
                sublinear_tf=True,
                min_df=1,
            )),
            ("clf", LogisticRegression(
                max_iter=1_000,
                C=1.0,
                solver="lbfgs",
                random_state=42,
            )),
        ])
        pipeline.fit(texts, labels)
        return pipeline


# ── Singleton (shared by pipeline workers via fork / spawn) ──────────────────
_engine_singleton: SentimentEngine | None = None


def get_engine() -> SentimentEngine:
    """Return a process-level singleton SentimentEngine."""
    global _engine_singleton
    if _engine_singleton is None:
        _engine_singleton = SentimentEngine()
    return _engine_singleton
