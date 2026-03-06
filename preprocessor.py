"""
preprocessor.py — Text cleaning and tokenization pipeline.

Design for scale
────────────────
This module is intentionally stateless & pure so it can be pickled and
shipped to any worker process without serialisation issues.

Pipeline stages (in order)
───────────────────────────
1. HTML entity / tag stripping
2. URL removal
3. @mention / #hashtag stripping
4. Lowercasing
5. Contraction expansion (basic English)
6. Punctuation normalisation  (keep sentence boundaries)
7. Digit normalisation
8. Whitespace collapsing
9. Stopword removal  (optional — off by default for sentiment tasks)
10. Tokenisation (whitespace-split, fast; swap for NLTK word_tokenize if needed)
"""

import re
import string
from typing import List, Optional

# ── Contraction map (subset — extend as needed) ──────────────────────────────
CONTRACTIONS = {
    "can't": "cannot", "won't": "will not", "n't": " not",
    "'re": " are", "'ve": " have", "'ll": " will",
    "'d": " would", "'m": " am", "it's": "it is",
    "that's": "that is", "what's": "what is", "he's": "he is",
    "she's": "she is", "there's": "there is", "they're": "they are",
    "i'm": "i am", "you're": "you are", "we're": "we are",
}

# ── Common English stopwords (small set — keep sentiment words!) ─────────────
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "is", "was", "are", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "could", "should", "may", "might", "shall",
    "this", "that", "these", "those", "it", "its", "i", "you", "he",
    "she", "we", "they", "me", "him", "her", "us", "them",
}

# ── Regex patterns (compiled once at import for speed) ───────────────────────
_RE_HTML      = re.compile(r"<[^>]+>|&[a-z]+;", re.IGNORECASE)
_RE_URL       = re.compile(r"https?://\S+|www\.\S+")
_RE_MENTION   = re.compile(r"@\w+")
_RE_HASHTAG   = re.compile(r"#\w+")
_RE_EMOJI_HEX = re.compile(
    "["
    "\U00010000-\U0010ffff"   # supplementary multilingual plane (emoji)
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "]+",
    flags=re.UNICODE,
)
_RE_DIGIT     = re.compile(r"\b\d{2,}\b")   # replace multi-digit numbers
_RE_PUNCT     = re.compile(r"[^\w\s!?.,;:\'-]")  # keep useful punctuation
_RE_SPACES    = re.compile(r"\s+")


class TextPreprocessor:
    """
    Stateless text cleaner.  All methods are classmethods so you can call
    TextPreprocessor.clean(text) without instantiation — great for
    multiprocessing workers.

    Parameters
    ----------
    remove_stopwords : bool
        If True, strip common stopwords after tokenisation.
        NOTE: For sentiment analysis this is usually False because words like
        "not", "never", "very" are critical valence shifters.
    """

    def __init__(self, remove_stopwords: bool = False):
        self.remove_stopwords = remove_stopwords

    # ─────────────────────────────────────────────────────────────────────────
    # Public interface
    # ─────────────────────────────────────────────────────────────────────────

    def clean(self, text: str) -> str:
        """Return cleaned text string (still one string, not tokenised)."""
        if not isinstance(text, str) or not text.strip():
            return ""
        text = self._strip_html(text)
        text = self._strip_urls(text)
        text = self._strip_mentions(text)
        text = self._strip_hashtags(text)
        text = self._strip_emojis(text)
        text = text.lower()
        text = self._expand_contractions(text)
        text = self._normalise_punctuation(text)
        text = self._normalise_digits(text)
        text = self._collapse_whitespace(text)
        return text.strip()

    def tokenize(self, text: str) -> List[str]:
        """Clean then split into tokens."""
        cleaned = self.clean(text)
        tokens  = cleaned.split()
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in STOPWORDS]
        return tokens

    def clean_batch(self, texts: List[str]) -> List[str]:
        """Vectorised clean over a list — used by batch processors."""
        return [self.clean(t) for t in texts]

    # ─────────────────────────────────────────────────────────────────────────
    # Private stage methods
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _strip_html(text: str) -> str:
        return _RE_HTML.sub(" ", text)

    @staticmethod
    def _strip_urls(text: str) -> str:
        return _RE_URL.sub(" URL ", text)

    @staticmethod
    def _strip_mentions(text: str) -> str:
        return _RE_MENTION.sub(" USER ", text)

    @staticmethod
    def _strip_hashtags(text: str) -> str:
        return _RE_HASHTAG.sub(" ", text)

    @staticmethod
    def _strip_emojis(text: str) -> str:
        return _RE_EMOJI_HEX.sub(" ", text)

    @staticmethod
    def _expand_contractions(text: str) -> str:
        for contraction, expansion in CONTRACTIONS.items():
            text = text.replace(contraction, expansion)
        return text

    @staticmethod
    def _normalise_punctuation(text: str) -> str:
        return _RE_PUNCT.sub(" ", text)

    @staticmethod
    def _normalise_digits(text: str) -> str:
        return _RE_DIGIT.sub("NUM", text)

    @staticmethod
    def _collapse_whitespace(text: str) -> str:
        return _RE_SPACES.sub(" ", text)


# ── Module-level default instance (shared by workers via fork) ───────────────
default_preprocessor = TextPreprocessor(remove_stopwords=False)
