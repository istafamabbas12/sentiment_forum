"""
data_ingestion.py — Forum data models, synthetic generator & loaders.

Design for scale
────────────────
• ForumPost is a lightweight dataclass — no ORM overhead during pipeline
  processing.  Conversions to/from dict/row are explicit.
• The generator creates realistic-looking posts mixing positive, negative,
  and neutral samples across multiple topics and threads so the pipeline
  has meaningful variety.
• BatchIngestion reads CSVs in configurable chunk sizes, yielding generators
  so memory stays bounded even for multi-GB files.
• StreamIngestion wraps any iterator in a rate-limited generator to simulate
  real-time event streams.
"""

from __future__ import annotations

import csv
import math
import random
import time
import uuid
from dataclasses import dataclass, asdict, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Generator, Iterator, List, Optional

from config import GENERATE_N_POSTS, RANDOM_SEED, SAMPLE_CSV, BATCH_SIZE


# ─────────────────────────────────────────────────────────────────────────────
# Data model
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ForumPost:
    """Single forum post — the universal record flowing through the pipeline."""
    id: str
    thread_id: str
    author: str
    text: str
    timestamp: str          # ISO-8601
    topic: str
    parent_id: str = ""     # reply-to id (empty = root post)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> ForumPost:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    @classmethod
    def from_csv_row(cls, row: dict) -> ForumPost:
        return cls.from_dict(row)


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic data generator
# ─────────────────────────────────────────────────────────────────────────────

_TOPICS = [
    "Python Programming", "Web Development", "Machine Learning",
    "Database Design", "Cloud Computing", "DevOps", "Mobile Apps",
    "Cybersecurity", "Data Science", "Open Source",
]

_AUTHORS = [
    "devmaster42", "codewizard", "tech_guru", "python_fan",
    "bug_hunter", "stack_overflow_pro", "git_master", "linux_lover",
    "cloud_ninja", "data_nerd", "script_kid", "api_queen",
    "debug_king", "js_jedi", "rust_enthusiast", "go_gopher",
    "ml_engineer", "dba_expert", "sec_analyst", "full_stack_dev",
]

_POSITIVE_TEMPLATES = [
    "This is an amazing tutorial on {topic}! I learned so much.",
    "Really great explanation of {topic}, helped me solve my problem immediately.",
    "I love how this community discusses {topic}. Everyone is so helpful!",
    "Best thread on {topic} I've seen, the code examples are perfect.",
    "Excellent breakdown of the concepts in {topic}, very easy to follow.",
    "I've been struggling with {topic} for weeks and this finally made it click!",
    "Wonderful resource for anyone getting started with {topic}.",
    "Thank you so much for this detailed guide about {topic}!",
    "The approach described here for {topic} is brilliant and elegant.",
    "Highly recommend this discussion if you're learning about {topic}.",
    "Outstanding work by everyone in this {topic} thread, much appreciated!",
    "This tutorial on {topic} is exactly what beginners need, well done!",
    "Clear, concise and perfectly explained. {topic} made simple!",
    "Fantastic discussion on {topic}, I've bookmarked this for reference.",
    "What an incredible resource for {topic}. Thank you all!",
]

_NEGATIVE_TEMPLATES = [
    "This is terrible advice on {topic}, completely wrong approach.",
    "Worst explanation of {topic} I've ever seen, total waste of time.",
    "The solution for {topic} doesn't work at all, I wasted hours on this.",
    "Very disappointed with this {topic} discussion, misleading information.",
    "Horrible quality content about {topic}, full of errors and bugs.",
    "This {topic} guide crashed my entire application. Do NOT follow it.",
    "I hate how complicated this makes {topic} seem. Useless tutorial.",
    "The code examples for {topic} are broken and poorly written.",
    "No one seems to care about accuracy in this {topic} forum.",
    "Avoid this thread on {topic}, the information is completely outdated.",
    "Frustrating experience trying to follow this {topic} tutorial.",
    "This {topic} discussion is boring and adds nothing new to the topic.",
    "The {topic} solution has serious bugs that nobody has fixed.",
    "Terrible community response for {topic} questions, nobody helps.",
    "Confusing and misleading post about {topic}. Don't waste your time.",
]

_NEUTRAL_TEMPLATES = [
    "Does anyone have experience with {topic}? Looking for opinions.",
    "Just started learning about {topic}, seems interesting so far.",
    "Can someone explain the basics of {topic}? I'm new to this area.",
    "I found some resources about {topic}, will update after trying them.",
    "The {topic} documentation could be better, but it's workable.",
    "Not sure if this {topic} approach is the best one, what do you think?",
    "Sharing my notes on {topic} in case they help someone else.",
    "The {topic} thread has some mixed results, depends on your setup.",
    "I tried the {topic} solution and it partially works for my case.",
    "Average discussion on {topic}, nothing special but not bad either.",
    "Looking for alternatives to the standard {topic} implementation.",
    "Has the {topic} documentation been updated recently?",
    "The {topic} discussion is okay, some useful points were raised.",
    "Working through the {topic} examples now, will report back.",
    "This {topic} approach has pros and cons that are worth considering.",
]


class ForumDataGenerator:
    """Generate realistic synthetic forum posts for testing at scale."""

    def __init__(self, n_posts: int = GENERATE_N_POSTS, seed: int = RANDOM_SEED):
        self.n_posts = n_posts
        self.rng = random.Random(seed)
        # distribution:  50% positive, 30% negative, 20% neutral
        self._weights = [0.50, 0.30, 0.20]
        self._template_pools = [
            _POSITIVE_TEMPLATES, _NEGATIVE_TEMPLATES, _NEUTRAL_TEMPLATES
        ]

    def generate(self) -> List[ForumPost]:
        """Generate all posts in memory."""
        return list(self.stream())

    def stream(self) -> Generator[ForumPost, None, None]:
        """Yield posts one at a time — memory efficient for large datasets."""
        base_time = datetime(2025, 1, 1, 8, 0, 0)
        thread_counter = 0

        for i in range(self.n_posts):
            # Pick sentiment bucket
            pool = self.rng.choices(self._template_pools, self._weights)[0]
            template = self.rng.choice(pool)
            topic = self.rng.choice(_TOPICS)
            text = template.format(topic=topic)

            # Decide if this is a root post or reply
            if i % 7 == 0 or thread_counter == 0:
                thread_counter += 1
                thread_id = f"thread-{thread_counter:05d}"
                parent_id = ""
            else:
                parent_id = f"post-{self.rng.randint(max(0, i - 10), i - 1):06d}"

            timestamp = (
                base_time + timedelta(minutes=i * 3, seconds=self.rng.randint(0, 180))
            ).isoformat()

            yield ForumPost(
                id=f"post-{i:06d}",
                thread_id=thread_id,
                author=self.rng.choice(_AUTHORS),
                text=text,
                timestamp=timestamp,
                topic=topic,
                parent_id=parent_id,
            )

    def to_csv(self, path: Optional[Path] = None) -> Path:
        """Generate posts and write to CSV file."""
        path = path or SAMPLE_CSV
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(ForumPost.__dataclass_fields__.keys())
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for post in self.stream():
                writer.writerow(post.to_dict())
        return path


# ─────────────────────────────────────────────────────────────────────────────
# Ingestion utilities
# ─────────────────────────────────────────────────────────────────────────────

class BatchIngestion:
    """
    Load posts from a CSV in configurable chunk sizes.
    Yields lists of ForumPost — ideal for batch pipeline processing.
    """

    def __init__(self, csv_path: Path, chunk_size: int = BATCH_SIZE):
        self.csv_path = csv_path
        self.chunk_size = chunk_size

    def chunks(self) -> Generator[List[ForumPost], None, None]:
        """Yield chunks of posts from the CSV file."""
        chunk: List[ForumPost] = []
        with open(self.csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                chunk.append(ForumPost.from_csv_row(row))
                if len(chunk) >= self.chunk_size:
                    yield chunk
                    chunk = []
            if chunk:
                yield chunk

    def count(self) -> int:
        """Count total rows without loading all into memory."""
        with open(self.csv_path, "r", encoding="utf-8") as f:
            return sum(1 for _ in f) - 1  # exclude header


class StreamIngestion:
    """
    Simulate real-time streaming from a post source.
    Wraps any iterator and applies a rate limit (posts/second).
    In production this would consume from Kafka / RabbitMQ / SQS.
    """

    def __init__(
        self,
        source: Iterator[ForumPost],
        rate_limit: float = 100.0,  # max posts per second
    ):
        self.source = source
        self._interval = 1.0 / rate_limit if rate_limit > 0 else 0

    def stream(self) -> Generator[ForumPost, None, None]:
        """Yield posts with rate limiting."""
        for post in self.source:
            yield post
            if self._interval > 0:
                time.sleep(self._interval)


# ─────────────────────────────────────────────────────────────────────────────
# CLI quick-generate
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    gen = ForumDataGenerator()
    out = gen.to_csv()
    print(f"Generated {gen.n_posts:,} posts → {out}")
