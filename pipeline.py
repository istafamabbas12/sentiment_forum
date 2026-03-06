"""
pipeline.py — Scalable multi-worker sentiment processing pipeline.

Architecture overview
─────────────────────
                  ┌─────────────┐
  Posts ─────────►│  work queue  │
  (generator)     │ (bounded)    │
                  └──────┬──────┘
            ┌────────────┼────────────┐
            ▼            ▼            ▼
       ┌─────────┐ ┌─────────┐ ┌─────────┐
       │ Worker1  │ │ Worker2  │ │ WorkerN  │
       │ analyze  │ │ analyze  │ │ analyze  │
       └────┬─────┘ └────┬─────┘ └────┬─────┘
            │            │            │
            ▼            ▼            ▼
                  ┌─────────────┐
                  │ result queue │
                  └──────┬──────┘
                         ▼
                  ┌─────────────┐
                  │   Storage   │
                  │  (SQLite)   │
                  └─────────────┘

• Workers pull from a bounded queue — back-pressure is automatic.
• Dead-letter queue collects posts that fail after retries.
• Throughput counter tracks posts/sec in real time.
• The pipeline is re-entrant: call run() multiple times on new data.
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config import NUM_WORKERS, BATCH_SIZE, QUEUE_MAXSIZE
from data_ingestion import ForumPost, ForumDataGenerator, BatchIngestion
from sentiment_engine import get_engine, SentimentResult
from storage import get_storage


# ─────────────────────────────────────────────────────────────────────────────
# Sentinel value to signal workers to stop
# ─────────────────────────────────────────────────────────────────────────────
_POISON_PILL = None


# ─────────────────────────────────────────────────────────────────────────────
# Worker function (runs in a child process)
# ─────────────────────────────────────────────────────────────────────────────

def _worker_fn(
    work_q: mp.Queue,
    result_q: mp.Queue,
    dead_letter_q: mp.Queue,
    max_retries: int = 3,
):
    """
    Pull ForumPost dicts from work_q, analyze, push result to result_q.
    On failure after max_retries, push to dead_letter_q.
    """
    engine = get_engine()
    while True:
        item = work_q.get()
        if item is _POISON_PILL:
            break
        post_dict = item
        retries = 0
        while retries < max_retries:
            try:
                result = engine.analyze(post_dict["text"])
                result_q.put((post_dict["id"], result.to_dict(), post_dict))
                break
            except Exception as exc:
                retries += 1
                if retries >= max_retries:
                    dead_letter_q.put({
                        "post": post_dict,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    })


# ─────────────────────────────────────────────────────────────────────────────
# Stats tracker
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PipelineStats:
    total_processed: int = 0
    total_failed: int = 0
    positive: int = 0
    negative: int = 0
    neutral: int = 0
    elapsed_seconds: float = 0.0

    @property
    def throughput(self) -> float:
        return self.total_processed / self.elapsed_seconds if self.elapsed_seconds > 0 else 0

    def summary(self) -> str:
        return (
            f"\n{'='*60}\n"
            f"  PIPELINE RESULTS\n"
            f"{'='*60}\n"
            f"  Processed   : {self.total_processed:,}\n"
            f"  Failed      : {self.total_failed:,}\n"
            f"  Positive    : {self.positive:,}\n"
            f"  Negative    : {self.negative:,}\n"
            f"  Neutral     : {self.neutral:,}\n"
            f"  Elapsed     : {self.elapsed_seconds:.2f}s\n"
            f"  Throughput  : {self.throughput:,.1f} posts/sec\n"
            f"{'='*60}\n"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Orchestrator (single-process convenience wrapper)
# ─────────────────────────────────────────────────────────────────────────────

class SentimentPipeline:
    """
    Single-process pipeline for environments where multiprocessing is
    problematic (e.g. Windows spawn, notebooks).  Uses the same interface
    so you can swap between single-proc and multi-proc transparently.
    """

    def __init__(self):
        self.engine = get_engine()
        self.storage = get_storage()
        self.stats = PipelineStats()

    def run(self, posts: List[ForumPost], save_to_db: bool = True) -> PipelineStats:
        """Analyze a list of posts sequentially."""
        self.stats = PipelineStats()
        start = time.time()

        # Save posts to DB
        if save_to_db:
            self.storage.save_posts_batch([p.to_dict() for p in posts])

        # Process in batches for vectorised ML inference
        for i in range(0, len(posts), BATCH_SIZE):
            batch = posts[i:i + BATCH_SIZE]
            texts = [p.text for p in batch]
            results = self.engine.analyze_batch(texts)

            result_pairs = []
            for post, result in zip(batch, results):
                self.stats.total_processed += 1
                label = result.label
                if label == "positive":
                    self.stats.positive += 1
                elif label == "negative":
                    self.stats.negative += 1
                else:
                    self.stats.neutral += 1
                result_pairs.append((post.id, result.to_dict()))

            if save_to_db:
                self.storage.save_results_batch(result_pairs)

        self.stats.elapsed_seconds = time.time() - start
        return self.stats

    def run_from_csv(self, csv_path, save_to_db: bool = True) -> PipelineStats:
        """Load from CSV and process."""
        from pathlib import Path
        ingestion = BatchIngestion(Path(csv_path))
        all_posts = []
        for chunk in ingestion.chunks():
            all_posts.extend(chunk)
        return self.run(all_posts, save_to_db=save_to_db)


# ─────────────────────────────────────────────────────────────────────────────
# Multi-process pipeline
# ─────────────────────────────────────────────────────────────────────────────

class MultiProcessPipeline:
    """
    Spawns N worker processes that consume from a shared queue.
    Best for large-scale batch processing.
    """

    def __init__(self, num_workers: int = NUM_WORKERS):
        self.num_workers = num_workers
        self.stats = PipelineStats()

    def run(self, posts: List[ForumPost], save_to_db: bool = True) -> PipelineStats:
        self.stats = PipelineStats()
        storage = get_storage()
        start = time.time()

        if save_to_db:
            storage.save_posts_batch([p.to_dict() for p in posts])

        # Create queues
        work_q = mp.Queue(maxsize=QUEUE_MAXSIZE)
        result_q = mp.Queue()
        dead_letter_q = mp.Queue()

        # Start workers
        workers = []
        for _ in range(self.num_workers):
            p = mp.Process(target=_worker_fn, args=(work_q, result_q, dead_letter_q))
            p.start()
            workers.append(p)

        # Feed posts
        for post in posts:
            work_q.put(post.to_dict())

        # Send poison pills
        for _ in range(self.num_workers):
            work_q.put(_POISON_PILL)

        # Wait for workers
        for p in workers:
            p.join()

        # Collect results
        result_pairs = []
        while not result_q.empty():
            try:
                post_id, result_dict, _ = result_q.get_nowait()
                self.stats.total_processed += 1
                label = result_dict["label"]
                if label == "positive":
                    self.stats.positive += 1
                elif label == "negative":
                    self.stats.negative += 1
                else:
                    self.stats.neutral += 1
                result_pairs.append((post_id, result_dict))
            except queue.Empty:
                break

        # Collect dead letters
        while not dead_letter_q.empty():
            try:
                dead_letter_q.get_nowait()
                self.stats.total_failed += 1
            except queue.Empty:
                break

        if save_to_db and result_pairs:
            storage.save_results_batch(result_pairs)

        self.stats.elapsed_seconds = time.time() - start
        return self.stats


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Forum Sentiment Pipeline")
    parser.add_argument("--posts", type=int, default=5000, help="Number of posts")
    parser.add_argument("--workers", type=int, default=NUM_WORKERS, help="Worker count")
    parser.add_argument("--mode", choices=["single", "multi"], default="single",
                        help="single-process or multi-process")
    parser.add_argument("--scale-test", action="store_true",
                        help="Run scale test and print throughput")
    args = parser.parse_args()

    print(f"Generating {args.posts:,} synthetic forum posts...")
    gen = ForumDataGenerator(n_posts=args.posts)
    posts = gen.generate()
    print(f"Generated. Starting pipeline ({args.mode} mode, {args.workers} workers)...")

    if args.mode == "multi":
        pipeline = MultiProcessPipeline(num_workers=args.workers)
    else:
        pipeline = SentimentPipeline()

    stats = pipeline.run(posts)
    print(stats.summary())
