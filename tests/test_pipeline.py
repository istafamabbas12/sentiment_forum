"""Tests for the pipeline end-to-end."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tempfile
from pathlib import Path

from config import DATA_DIR
from data_ingestion import ForumDataGenerator, ForumPost
from pipeline import SentimentPipeline


class TestPipeline:
    def test_basic_run(self):
        """Generate 50 posts, run pipeline, verify all processed."""
        gen = ForumDataGenerator(n_posts=50, seed=42)
        posts = gen.generate()
        assert len(posts) == 50

        pipeline = SentimentPipeline()
        stats = pipeline.run(posts, save_to_db=False)

        assert stats.total_processed == 50
        assert stats.total_failed == 0
        assert stats.positive + stats.negative + stats.neutral == 50
        assert stats.throughput > 0

    def test_stats_summary(self):
        gen = ForumDataGenerator(n_posts=20, seed=99)
        posts = gen.generate()
        pipeline = SentimentPipeline()
        stats = pipeline.run(posts, save_to_db=False)
        summary = stats.summary()
        assert "PIPELINE RESULTS" in summary
        assert "Throughput" in summary

    def test_csv_round_trip(self):
        """Generate CSV, reload, verify integrity."""
        gen = ForumDataGenerator(n_posts=30, seed=7)
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "test_forum.csv"
            gen.to_csv(csv_path)
            assert csv_path.exists()

            pipeline = SentimentPipeline()
            stats = pipeline.run_from_csv(csv_path, save_to_db=False)
            assert stats.total_processed == 30


class TestForumDataGenerator:
    def test_generate_count(self):
        gen = ForumDataGenerator(n_posts=100, seed=1)
        posts = gen.generate()
        assert len(posts) == 100

    def test_post_structure(self):
        gen = ForumDataGenerator(n_posts=5, seed=2)
        posts = gen.generate()
        for p in posts:
            assert isinstance(p, ForumPost)
            assert p.id
            assert p.thread_id
            assert p.author
            assert p.text
            assert p.timestamp
            assert p.topic

    def test_deterministic(self):
        """Same seed should produce same posts."""
        g1 = ForumDataGenerator(n_posts=10, seed=42)
        g2 = ForumDataGenerator(n_posts=10, seed=42)
        p1 = g1.generate()
        p2 = g2.generate()
        for a, b in zip(p1, p2):
            assert a.text == b.text
            assert a.id == b.id
