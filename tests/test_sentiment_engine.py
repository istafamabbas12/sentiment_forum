"""Tests for the sentiment engine."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sentiment_engine import SentimentEngine, SentimentResult


engine = SentimentEngine()


class TestSingleAnalysis:
    def test_positive_text(self):
        result = engine.analyze("This is an amazingly great and wonderful tutorial!")
        assert result.label == "positive"
        assert result.compound_score > 0
        assert 0 <= result.confidence <= 1

    def test_negative_text(self):
        result = engine.analyze("This is terrible, awful, and completely useless garbage.")
        assert result.label == "negative"
        assert result.compound_score < 0
        assert 0 <= result.confidence <= 1

    def test_neutral_text(self):
        result = engine.analyze("The meeting is scheduled for Tuesday at 3 PM.")
        assert result.label == "neutral" or abs(result.compound_score) < 0.3
        assert 0 <= result.confidence <= 1

    def test_result_structure(self):
        result = engine.analyze("Test sentence.")
        assert isinstance(result, SentimentResult)
        assert hasattr(result, 'label')
        assert hasattr(result, 'compound_score')
        assert hasattr(result, 'lexicon_score')
        assert hasattr(result, 'ml_score')
        assert hasattr(result, 'confidence')

    def test_to_dict(self):
        result = engine.analyze("Test sentence.")
        d = result.to_dict()
        assert isinstance(d, dict)
        assert "label" in d
        assert "compound_score" in d
        assert "lexicon_score" in d
        assert "ml_score" in d
        assert "confidence" in d

    def test_score_bounds(self):
        """All scores must be in [-1, 1]."""
        texts = [
            "Absolutely incredible!!! Best ever!!!",
            "Worst thing I have ever experienced, horrific!!",
            "The sky is blue.",
        ]
        for text in texts:
            r = engine.analyze(text)
            assert -1 <= r.compound_score <= 1
            assert -1 <= r.lexicon_score <= 1
            assert -1 <= r.ml_score <= 1


class TestBatchAnalysis:
    def test_batch_length(self):
        texts = ["Great post!", "Terrible advice.", "Okay thread."]
        results = engine.analyze_batch(texts)
        assert len(results) == 3

    def test_batch_consistency(self):
        """Batch results should match single analysis results."""
        texts = ["Amazing product!", "Horrible experience."]
        batch_results = engine.analyze_batch(texts)
        single_results = [engine.analyze(t) for t in texts]
        for br, sr in zip(batch_results, single_results):
            assert br.label == sr.label
            assert abs(br.compound_score - sr.compound_score) < 0.01
