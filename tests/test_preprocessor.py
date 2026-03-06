"""Tests for the text preprocessor."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessor import TextPreprocessor


pp = TextPreprocessor(remove_stopwords=False)
pp_sw = TextPreprocessor(remove_stopwords=True)


class TestCleaning:
    def test_url_removal(self):
        text = "Check this out https://example.com/page and www.foo.com"
        cleaned = pp.clean(text)
        assert "https://" not in cleaned
        assert "www." not in cleaned
        assert "url" in cleaned.lower()

    def test_html_stripping(self):
        text = "<b>Hello</b> &amp; <script>alert('x')</script>"
        cleaned = pp.clean(text)
        assert "<b>" not in cleaned
        assert "<script>" not in cleaned
        assert "hello" in cleaned

    def test_mention_stripping(self):
        text = "Thanks @devmaster42 for the help!"
        cleaned = pp.clean(text)
        assert "@devmaster42" not in cleaned
        assert "user" in cleaned.lower()

    def test_lowercasing(self):
        text = "GREAT Post About Python"
        cleaned = pp.clean(text)
        assert cleaned == cleaned.lower()

    def test_contraction_expansion(self):
        text = "I can't believe it won't work"
        cleaned = pp.clean(text)
        assert "cannot" in cleaned
        assert "will not" in cleaned

    def test_whitespace_collapsing(self):
        text = "too   many    spaces   here"
        cleaned = pp.clean(text)
        assert "  " not in cleaned

    def test_empty_input(self):
        assert pp.clean("") == ""
        assert pp.clean("   ") == ""
        assert pp.clean(None) == ""

    def test_digit_normalization(self):
        text = "Error code 42 and ID 123456"
        cleaned = pp.clean(text)
        # single digits kept, multi-digit normalised
        assert "num" in cleaned.lower()


class TestTokenization:
    def test_basic_tokens(self):
        tokens = pp.tokenize("Hello world, this is a test!")
        assert isinstance(tokens, list)
        assert len(tokens) > 0
        assert all(isinstance(t, str) for t in tokens)

    def test_stopword_removal(self):
        tokens_with = pp.tokenize("this is a very good test")
        tokens_without = pp_sw.tokenize("this is a very good test")
        assert len(tokens_without) < len(tokens_with)

    def test_batch_clean(self):
        texts = ["Hello!", "World!", "Test!"]
        cleaned = pp.clean_batch(texts)
        assert len(cleaned) == 3
        assert all(isinstance(c, str) for c in cleaned)
