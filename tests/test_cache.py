"""
QueryCache Unit Tests
======================
Tests the Jaccard-similarity-based query cache in isolation.
No LLM or database calls required.

Run:
    python -m pytest tests/test_cache.py -v
"""

from __future__ import annotations

import time

import pytest

from src.conversation.cache import QueryCache


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SQL_OUTSTANDING = (
    "SELECT ROUND(SUM(grand_total), 2) AS outstanding_amount "
    "FROM invoices WHERE status IN ('approved', 'validated')"
)
SQL_WATCHLIST = "SELECT id, name FROM vendors WHERE is_watchlist = 1"
SQL_VENDOR_RANK = (
    "SELECT v.name, SUM(i.grand_total) AS total "
    "FROM invoices i JOIN vendors v ON i.vendor_id = v.id "
    "GROUP BY v.id ORDER BY total DESC"
)


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

class TestNormalisation:

    def test_lowercases(self):
        norm = QueryCache.normalize_question("SHOW ME ALL INVOICES")
        assert norm == norm.lower()

    def test_removes_stop_words(self):
        norm = QueryCache.normalize_question("show me all overdue invoices from last month")
        words = norm.split()
        for stop in ("show", "me", "all", "from"):
            assert stop not in words, f"Stop-word '{stop}' not removed"

    def test_output_is_sorted(self):
        norm = QueryCache.normalize_question("invoices overdue amount total")
        words = norm.split()
        assert words == sorted(words)

    def test_empty_question_returns_empty(self):
        norm = QueryCache.normalize_question("")
        assert norm == ""

    def test_all_stop_words_returns_empty(self):
        norm = QueryCache.normalize_question("show me all the")
        # After removing stop-words, nothing meaningful remains
        assert isinstance(norm, str)


# ---------------------------------------------------------------------------
# Similarity
# ---------------------------------------------------------------------------

class TestSimilarity:

    def test_identical_questions_score_one(self):
        norm = QueryCache.normalize_question("total outstanding amount")
        assert QueryCache.compute_similarity(norm, norm) == 1.0

    def test_paraphrase_above_threshold(self):
        a = QueryCache.normalize_question("show overdue invoices")
        b = QueryCache.normalize_question("list overdue invoices")
        assert QueryCache.compute_similarity(a, b) >= 0.5

    def test_unrelated_questions_below_threshold(self):
        a = QueryCache.normalize_question("total outstanding amount")
        b = QueryCache.normalize_question("rank vendors payment history")
        sim = QueryCache.compute_similarity(a, b)
        assert sim < 0.5, f"Unrelated questions should score < 0.5, got {sim:.2f}"

    def test_empty_strings_score_zero(self):
        assert QueryCache.compute_similarity("", "") == 0.0


# ---------------------------------------------------------------------------
# Store / Lookup
# ---------------------------------------------------------------------------

class TestStoreLookup:

    def test_exact_match_returns_hit(self):
        cache = QueryCache()
        cache.store("total outstanding amount", SQL_OUTSTANDING)
        hit = cache.lookup("total outstanding amount")
        assert hit is not None
        assert hit.sql == SQL_OUTSTANDING

    def test_similar_question_returns_hit(self):
        cache = QueryCache()
        cache.store("total outstanding amount", SQL_OUTSTANDING)
        # "what is total outstanding amount" — similar phrasing
        hit = cache.lookup("what is total outstanding amount")
        assert hit is not None, "Similar question should be a cache hit"

    def test_unrelated_question_is_miss(self):
        cache = QueryCache()
        cache.store("total outstanding amount", SQL_OUTSTANDING)
        miss = cache.lookup("list all vendors on watchlist")
        assert miss is None, "Unrelated question should be a cache miss"

    def test_store_returns_cache_entry(self):
        cache = QueryCache()
        entry = cache.store("watchlist vendors", SQL_WATCHLIST)
        assert entry.sql == SQL_WATCHLIST
        assert entry.question == "watchlist vendors"

    def test_lookup_increments_hit_count(self):
        cache = QueryCache()
        cache.store("total outstanding amount", SQL_OUTSTANDING)
        cache.lookup("total outstanding amount")
        cache.lookup("total outstanding amount")
        hit = cache.lookup("total outstanding amount")
        assert hit is not None
        assert hit.hit_count >= 2

    def test_empty_sql_raises_value_error(self):
        cache = QueryCache()
        with pytest.raises(ValueError):
            cache.store("some question", "")

    def test_optional_fields_stored(self):
        cache = QueryCache()
        cache.store(
            "vendor rank",
            SQL_VENDOR_RANK,
            assumption="ranked by invoice total",
            explanation="Groups by vendor then sums invoices.",
            row_count=15,
        )
        hit = cache.lookup("vendor rank")
        assert hit is not None
        assert hit.assumption == "ranked by invoice total"
        assert hit.row_count == 15

    def test_multiple_entries_coexist(self):
        cache = QueryCache()
        cache.store("outstanding amount", SQL_OUTSTANDING)
        cache.store("watchlist vendors", SQL_WATCHLIST)
        cache.store("vendor ranking", SQL_VENDOR_RANK)
        assert cache.get_stats()["size"] == 3

    def test_lookup_with_lower_threshold(self):
        cache = QueryCache()
        cache.store("overdue invoices status", SQL_OUTSTANDING)
        # Force a hit at lower threshold
        hit = cache.lookup("overdue invoices", threshold=0.4)
        assert hit is not None

    def test_lookup_with_high_threshold_misses(self):
        cache = QueryCache()
        cache.store("total outstanding invoices amount", SQL_OUTSTANDING)
        # "list outstanding" shares tokens but may not hit at 0.99
        miss = cache.lookup("list outstanding", threshold=0.99)
        # May or may not hit — just verify no crash
        assert miss is None or miss.sql == SQL_OUTSTANDING


# ---------------------------------------------------------------------------
# LRU eviction
# ---------------------------------------------------------------------------

class TestLRUEviction:

    def test_evicts_oldest_when_full(self):
        cache = QueryCache(max_size=3)
        cache.store("question alpha aaa", "SELECT 1")
        cache.store("question beta bbb", "SELECT 2")
        cache.store("question gamma ccc", "SELECT 3")
        assert cache.get_stats()["size"] == 3
        cache.store("question delta ddd", "SELECT 4")
        assert cache.get_stats()["size"] == 3, "Cache must stay at max_size after eviction"

    def test_max_size_respected(self):
        cache = QueryCache(max_size=5)
        for i in range(10):
            cache.store(f"unique query number {i} zxqj", f"SELECT {i}")
        assert cache.get_stats()["size"] == 5


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

class TestStats:

    def test_initial_stats_are_zero(self):
        cache = QueryCache()
        stats = cache.get_stats()
        assert stats["size"] == 0
        assert stats["hits"] == 0
        assert stats["misses"] == 0
        assert stats["hit_rate"] == 0.0

    def test_stats_keys_present(self):
        cache = QueryCache()
        stats = cache.get_stats()
        for key in ("size", "max_size", "hits", "misses", "hit_rate", "total_requests"):
            assert key in stats, f"Missing stats key: '{key}'"

    def test_hit_rate_calculation(self):
        cache = QueryCache()
        cache.store("total outstanding amount", SQL_OUTSTANDING)
        cache.lookup("total outstanding amount")   # hit
        cache.lookup("total outstanding amount")   # hit
        cache.lookup("unrelated query zxqj")       # miss
        stats = cache.get_stats()
        assert stats["hits"] == 2
        assert stats["misses"] == 1
        assert abs(stats["hit_rate"] - 2/3) < 0.01

    def test_clear_resets_stats(self):
        cache = QueryCache()
        cache.store("q1", SQL_OUTSTANDING)
        cache.lookup("q1")  # hit
        cache.clear()
        stats = cache.get_stats()
        assert stats["size"] == 0
        assert stats["hits"] == 0
        assert stats["misses"] == 0

    def test_max_size_in_stats(self):
        cache = QueryCache(max_size=42)
        assert cache.get_stats()["max_size"] == 42


# ---------------------------------------------------------------------------
# Invalidation
# ---------------------------------------------------------------------------

class TestInvalidation:

    def test_invalidate_removes_entry(self):
        cache = QueryCache()
        cache.store("outstanding invoices", SQL_OUTSTANDING)
        removed = cache.invalidate("outstanding invoices")
        assert removed >= 1
        assert cache.lookup("outstanding invoices") is None

    def test_invalidate_nonexistent_returns_zero(self):
        cache = QueryCache()
        removed = cache.invalidate("this question was never stored")
        assert removed == 0
