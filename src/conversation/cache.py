"""
Query Cache
Caches NL-to-SQL results to avoid redundant LLM calls for similar questions.

Uses Jaccard similarity on normalized word sets to match semantically equivalent
questions (e.g. "show overdue bills" ≈ "list overdue invoices").

LRU eviction kicks in when the cache reaches MAX_SIZE entries.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Stop-words to ignore when computing similarity
# ---------------------------------------------------------------------------
_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "need", "dare", "ought",
        "used", "to", "of", "in", "on", "at", "for", "with", "by", "from",
        "about", "as", "into", "through", "during", "including", "until",
        "against", "among", "throughout", "or", "and", "but", "if", "then",
        "than", "so", "yet", "both", "either", "neither", "not", "only",
        "own", "same", "such", "no", "nor", "too", "very", "just", "me",
        "my", "myself", "we", "our", "ours", "you", "your", "yours", "he",
        "him", "his", "she", "her", "hers", "it", "its", "they", "them",
        "their", "what", "which", "who", "whom", "this", "that", "these",
        "those", "i", "s", "t", "don", "all", "any", "each", "few", "more",
        "most", "other", "some", "such", "show", "list", "give", "get",
        "tell", "find", "display", "return", "fetch", "want", "need", "please",
        "me", "us",
    }
)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class CacheEntry:
    """One cached query result."""
    question: str           # original (un-normalised) question
    normalized: str         # space-joined sorted word set for similarity
    sql: str                # the generated SQL
    assumption: str
    explanation: str
    row_count: int
    created_at: float = field(default_factory=time.time)
    hit_count: int = 0
    last_accessed: float = field(default_factory=time.time)

    def touch(self) -> None:
        self.hit_count += 1
        self.last_accessed = time.time()


# ---------------------------------------------------------------------------
# QueryCache
# ---------------------------------------------------------------------------

class QueryCache:
    """
    LRU query cache backed by Jaccard similarity matching.

    Usage:
        cache = QueryCache()
        entry = cache.lookup("show overdue invoices")
        if entry:
            # use entry.sql, entry.assumption, etc.
        else:
            # call LLM, then:
            cache.store("show overdue invoices", sql, assumption, explanation, row_count)

        stats = cache.get_stats()
    """

    MAX_SIZE = 100
    DEFAULT_THRESHOLD = 0.80  # Jaccard similarity threshold for a cache hit

    def __init__(self, max_size: int = MAX_SIZE) -> None:
        self.max_size = max_size
        self._entries: list[CacheEntry] = []   # ordered oldest -> newest
        self._hits = 0
        self._misses = 0

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def lookup(
        self,
        question: str,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> CacheEntry | None:
        """
        Return the most similar cached entry if its Jaccard similarity
        to *question* meets or exceeds *threshold*, else None.
        """
        norm = self.normalize_question(question)
        best_entry: CacheEntry | None = None
        best_score = 0.0

        for entry in self._entries:
            score = self.compute_similarity(norm, entry.normalized)
            if score >= threshold and score > best_score:
                best_score = score
                best_entry = best_entry or entry  # keep first best
                best_entry = entry

        if best_entry is not None:
            best_entry.touch()
            self._hits += 1
            return best_entry

        self._misses += 1
        return None

    def store(
        self,
        question: str,
        sql: str,
        assumption: str = "",
        explanation: str = "",
        row_count: int = 0,
    ) -> CacheEntry:
        """Add a new entry. Evicts the least-recently-accessed entry if full."""
        # Don't cache empty SQL
        if not sql.strip():
            raise ValueError("Cannot cache an empty SQL string.")

        norm = self.normalize_question(question)
        entry = CacheEntry(
            question=question,
            normalized=norm,
            sql=sql,
            assumption=assumption,
            explanation=explanation,
            row_count=row_count,
        )

        if len(self._entries) >= self.max_size:
            self._evict_lru()

        self._entries.append(entry)
        return entry

    def invalidate(self, question: str, threshold: float = DEFAULT_THRESHOLD) -> int:
        """Remove all entries similar to *question*. Returns count removed."""
        norm = self.normalize_question(question)
        before = len(self._entries)
        self._entries = [
            e for e in self._entries
            if self.compute_similarity(norm, e.normalized) < threshold
        ]
        return before - len(self._entries)

    def clear(self) -> None:
        """Flush the entire cache."""
        self._entries.clear()
        self._hits = 0
        self._misses = 0

    def get_stats(self) -> dict[str, Any]:
        """Return hit-rate and size metrics."""
        total = self._hits + self._misses
        hit_rate = round(self._hits / total, 3) if total else 0.0
        return {
            "size": len(self._entries),
            "max_size": self.max_size,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": hit_rate,
            "total_requests": total,
        }

    # -----------------------------------------------------------------------
    # Similarity primitives (public so tests can call them directly)
    # -----------------------------------------------------------------------

    @staticmethod
    def normalize_question(question: str) -> str:
        """
        Convert a question to a canonical space-joined sorted word list.

        Steps:
          1. Lowercase
          2. Remove punctuation
          3. Tokenise by whitespace
          4. Remove stop-words and short tokens (len <= 1)
          5. Sort alphabetically (order-independent matching)
          6. Join with spaces
        """
        text = question.lower()
        text = re.sub(r"[^\w\s]", " ", text)  # remove punctuation
        tokens = text.split()
        tokens = [t for t in tokens if t not in _STOP_WORDS and len(t) > 1]
        tokens.sort()
        return " ".join(tokens)

    @staticmethod
    def compute_similarity(norm_a: str, norm_b: str) -> float:
        """
        Jaccard similarity between two normalised question strings.
        J(A,B) = |A ∩ B| / |A ∪ B|
        Returns 0.0 if both strings are empty.
        """
        set_a = set(norm_a.split()) if norm_a else set()
        set_b = set(norm_b.split()) if norm_b else set()
        union = set_a | set_b
        if not union:
            return 0.0
        return len(set_a & set_b) / len(union)

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    def _evict_lru(self) -> None:
        """Remove the least-recently-accessed entry."""
        if not self._entries:
            return
        lru_idx = min(range(len(self._entries)), key=lambda i: self._entries[i].last_accessed)
        self._entries.pop(lru_idx)
