"""
Phase 3 — Conversation + Cache Test Suite
==========================================
Tests multi-turn conversation detection and Jaccard-based query caching
WITHOUT making any LLM calls (mocked SQLGenerator).

Run:
    PYTHONIOENCODING=utf-8 python -m tests.test_conversation
or:
    PYTHONIOENCODING=utf-8 python tests/test_conversation.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure project root is on sys.path
_project_root = Path(__file__).parents[1]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.conversation.manager import ConversationManager
from src.conversation.cache import QueryCache

_DB_PATH = _project_root / "db" / "cashflo_sample.db"


# ===========================================================================
# Helpers
# ===========================================================================

def _ok(label: str) -> None:
    print(f"  [PASS] {label}")


def _fail(label: str, detail: str = "") -> None:
    msg = f"  [FAIL] {label}"
    if detail:
        msg += f": {detail}"
    print(msg)
    raise AssertionError(msg)


def assert_true(cond: bool, label: str, detail: str = "") -> None:
    if cond:
        _ok(label)
    else:
        _fail(label, detail)


def assert_eq(a, b, label: str) -> None:
    if a == b:
        _ok(label)
    else:
        _fail(label, f"{a!r} != {b!r}")


def assert_ge(a, b, label: str) -> None:
    if a >= b:
        _ok(label)
    else:
        _fail(label, f"{a!r} < {b!r}")


# ===========================================================================
# Section 1: ConversationManager unit tests
# ===========================================================================

def test_manager_unit() -> None:
    print("\n--- ConversationManager Unit Tests ---")

    mgr = ConversationManager()

    # No prior context -> is_followup always False
    assert_true(not mgr.is_followup("What is the outstanding amount?"),
                "Fresh conversation: is_followup=False")

    # Seed one exchange
    mgr.add_exchange(
        question="Show outstanding invoices",
        sql="SELECT i.invoice_number, i.grand_total FROM invoices i WHERE i.status IN ('approved','validated')",
        assumption="Outstanding = approved/validated status",
        row_count=23,
    )

    # Reference with pronoun -> follow-up
    assert_true(mgr.is_followup("Break those down by vendor"),
                "Pronoun 'those' triggers follow-up")

    # Modification keyword -> follow-up
    assert_true(mgr.is_followup("Sort by amount descending"),
                "Modification keyword 'sort by' triggers follow-up")

    # "now also" prefix -> follow-up
    assert_true(mgr.is_followup("Now filter for Engineering department"),
                "Prefix 'now' triggers follow-up")

    # New unrelated topic -> NOT a follow-up
    assert_true(not mgr.is_followup("List all vendors in Karnataka"),
                "Unrelated new question is not a follow-up")

    # build_followup_context breakdown type
    ctx = mgr.build_followup_context("Break those down by vendor")
    assert_true(ctx.is_followup, "FollowupContext.is_followup=True")
    assert_eq(ctx.modification_type, "breakdown", "mod_type=breakdown")
    assert_true(len(ctx.base_sql) > 10, "base_sql populated from last exchange")
    assert_true(len(ctx.modification_hint) > 5, "modification_hint non-empty")

    # build_followup_context sort type
    ctx2 = mgr.build_followup_context("Order by grand_total DESC")
    assert_eq(ctx2.modification_type, "sort", "mod_type=sort for ORDER BY")

    # build_followup_context limit type
    ctx3 = mgr.build_followup_context("Top 5 only")
    assert_eq(ctx3.modification_type, "limit", "mod_type=limit for 'top 5'")

    # get_prompt_context returns list of dicts
    hist = mgr.get_prompt_context()
    assert_true(isinstance(hist, list), "get_prompt_context returns list")
    assert_true(all("role" in h and "content" in h for h in hist),
                "Each history entry has role+content")

    # reset clears history
    mgr.reset()
    assert_true(not mgr.is_followup("Filter by vendor"), "After reset: is_followup=False")
    assert_eq(mgr.state.turn_count, 0, "After reset: turn_count=0")

    # MAX_HISTORY eviction: add 7 exchanges, expect only 5 kept
    for i in range(7):
        mgr.add_exchange(f"Question {i}", f"SELECT {i}", "", i)
    assert_eq(mgr.state.turn_count, 5, "MAX_HISTORY=5 enforced")


# ===========================================================================
# Section 2: QueryCache unit tests
# ===========================================================================

def test_cache_unit() -> None:
    print("\n--- QueryCache Unit Tests ---")

    cache = QueryCache()

    # Normalize: removes stop-words, lowercases, sorts
    norm = cache.normalize_question("Show me all overdue invoices from last month")
    assert_true("show" not in norm.split(), "Stop-word 'show' removed")
    assert_true("me" not in norm.split(), "Stop-word 'me' removed")
    assert_true("from" not in norm.split(), "Stop-word 'from' removed")
    words = norm.split()
    assert_eq(words, sorted(words), "Normalized words are sorted")
    _ok("normalize_question works correctly")

    # Jaccard similarity
    norm_a = cache.normalize_question("show overdue invoices")
    norm_b = cache.normalize_question("list overdue invoices")
    sim = cache.compute_similarity(norm_a, norm_b)
    assert_ge(sim, 0.5, f"Jaccard('show overdue invoices', 'list overdue invoices') >= 0.5 (got {sim:.2f})")

    # Perfect match
    sim_perfect = cache.compute_similarity(norm_a, norm_a)
    assert_eq(sim_perfect, 1.0, "Identical questions have similarity 1.0")

    # Zero similarity for totally different questions
    norm_c = cache.normalize_question("rank vendors by payment terms")
    sim_zero = cache.compute_similarity(norm_a, norm_c)
    assert_true(sim_zero < 0.5, f"Unrelated questions have low similarity (got {sim_zero:.2f})")

    # store + lookup (exact)
    SQL1 = "SELECT i.invoice_number FROM invoices i WHERE i.status NOT IN ('paid','rejected')"
    cache.store("show overdue invoices", SQL1, "Overdue = unpaid + past due date", "...", 12)
    hit = cache.lookup("show overdue invoices")
    assert_true(hit is not None, "Exact question lookup returns hit")
    assert_eq(hit.sql, SQL1, "Cache hit returns correct SQL")

    # lookup with similar question (above threshold)
    hit2 = cache.lookup("list overdue invoices")
    assert_true(hit2 is not None, "Similar question ('list' vs 'show') returns cache hit")

    # lookup misses below threshold
    miss = cache.lookup("rank vendors by total invoice value")
    assert_true(miss is None, "Unrelated question is a cache miss")

    # hit_count increments on hits
    stats = cache.get_stats()
    assert_ge(stats["hits"], 2, "hit_count >= 2 after two hits")
    assert_ge(stats["misses"], 1, "miss_count >= 1 after one miss")
    assert_true(0 < stats["hit_rate"] <= 1.0, "hit_rate is between 0 and 1")
    _ok(f"Stats: hits={stats['hits']}, misses={stats['misses']}, hit_rate={stats['hit_rate']}")

    # LRU eviction: fill cache past max_size
    small_cache = QueryCache(max_size=3)
    for i in range(4):
        small_cache.store(f"unique question number {i} zxqj", f"SELECT {i}", "", "", i)
    assert_eq(len(small_cache._entries), 3, "LRU eviction keeps cache at max_size=3")

    # Cannot cache empty SQL
    try:
        cache.store("some question", "")
        _fail("Store empty SQL should raise ValueError")
    except ValueError:
        _ok("Storing empty SQL raises ValueError")

    # clear resets everything
    cache.clear()
    stats_after = cache.get_stats()
    assert_eq(stats_after["size"], 0, "After clear(): size=0")
    assert_eq(stats_after["hits"], 0, "After clear(): hits=0")


# ===========================================================================
# Section 3: End-to-end multi-turn pipeline test (LLM mocked)
# ===========================================================================

def _make_mock_generator(answers: list[dict]) -> MagicMock:
    """Return a mock SQLGenerator whose generate() returns answers in sequence."""
    mock = MagicMock()
    mock.generate.side_effect = answers
    return mock


def test_pipeline_multiturn() -> None:
    """
    5-turn conversation test:
      Turn 1: outstanding amount (new topic -> no cache hit -> stored in cache)
      Turn 2: rephrased (similar question -> cache hit, no LLM call)
      Turn 3: break down by vendor (follow-up detected, LLM called, not cached)
      Turn 4: top 3 (follow-up limit, LLM called, not cached)
      Turn 5: new topic - watchlist vendors (fresh query -> stored in cache)
    """
    print("\n--- End-to-End Multi-Turn Pipeline Test (mocked LLM) ---")

    if not _DB_PATH.exists():
        print(f"  [SKIP] DB not found at {_DB_PATH}. Skipping pipeline test.")
        return

    # Import here so the mock can replace the generator
    from src.query_engine import QueryPipeline

    SQL_OUTSTANDING = (
        "SELECT ROUND(SUM(i.grand_total), 2) AS outstanding_amount "
        "FROM invoices i "
        "WHERE i.status IN ('approved','validated','on_hold','received','partially_paid')"
    )
    SQL_BREAKDOWN = (
        "SELECT v.name AS vendor_name, ROUND(SUM(i.grand_total), 2) AS outstanding_amount "
        "FROM invoices i "
        "JOIN vendors v ON i.vendor_id = v.id "
        "WHERE i.status IN ('approved','validated','on_hold','received','partially_paid') "
        "GROUP BY v.id, v.name ORDER BY outstanding_amount DESC"
    )
    SQL_TOP3 = SQL_BREAKDOWN + " LIMIT 3"
    SQL_WATCHLIST = (
        "SELECT v.id, v.name, v.rating, v.city, v.payment_terms_days "
        "FROM vendors v WHERE v.is_watchlist = 1 ORDER BY v.name"
    )

    lm_answers = [
        # Turn 1: outstanding amount
        {"sql": SQL_OUTSTANDING, "assumption": "Outstanding status list used", "explanation": "Summed grand_total for outstanding invoices."},
        # Turn 3: breakdown by vendor (follow-up; Turn 2 is cache hit)
        {"sql": SQL_BREAKDOWN, "assumption": "Grouped by vendor", "explanation": "Broke down outstanding amount by vendor."},
        # Turn 4: top 3 (follow-up limit)
        {"sql": SQL_TOP3, "assumption": "Limited to 3 vendors", "explanation": "Top 3 vendors by outstanding amount."},
        # Turn 5: watchlist vendors (new topic)
        {"sql": SQL_WATCHLIST, "assumption": "Watchlist = is_watchlist=1", "explanation": "Filtered vendors for watchlist flag."},
    ]

    pipeline = QueryPipeline(_DB_PATH)
    pipeline.sql_generator = _make_mock_generator(lm_answers)

    # ---- Turn 1: new topic ----
    r1 = pipeline.ask("What is the total outstanding amount?")
    assert_true(not r1["from_cache"], "Turn 1: not from cache (first time)")
    assert_true(not r1["followup"]["is_followup"], "Turn 1: not a follow-up")
    assert_eq(r1["sql"], SQL_OUTSTANDING, "Turn 1: correct SQL generated")
    assert_true(r1["validation_passed"], "Turn 1: validation passed")
    assert_ge(pipeline.cache.get_stats()["size"], 1, "Turn 1: result stored in cache")
    print(f"    Turn 1 row_count: {r1['result']['row_count']}")

    # ---- Turn 2: rephrased (cache hit) ----
    # "List the total outstanding amount" normalizes to same word-set as Turn 1
    r2 = pipeline.ask("List the total outstanding amount")
    assert_true(r2["from_cache"], "Turn 2: cache hit for rephrased question")
    assert_eq(r2["sql"], SQL_OUTSTANDING, "Turn 2: returns cached SQL")
    # LLM should NOT have been called a second time
    assert_eq(pipeline.sql_generator.generate.call_count, 1,
               "Turn 2: LLM not called again (cache served)")
    print(f"    Cache stats: {pipeline.cache.get_stats()}")

    # ---- Turn 3: follow-up — break down by vendor ----
    r3 = pipeline.ask("Now break those down by vendor")
    assert_true(r3["followup"]["is_followup"], "Turn 3: follow-up detected")
    assert_eq(r3["followup"]["modification_type"], "breakdown",
               "Turn 3: modification_type=breakdown")
    assert_true(not r3["from_cache"], "Turn 3: follow-ups not served from cache")
    assert_eq(r3["sql"], SQL_BREAKDOWN, "Turn 3: breakdown SQL generated")
    assert_eq(pipeline.sql_generator.generate.call_count, 2,
               "Turn 3: LLM called for follow-up")

    # ---- Turn 4: chained follow-up — top 3 ----
    r4 = pipeline.ask("Top 3 only")
    assert_true(r4["followup"]["is_followup"], "Turn 4: follow-up detected")
    assert_eq(r4["followup"]["modification_type"], "limit",
               "Turn 4: modification_type=limit")
    assert_eq(r4["sql"], SQL_TOP3, "Turn 4: top-3 SQL generated")
    assert_eq(pipeline.sql_generator.generate.call_count, 3,
               "Turn 4: LLM called for chained follow-up")

    # ---- Turn 5: new topic after reset ----
    pipeline.reset_conversation()
    r5 = pipeline.ask("List all vendors on the watchlist")
    assert_true(not r5["followup"]["is_followup"],
                "Turn 5: after reset, no follow-up detected")
    assert_eq(r5["sql"], SQL_WATCHLIST, "Turn 5: watchlist SQL generated")
    assert_eq(pipeline.sql_generator.generate.call_count, 4,
               "Turn 5: LLM called for new topic")
    assert_ge(pipeline.cache.get_stats()["size"], 2,
               "Turn 5: second query added to cache")

    # ---- Final cache stats ----
    stats = pipeline.cache.get_stats()
    print(f"\n    Final cache stats: {stats}")
    assert_ge(stats["hits"], 1, "At least 1 cache hit across all turns")


# ===========================================================================
# Runner
# ===========================================================================

def main() -> None:
    print("=" * 60)
    print("  Phase 3 — Conversation + Cache Tests")
    print("=" * 60)

    failures: list[str] = []

    for name, fn in [
        ("ConversationManager unit", test_manager_unit),
        ("QueryCache unit", test_cache_unit),
        ("Multi-turn pipeline (mocked LLM)", test_pipeline_multiturn),
    ]:
        try:
            fn()
        except AssertionError as e:
            failures.append(f"{name}: {e}")
        except Exception as e:
            failures.append(f"{name}: UNEXPECTED ERROR — {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 60)
    if failures:
        print(f"  {len(failures)} test(s) FAILED:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    else:
        print("  All tests PASSED.")
    print("=" * 60)


if __name__ == "__main__":
    main()
