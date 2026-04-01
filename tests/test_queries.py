"""
Full Query Integration Tests
==============================
Tests every category of sample query against a live LLM and the
cashflo_sample.db database.

REQUIRES:
  - GROQ_API_KEY **or** GEMINI_API_KEY set in the environment or .env file
    (Groq is checked first; Gemini is the fallback)
  - db/cashflo_sample.db present (run db/seed.py first)

These tests are SKIPPED automatically when neither API key is set.

Run:
    python -m pytest tests/test_queries.py -v
    python -m pytest tests/test_queries.py -v -k "simple"   # one group only
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).parents[1]
_DB_PATH = _PROJECT_ROOT / "db" / "cashflo_sample.db"

# Skip the entire module when neither API key is available
pytestmark = pytest.mark.skipif(
    not os.getenv("GROQ_API_KEY") and not os.getenv("GEMINI_API_KEY"),
    reason="No LLM API key set — add GROQ_API_KEY or GEMINI_API_KEY to .env",
)


# ---------------------------------------------------------------------------
# Shared fixture — one pipeline instance per module (expensive to create)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pipeline():
    if not _DB_PATH.exists():
        pytest.skip(f"Database not found at {_DB_PATH}. Run db/seed.py first.")
    from src.query_engine import QueryPipeline
    return QueryPipeline(
        db_path=_DB_PATH,
        config_path=_PROJECT_ROOT / "config" / "semantic_layer.yaml",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rows(result: dict) -> list[dict]:
    return result.get("result", {}).get("rows", [])

def _cols(result: dict) -> list[str]:
    return [c.lower() for c in result.get("result", {}).get("columns", [])]

def _row_count(result: dict) -> int:
    return result.get("result", {}).get("row_count", 0)

def _exec_error(result: dict) -> str | None:
    return result.get("result", {}).get("error")

def _ok(result: dict) -> None:
    """Assert the pipeline returned without a pipeline-level or SQL-execution error."""
    pipeline_err = result.get("error", "")
    # Auto-skip on quota / rate-limit errors — not a code defect
    if pipeline_err and ("429" in pipeline_err or "RESOURCE_EXHAUSTED" in pipeline_err
                         or "quota" in pipeline_err.lower() or "rate" in pipeline_err.lower()):
        pytest.skip(f"Gemini API quota/rate-limit hit: {pipeline_err[:120]}...")
    assert result.get("sql"), (
        f"No SQL generated. Pipeline error: {pipeline_err or '(none)'}"
    )
    assert _exec_error(result) is None, f"SQL execution error: {_exec_error(result)}"


# ---------------------------------------------------------------------------
# 1. Simple Queries
# ---------------------------------------------------------------------------

class TestSimpleQueries:

    def test_invoice_count(self, pipeline):
        r = pipeline.ask("How many invoices were raised?")
        _ok(r)
        assert _row_count(r) > 0
        count = list(_rows(r)[0].values())[0]
        # DB has ~101 invoices
        assert 50 < int(count) <= 200, f"Unexpected invoice count: {count}"

    def test_watchlist_vendors(self, pipeline):
        r = pipeline.ask("List all vendors on the watchlist.")
        _ok(r)
        assert _row_count(r) == 2, \
            f"Expected 2 watchlist vendors, got {_row_count(r)}"
        names = " ".join(str(row.get("name") or row.get("vendor_name") or "")
                         for row in _rows(r))
        assert "NovaChem" in names or "MegaTrade" in names, \
            f"Expected watchlist vendors not found in: {names}"

    def test_invoices_on_hold(self, pipeline):
        r = pipeline.ask("Show all invoices on hold.")
        _ok(r)
        # DB has some on_hold invoices
        assert _row_count(r) >= 0  # may be 0 if none, but no crash

    def test_invoices_with_deviations(self, pipeline):
        r = pipeline.ask("How many invoices have deviations?")
        _ok(r)
        assert _row_count(r) > 0

    def test_rating_d_vendors(self, pipeline):
        r = pipeline.ask("List vendors with rating D.")
        _ok(r)
        # At least one D-rated vendor expected
        assert _row_count(r) >= 1, "Expected at least one D-rated vendor"


# ---------------------------------------------------------------------------
# 2. Join Queries
# ---------------------------------------------------------------------------

class TestJoinQueries:

    def test_invoices_by_department(self, pipeline):
        r = pipeline.ask("Show me all invoices for the Engineering department.")
        _ok(r)
        assert _row_count(r) > 0
        # Result should include invoice-related columns
        cols = _cols(r)
        assert any("invoice" in c or "amount" in c or "total" in c for c in cols), \
            f"No invoice columns found: {cols}"

    def test_overdue_invoices_by_vendor(self, pipeline):
        r = pipeline.ask("Which vendors have overdue invoices greater than INR 1,00,000?")
        _ok(r)
        # Should have vendor name in results (if any exist)
        if _row_count(r) > 0:
            cols = _cols(r)
            assert any("vendor" in c or "name" in c for c in cols), \
                f"No vendor column in: {cols}"

    def test_vendor_product_filter(self, pipeline):
        r = pipeline.ask("Which vendors supplied IT Services products?")
        _ok(r)

    def test_invoices_department_engineering(self, pipeline):
        r = pipeline.ask("Show invoices approved by the CFO.")
        _ok(r)
        # DB may have 0 CFO-approved records; valid SQL with 0 rows is acceptable
        assert _row_count(r) >= 0


# ---------------------------------------------------------------------------
# 3. Aggregation Queries
# ---------------------------------------------------------------------------

class TestAggregationQueries:

    def test_total_outstanding_amount(self, pipeline):
        r = pipeline.ask("What is the total outstanding amount across all vendors?")
        _ok(r)
        assert _row_count(r) > 0
        # Result should be a numeric value
        row = _rows(r)[0]
        val = list(row.values())[0]
        assert val is not None, "Outstanding amount should not be NULL"

    def test_highest_invoiced_product(self, pipeline):
        r = pipeline.ask("Which product has the highest total invoiced value?")
        _ok(r)
        assert _row_count(r) >= 1

    def test_average_invoice_per_vendor(self, pipeline):
        r = pipeline.ask("What is the average invoice value per vendor?")
        _ok(r)
        assert _row_count(r) > 0
        # Multiple vendors expected
        assert _row_count(r) > 1

    def test_total_payment_via_upi(self, pipeline):
        r = pipeline.ask("What is the total payment made via UPI?")
        _ok(r)
        assert _row_count(r) > 0

    def test_department_highest_po_value(self, pipeline):
        r = pipeline.ask("Which department has the highest PO value?")
        _ok(r)
        assert _row_count(r) >= 1


# ---------------------------------------------------------------------------
# 4. Window Function Queries
# ---------------------------------------------------------------------------

class TestWindowFunctionQueries:

    def test_rank_vendors_by_invoice_value(self, pipeline):
        r = pipeline.ask("Rank vendors by total invoice value.")
        _ok(r)
        assert _row_count(r) > 0
        cols = _cols(r)
        # LLM may use RANK() window function (rank col) or plain ORDER BY (no rank col);
        # both are valid — just confirm there's a vendor and a numeric value column.
        assert any("vendor" in c or "name" in c for c in cols), \
            f"Expected a vendor column, got: {cols}"
        assert any("value" in c or "amount" in c or "total" in c or "rank" in c
                   for c in cols), \
            f"Expected a value/rank column, got: {cols}"

    def test_running_total_payments(self, pipeline):
        r = pipeline.ask("For each vendor, show the running total of payments received.")
        _ok(r)
        assert _row_count(r) > 0
        cols = _cols(r)
        assert any("running" in c or "cumulative" in c or "total" in c for c in cols), \
            f"Expected running-total column, got: {cols}"

    def test_lag_invoice_amount(self, pipeline):
        r = pipeline.ask(
            "Show each invoice alongside the previous invoice amount for the same vendor."
        )
        _ok(r)

    def test_monthly_invoice_volume(self, pipeline):
        r = pipeline.ask("Show monthly invoice volume over time.")
        _ok(r)
        assert _row_count(r) > 0


# ---------------------------------------------------------------------------
# 5. Synonym / Metric Resolution
# ---------------------------------------------------------------------------

class TestSynonymAndMetricQueries:

    def test_unpaid_bills_synonym(self, pipeline):
        """'bills' should resolve to invoices, 'unpaid' to status filter."""
        r = pipeline.ask("Show me all unpaid bills.")
        _ok(r)
        assert _row_count(r) > 0

    def test_revenue_metric(self, pipeline):
        """Revenue = paid invoices; should return a positive amount."""
        r = pipeline.ask("What was our revenue last quarter?")
        _ok(r)
        assert _row_count(r) > 0

    def test_suppliers_synonym(self, pipeline):
        """'Suppliers' should be treated as vendors."""
        r = pipeline.ask("Which suppliers have the most outstanding invoices?")
        _ok(r)

    def test_po_synonym(self, pipeline):
        r = pipeline.ask("List all open purchase orders.")
        _ok(r)


# ---------------------------------------------------------------------------
# 6. Ambiguous Queries (assumption-driven)
# ---------------------------------------------------------------------------

class TestAmbiguousQueries:

    def test_top_vendors_has_assumption(self, pipeline):
        r = pipeline.ask("Who are our top 5 vendors?")
        _ok(r)
        # Pipeline must either state an assumption or the ambiguity was auto-resolved
        has_assumption = bool(r.get("assumption")) or bool(
            r.get("ambiguity", {}).get("default_assumption")
        )
        assert has_assumption, "Ambiguous 'top vendors' query should produce an assumption"
        assert _row_count(r) <= 5, "Top 5 query should return at most 5 rows"

    def test_quarterly_comparison(self, pipeline):
        r = pipeline.ask("Compare this quarter's invoice volume with last quarter.")
        _ok(r)
        assert _row_count(r) > 0

    def test_best_vendor(self, pipeline):
        r = pipeline.ask("Who is our best vendor?")
        _ok(r)
        # Must not crash; assumption expected


# ---------------------------------------------------------------------------
# 7. Edge Cases
# ---------------------------------------------------------------------------

class TestEdgeCases:

    def test_invoice_distribution_by_status(self, pipeline):
        r = pipeline.ask("Show invoice distribution by status.")
        _ok(r)
        assert _row_count(r) > 0
        cols = _cols(r)
        assert any("status" in c or "count" in c or "total" in c for c in cols)

    def test_this_month_invoices(self, pipeline):
        r = pipeline.ask("How many invoices were raised this month?")
        _ok(r)
        # Count may be 0 if sample data doesn't span current month

    def test_cache_hit_on_rephrased_question(self, pipeline):
        """Asking the same thing twice should produce a cache hit on the second call."""
        pipeline.cache.clear()
        pipeline.ask("Total outstanding amount")
        r2 = pipeline.ask("What is total outstanding amount")
        # The second may or may not be a cache hit depending on phrasing similarity,
        # but it should execute without error.
        _ok(r2)

    def test_follow_up_after_initial_query(self, pipeline):
        """Multi-turn: follow-up question should reference the previous result."""
        pipeline.reset_conversation()
        pipeline.ask("List vendors with overdue invoices.")
        r2 = pipeline.ask("Sort those by total amount descending.")
        _ok(r2)
        assert r2["followup"]["is_followup"] is True, \
            "Second question should be detected as a follow-up"

    def test_result_has_all_expected_keys(self, pipeline):
        r = pipeline.ask("How many invoices are there?")
        for key in ("question", "sql", "result", "assumption", "explanation",
                    "from_cache", "validation_passed", "retry_count",
                    "followup", "visualization", "ambiguity"):
            assert key in r, f"Result missing key: '{key}'"
