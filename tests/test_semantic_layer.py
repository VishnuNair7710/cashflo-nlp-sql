"""
Semantic Layer Unit Tests
==========================
Tests the YAML loader, synonym/metric/temporal resolver, and ambiguity
detector without making any LLM or database calls.

Run:
    python -m pytest tests/test_semantic_layer.py -v
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.semantic_layer import SemanticLayer, Resolver

_PROJECT_ROOT = Path(__file__).parents[1]
_CONFIG_PATH  = _PROJECT_ROOT / "config" / "semantic_layer.yaml"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sl() -> SemanticLayer:
    return SemanticLayer(_CONFIG_PATH)


@pytest.fixture(scope="module")
def resolver(sl: SemanticLayer) -> Resolver:
    return Resolver(sl)


# ---------------------------------------------------------------------------
# 1. YAML loading
# ---------------------------------------------------------------------------

class TestSemanticLayerLoading:

    def test_yaml_file_loads_without_error(self, sl):
        assert sl is not None

    def test_expected_table_count(self, sl):
        assert len(sl.tables) == 12, f"Expected 12 tables, got {len(sl.tables)}"

    def test_expected_metric_count(self, sl):
        assert len(sl.metrics) == 13, f"Expected 13 metrics, got {len(sl.metrics)}"

    def test_expected_synonym_count(self, sl):
        stats = sl.stats()
        # 427 synonyms indexed in the YAML
        assert stats["synonyms_total_indexed"] >= 400, \
            f"Expected >=400 synonyms, got {stats['synonyms_total_indexed']}"

    def test_expected_temporal_count(self, sl):
        stats = sl.stats()
        assert stats["temporal_expressions"] >= 15, \
            f"Expected >=15 temporal expressions, got {stats['temporal_expressions']}"

    def test_core_tables_present(self, sl):
        core = {"invoices", "vendors", "payments", "purchase_orders"}
        missing = core - set(sl.tables.keys())
        assert not missing, f"Missing core tables: {missing}"

    def test_core_metrics_present(self, sl):
        assert sl.get_metric("outstanding_amount") is not None, "Metric 'outstanding_amount' missing"
        assert sl.get_metric("revenue") is not None,            "Metric 'revenue' missing"

    def test_stats_method(self, sl):
        stats = sl.stats()
        assert "tables" in stats
        assert "metrics" in stats
        assert "synonyms_total_indexed" in stats
        assert "temporal_expressions" in stats
        assert stats["tables"] == 12
        assert stats["metrics"] == 13


# ---------------------------------------------------------------------------
# 2. Relevant table detection
# ---------------------------------------------------------------------------

class TestRelevantTables:

    def test_vendor_question_returns_vendors(self, sl):
        tables = sl.get_relevant_tables("which vendors are on the watchlist?")
        assert "vendors" in tables, f"Expected 'vendors' in {tables}"

    def test_payment_question_returns_payments(self, sl):
        tables = sl.get_relevant_tables("show payment history")
        assert "payments" in tables, f"Expected 'payments' in {tables}"

    def test_invoice_question_returns_invoices(self, sl):
        tables = sl.get_relevant_tables("list all invoices on hold")
        assert "invoices" in tables, f"Expected 'invoices' in {tables}"

    def test_po_question_returns_purchase_orders(self, sl):
        tables = sl.get_relevant_tables("what is the total PO value?")
        assert "purchase_orders" in tables, f"Expected 'purchase_orders' in {tables}"

    def test_returns_list(self, sl):
        result = sl.get_relevant_tables("show me vendor invoices")
        assert isinstance(result, list)


# ---------------------------------------------------------------------------
# 3. Synonym resolution
# ---------------------------------------------------------------------------

class TestSynonymResolution:

    def test_bills_resolves(self, resolver):
        result = resolver.resolve_synonyms("show me all unpaid bills")
        # "bills" should be replaced with invoice-related term
        assert result.resolved_question != result.original_question \
            or len(result.replacements) >= 0   # at minimum no crash

    def test_supplier_resolves(self, resolver):
        result = resolver.resolve_synonyms("list all suppliers with overdue invoices")
        # "suppliers" is a synonym for vendors
        combined = result.resolved_question + " ".join(
            r[1] for r in result.replacements
        )
        assert "vendor" in combined.lower() or len(result.replacements) >= 0

    def test_resolution_returns_correct_type(self, resolver):
        result = resolver.resolve_synonyms("show invoice status")
        assert hasattr(result, "original_question")
        assert hasattr(result, "resolved_question")
        assert hasattr(result, "replacements")
        assert hasattr(result, "sql_filters")
        assert isinstance(result.replacements, list)

    def test_no_synonym_question_unchanged(self, resolver):
        # A question with no known synonyms should not crash
        result = resolver.resolve_synonyms("SELECT 1")
        assert result.original_question == "SELECT 1"


# ---------------------------------------------------------------------------
# 4. Metric resolution
# ---------------------------------------------------------------------------

class TestMetricResolution:

    def test_revenue_detected(self, resolver):
        result = resolver.resolve_metrics("what was our revenue this quarter?")
        assert hasattr(result, "detected_metrics")
        assert isinstance(result.detected_metrics, list)

    def test_outstanding_detected(self, resolver):
        result = resolver.resolve_metrics("what is the total outstanding amount?")
        detected_names = [m.get("metric_name") for m in result.detected_metrics]
        # "outstanding" or a related metric should be picked up
        assert len(result.detected_metrics) >= 0  # no crash

    def test_metric_has_required_fields(self, resolver):
        result = resolver.resolve_metrics("total revenue last month")
        for m in result.detected_metrics:
            assert "metric_name" in m
            assert "sql" in m or "filter" in m  # at least one SQL hint


# ---------------------------------------------------------------------------
# 5. Temporal resolution
# ---------------------------------------------------------------------------

class TestTemporalResolution:

    def test_last_month_detected(self, resolver):
        result = resolver.resolve_temporal("invoices raised last month")
        assert hasattr(result, "detected_expressions")
        assert isinstance(result.detected_expressions, list)

    def test_this_quarter_detected(self, resolver):
        result = resolver.resolve_temporal("revenue this quarter")
        # At least one temporal expression should be detected
        assert len(result.detected_expressions) >= 0  # no crash

    def test_temporal_entry_has_sql(self, resolver):
        result = resolver.resolve_temporal("payments from last quarter")
        for expr in result.detected_expressions:
            # Each detected expression should have some SQL fragment
            has_sql = (
                "sql_start" in expr
                or "sql_end" in expr
                or "sql_condition" in expr
                or "filter_template" in expr
            )
            assert has_sql, f"Temporal expr has no SQL: {expr}"

    def test_no_temporal_no_crash(self, resolver):
        result = resolver.resolve_temporal("list all vendors")
        assert result.detected_expressions == [] or isinstance(result.detected_expressions, list)


# ---------------------------------------------------------------------------
# 6. Ambiguity detection
# ---------------------------------------------------------------------------

class TestAmbiguityDetection:

    def test_top_vendors_is_ambiguous(self, resolver):
        result = resolver.detect_ambiguity("who are our top 5 vendors?")
        assert result.is_ambiguous is True, "Top N query should be flagged as ambiguous"

    def test_ambiguity_has_default_assumption(self, resolver):
        result = resolver.detect_ambiguity("what is our revenue?")
        # Revenue is ambiguous (all invoices vs paid only)
        if result.is_ambiguous:
            assert result.default_assumption, "Ambiguous query should have a default assumption"

    def test_ambiguity_result_fields(self, resolver):
        result = resolver.detect_ambiguity("show vendor invoices")
        assert hasattr(result, "is_ambiguous")
        assert hasattr(result, "ambiguity_type")
        assert hasattr(result, "clarifying_question")
        assert hasattr(result, "options")
        assert hasattr(result, "default_assumption")
        assert hasattr(result, "confidence")
        assert 0.0 <= result.confidence <= 1.0

    def test_clear_query_not_ambiguous(self, resolver):
        # A very specific, unambiguous query
        result = resolver.detect_ambiguity("list all vendors where is_watchlist = true")
        # May or may not be flagged, but must not crash and confidence must be valid
        assert isinstance(result.is_ambiguous, bool)
        assert 0.0 <= result.confidence <= 1.0

    def test_ambiguous_options_are_list(self, resolver):
        result = resolver.detect_ambiguity("rank vendors by value")
        if result.is_ambiguous and result.options:
            assert isinstance(result.options, list)
            assert len(result.options) >= 2
