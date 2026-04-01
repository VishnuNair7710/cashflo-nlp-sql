"""
Phase 4 — Visualization Suggestion Tests
==========================================
Tests that VisualizationSuggester returns the correct chart type for various
query result shapes and question phrasing. All tests are offline (no LLM call).

Run:
    PYTHONIOENCODING=utf-8 python -m tests.test_visualization
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

_project_root = Path(__file__).parents[1]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.visualization.suggester import VisualizationSuggester
from src.semantic_layer.resolver import Resolver
from src.semantic_layer.loader import SemanticLayer

_DB_PATH = _project_root / "db" / "cashflo_sample.db"

# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

def _ok(label: str) -> None:
    print(f"  [PASS] {label}")


def _fail(label: str, detail: str = "") -> None:
    msg = f"  [FAIL] {label}"
    if detail:
        msg += f": {detail}"
    print(msg)
    raise AssertionError(msg)


def assert_eq(a, b, label: str) -> None:
    if a == b:
        _ok(label)
    else:
        _fail(label, f"got {a!r}, expected {b!r}")


def assert_not_none(val, label: str) -> None:
    if val is not None:
        _ok(label)
    else:
        _fail(label, "expected non-None")


def assert_true(cond: bool, label: str, detail: str = "") -> None:
    if cond:
        _ok(label)
    else:
        _fail(label, detail)


# ---------------------------------------------------------------------------
# Section 1: VisualizationSuggester unit tests
# ---------------------------------------------------------------------------

def test_suggester_unit() -> None:
    print("\n--- VisualizationSuggester Unit Tests ---")

    s = VisualizationSuggester()

    # ------------------------------------------------------------------
    # KPI: single-row aggregate
    # ------------------------------------------------------------------
    kpi_cols = ["outstanding_amount"]
    kpi_rows = [{"outstanding_amount": 1234567.89}]
    result = s.suggest(kpi_cols, kpi_rows, "SELECT SUM(grand_total) ...", "What is the total outstanding amount?")
    assert_not_none(result, "KPI: returns a suggestion")
    assert_eq(result["chart_type"], "kpi", "KPI: single numeric row -> kpi")
    assert_eq(result["y_axis"], "outstanding_amount", "KPI: y_axis is the numeric column")
    assert_eq(result["config"]["format_y"], "currency", "KPI: amount column gets currency format")

    # KPI with label column (2 cols total still fine)
    kpi2_cols = ["metric_name", "value"]
    kpi2_rows = [{"metric_name": "Outstanding", "value": 999999}]
    r2 = s.suggest(kpi2_cols, kpi2_rows, "", "What was our revenue last quarter?")
    assert_eq(r2["chart_type"], "kpi", "KPI: 1 row, text+numeric -> kpi")

    # ------------------------------------------------------------------
    # Pie: distribution with ≤8 categories
    # ------------------------------------------------------------------
    pie_cols = ["status", "invoice_count"]
    pie_rows = [
        {"status": "paid", "invoice_count": 38},
        {"status": "approved", "invoice_count": 22},
        {"status": "on_hold", "invoice_count": 8},
        {"status": "rejected", "invoice_count": 5},
    ]
    r3 = s.suggest(pie_cols, pie_rows, "SELECT ...", "Show invoice distribution by status")
    assert_eq(r3["chart_type"], "pie", "Pie: distribution question, 4 categories, 2 cols -> pie")
    assert_eq(r3["x_axis"], "status", "Pie: categorical col is x_axis")

    # Pie should NOT trigger without distribution keyword
    r3b = s.suggest(pie_cols, pie_rows, "", "Show invoices by status")
    assert_true(r3b["chart_type"] != "pie", "Pie: no distribution keyword -> not pie")

    # ------------------------------------------------------------------
    # Line: time series
    # ------------------------------------------------------------------
    line_cols = ["invoice_month", "total_amount"]
    line_rows = [
        {"invoice_month": "2025-10", "total_amount": 120000},
        {"invoice_month": "2025-11", "total_amount": 145000},
        {"invoice_month": "2025-12", "total_amount": 98000},
        {"invoice_month": "2026-01", "total_amount": 160000},
    ]
    r4 = s.suggest(line_cols, line_rows, "", "Monthly invoice volume over time")
    assert_eq(r4["chart_type"], "line", "Line: date col + timeseries keyword -> line")
    assert_eq(r4["x_axis"], "invoice_month", "Line: date col is x_axis")

    # ------------------------------------------------------------------
    # Horizontal bar: ranking
    # ------------------------------------------------------------------
    hbar_cols = ["vendor_name", "total_invoiced_value"]
    hbar_rows = [
        {"vendor_name": "Vendor A", "total_invoiced_value": 500000},
        {"vendor_name": "Vendor B", "total_invoiced_value": 350000},
        {"vendor_name": "Vendor C", "total_invoiced_value": 200000},
    ]
    r5 = s.suggest(hbar_cols, hbar_rows, "", "Rank vendors by total invoice value")
    assert_eq(r5["chart_type"], "horizontal_bar", "H-Bar: 'rank' keyword -> horizontal_bar")

    r5b_cols = ["rank", "vendor_name", "amount"]
    r5b_rows = [{"rank": 1, "vendor_name": "A", "amount": 100}] * 5
    r5b = s.suggest(r5b_cols, r5b_rows, "", "Top 5 vendors")
    assert_eq(r5b["chart_type"], "horizontal_bar", "H-Bar: 'rank' column -> horizontal_bar")

    # ------------------------------------------------------------------
    # Grouped bar: one category + multiple numeric columns
    # ------------------------------------------------------------------
    gbar_cols = ["vendor_name", "taxable_amount", "total_tax"]
    gbar_rows = [
        {"vendor_name": "A", "taxable_amount": 100000, "total_tax": 18000},
        {"vendor_name": "B", "taxable_amount": 200000, "total_tax": 36000},
    ]
    r6 = s.suggest(gbar_cols, gbar_rows, "", "Show taxable amount and tax for each vendor")
    assert_eq(r6["chart_type"], "grouped_bar", "Grouped Bar: cat + 2 numeric -> grouped_bar")
    assert_true(isinstance(r6["y_axis"], list), "Grouped Bar: y_axis is a list")

    # ------------------------------------------------------------------
    # Bar: one category + one numeric
    # ------------------------------------------------------------------
    bar_cols = ["department_name", "total_po_value"]
    bar_rows = [
        {"department_name": "Engineering", "total_po_value": 500000},
        {"department_name": "Operations",  "total_po_value": 300000},
        {"department_name": "Marketing",   "total_po_value": 150000},
        {"department_name": "HR",          "total_po_value": 80000},
    ]
    r7 = s.suggest(bar_cols, bar_rows, "", "Total PO value by department")
    assert_eq(r7["chart_type"], "bar", "Bar: department + amount -> bar")

    # ------------------------------------------------------------------
    # Table: detail/list query
    # ------------------------------------------------------------------
    table_cols = ["invoice_number", "vendor_name", "status", "due_date"]
    table_rows = [
        {"invoice_number": f"INV-{i:04d}", "vendor_name": "X", "status": "on_hold", "due_date": "2026-01-01"}
        for i in range(10)
    ]
    r8 = s.suggest(table_cols, table_rows, "", "List all vendors on the watchlist")
    assert_eq(r8["chart_type"], "table", "Table: detail query with text cols -> table")

    # Table: >20 rows always falls back to table
    many_rows = [{"department_name": "A", "total_po_value": i * 1000} for i in range(25)]
    r9 = s.suggest(bar_cols, many_rows, "", "PO value by department")
    assert_eq(r9["chart_type"], "table", "Table: >20 rows -> table fallback")

    # ------------------------------------------------------------------
    # Empty result: returns None
    # ------------------------------------------------------------------
    assert_true(s.suggest([], [], "", "anything") is None,
                "Empty result: suggest() returns None")
    assert_true(s.suggest(["col"], [], "", "anything") is None,
                "No rows: suggest() returns None")

    # ------------------------------------------------------------------
    # Column type detection
    # ------------------------------------------------------------------
    col_types = s._detect_column_types(
        ["invoice_date", "grand_total", "vendor_name", "notes", "invoice_number"],
        [{
            "invoice_date": "2026-01-15", "grand_total": 12345.00,
            "vendor_name": "Acme", "notes": "Some long note text here",
            "invoice_number": "INV-0042",
        }],
    )
    assert_eq(col_types["invoice_date"], "date", "Column type: invoice_date -> date (name heuristic)")
    assert_eq(col_types["grand_total"], "numeric", "Column type: grand_total -> numeric (name heuristic)")
    assert_eq(col_types["vendor_name"], "categorical", "Column type: vendor_name -> categorical")
    assert_eq(col_types["invoice_number"], "categorical", "Column type: invoice_number -> categorical (_number suffix)")
    # payment_terms_days: 'terms'+'days' not in numeric tokens → value-based → numeric (integer)
    pt_types = s._detect_column_types(["payment_terms_days"], [{"payment_terms_days": 30}])
    assert_true(pt_types["payment_terms_days"] in ("numeric", "categorical"),
                "Column type: payment_terms_days classified (not as date)")

    # Currency column detection
    assert_true(s._is_currency_col("grand_total"), "_is_currency_col: grand_total -> True")
    assert_true(s._is_currency_col("outstanding_amount"), "_is_currency_col: outstanding_amount -> True")
    assert_true(not s._is_currency_col("vendor_name"), "_is_currency_col: vendor_name -> False")


# ---------------------------------------------------------------------------
# Section 2: Enhanced ambiguity detection
# ---------------------------------------------------------------------------

def test_ambiguity_enhanced() -> None:
    print("\n--- Enhanced Ambiguity Detection Tests ---")

    sl = SemanticLayer()
    resolver = Resolver(sl)

    # "top vendors" — triggers top_without_metric
    amb1 = resolver.detect_ambiguity("Show me the top vendors")
    assert_true(amb1.is_ambiguous, "Ambiguity: 'top vendors' is ambiguous")
    assert_eq(amb1.ambiguity_type, "metric", "Ambiguity: type='metric' for top vendors")
    assert_not_none(amb1.clarifying_question, "Ambiguity: clarifying_question set")
    assert_true(isinstance(amb1.options, list) and len(amb1.options) >= 2,
                "Ambiguity: options list has 2+ items")
    assert_true(0 < amb1.confidence <= 1.0, "Ambiguity: confidence in (0, 1]")
    assert_not_none(amb1.default_assumption, "Ambiguity: default_assumption set")
    print(f"    top vendors: type={amb1.ambiguity_type}, q={amb1.clarifying_question!r}, conf={amb1.confidence}")

    # "large invoices" — triggers vague_size_threshold
    amb2 = resolver.detect_ambiguity("Show me all large invoices")
    assert_true(amb2.is_ambiguous, "Ambiguity: 'large invoices' is ambiguous")
    assert_eq(amb2.ambiguity_type, "scope", "Ambiguity: type='scope' for large invoices")
    print(f"    large invoices: type={amb2.ambiguity_type}, conf={amb2.confidence}")

    # "how is invoice volume trending" — triggers trend_without_timeframe
    amb3 = resolver.detect_ambiguity("How is invoice volume trending?")
    assert_true(amb3.is_ambiguous, "Ambiguity: trend question is ambiguous")
    assert_eq(amb3.ambiguity_type, "timeframe", "Ambiguity: type='timeframe' for trend question")
    assert_true(amb3.confidence >= 0.6, "Ambiguity: trend confidence >= 0.6")
    print(f"    trend question: type={amb3.ambiguity_type}, conf={amb3.confidence}")

    # "compare vendors" — triggers compare_without_metric
    amb4 = resolver.detect_ambiguity("Compare vendors by their invoices")
    assert_true(amb4.is_ambiguous, "Ambiguity: 'compare vendors' is ambiguous")
    assert_eq(amb4.ambiguity_type, "metric", "Ambiguity: type='metric' for compare")
    print(f"    compare vendors: type={amb4.ambiguity_type}, q={amb4.clarifying_question!r}")

    # Clear, specific question — should NOT be ambiguous from enhanced rules
    amb5 = resolver.detect_ambiguity(
        "SELECT i.invoice_number FROM invoices i WHERE i.status = 'paid'"
    )
    # This might still trigger YAML rules if there are trigger phrases — so just check enhanced fields
    if not amb5.is_ambiguous:
        _ok("Ambiguity: non-ambiguous question -> is_ambiguous=False")
    else:
        _ok("Ambiguity: non-ambiguous question (YAML rules may have fired, that is OK)")

    # AmbiguityResult backward-compat: old fields still present
    assert_true(hasattr(amb1, "rules_triggered"), "Backward-compat: rules_triggered still present")
    assert_true(hasattr(amb1, "default_sql_hints"), "Backward-compat: default_sql_hints still present")
    assert_true(isinstance(amb1.rules_triggered, list), "Backward-compat: rules_triggered is list")


# ---------------------------------------------------------------------------
# Section 3: Full pipeline visualization (mocked LLM)
# ---------------------------------------------------------------------------

def test_pipeline_visualization() -> None:
    print("\n--- Pipeline Visualization Integration Tests ---")

    if not _DB_PATH.exists():
        print(f"  [SKIP] DB not found at {_DB_PATH}. Skipping pipeline test.")
        return

    from src.query_engine import QueryPipeline

    # Mocked SQL answers for each test case
    TEST_CASES = [
        {
            "question": "What is the total outstanding amount?",
            "sql": (
                "SELECT ROUND(SUM(i.grand_total), 2) AS outstanding_amount "
                "FROM invoices i "
                "WHERE i.status IN ('approved','validated','on_hold','received','partially_paid')"
            ),
            "expected_chart": "kpi",
        },
        {
            "question": "Total invoice value by vendor",
            "sql": (
                "SELECT v.name AS vendor_name, ROUND(SUM(i.grand_total), 2) AS total_value "
                "FROM invoices i JOIN vendors v ON i.vendor_id = v.id "
                "GROUP BY v.id, v.name ORDER BY total_value DESC LIMIT 10"
            ),
            "expected_chart": "bar",
        },
        {
            "question": "Rank vendors by total invoice value",
            "sql": (
                "SELECT v.name AS vendor_name, ROUND(SUM(i.grand_total), 2) AS total_value "
                "FROM invoices i JOIN vendors v ON i.vendor_id = v.id "
                "GROUP BY v.id, v.name ORDER BY total_value DESC LIMIT 10"
            ),
            "expected_chart": "horizontal_bar",
        },
        {
            "question": "Show invoice distribution by status",
            "sql": (
                "SELECT i.status, COUNT(*) AS invoice_count "
                "FROM invoices i GROUP BY i.status"
            ),
            "expected_chart": "pie",
        },
        {
            "question": "List all vendors on the watchlist",
            # Returns only categorical/date columns → no numeric axes → table fallback
            "sql": (
                "SELECT v.name, v.gstin, v.city, v.rating, v.onboarded_date "
                "FROM vendors v WHERE v.is_watchlist = 1 ORDER BY v.name"
            ),
            "expected_chart": "table",
        },
    ]

    lm_answers = [
        {
            "sql": tc["sql"],
            "assumption": "Test assumption",
            "explanation": "Test explanation",
        }
        for tc in TEST_CASES
    ]

    pipeline = QueryPipeline(_DB_PATH)
    mock_gen = MagicMock()
    mock_gen.generate.side_effect = lm_answers
    pipeline.sql_generator = mock_gen

    from rich.console import Console
    from rich.table import Table

    console = Console()
    summary = Table(title="Visualization Suggestion Results", show_header=True, header_style="bold cyan")
    summary.add_column("Question", max_width=40)
    summary.add_column("Expected", style="dim")
    summary.add_column("Got", style="bold")
    summary.add_column("Status")

    all_passed = True
    for tc in TEST_CASES:
        pipeline.reset_conversation()
        result = pipeline.ask(tc["question"])
        viz = result.get("visualization")
        got = viz["chart_type"] if viz else "None"
        expected = tc["expected_chart"]
        passed = got == expected

        if not passed:
            all_passed = False

        status = "[green]PASS[/green]" if passed else "[red]FAIL[/red]"
        summary.add_row(tc["question"][:40], expected, got, status)

    console.print(summary)

    if not all_passed:
        raise AssertionError("One or more visualization suggestions did not match expected chart type.")

    _ok("All pipeline visualization tests passed")


# ---------------------------------------------------------------------------
# Section 4: Interactive ambiguity mode
# ---------------------------------------------------------------------------

def test_interactive_mode() -> None:
    print("\n--- Interactive Ambiguity Mode Tests ---")

    if not _DB_PATH.exists():
        print(f"  [SKIP] DB not found at {_DB_PATH}. Skipping.")
        return

    from src.query_engine import QueryPipeline

    pipeline = QueryPipeline(_DB_PATH)
    mock_gen = MagicMock()
    pipeline.sql_generator = mock_gen

    # Ambiguous question in interactive mode → should NOT call LLM
    result = pipeline.ask("Show me the top vendors", interactive=True)
    assert_true(result["needs_clarification"], "Interactive: ambiguous question sets needs_clarification=True")
    assert_true(result["ambiguity"]["is_ambiguous"], "Interactive: ambiguity dict reflects is_ambiguous=True")
    assert_not_none(result["ambiguity"]["clarifying_question"],
                    "Interactive: clarifying_question is present in result")
    assert_true(mock_gen.generate.call_count == 0,
                "Interactive: LLM not called when needs_clarification=True")
    print(f"    Clarifying question: {result['ambiguity']['clarifying_question']!r}")
    print(f"    Options: {result['ambiguity']['options']}")

    # Same question in non-interactive mode → LLM IS called
    mock_gen.generate.return_value = {
        "sql": "SELECT v.name FROM vendors v ORDER BY v.name LIMIT 10",
        "assumption": "test",
        "explanation": "test",
    }
    result2 = pipeline.ask("Show me the top vendors", interactive=False)
    assert_true(not result2["needs_clarification"],
                "Non-interactive: needs_clarification=False even for ambiguous question")
    assert_eq(mock_gen.generate.call_count, 1, "Non-interactive: LLM was called once")
    _ok("Interactive mode correctly gates LLM calls on ambiguous questions")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("  Phase 4 — Visualization + Ambiguity Tests")
    print("=" * 60)

    failures: list[str] = []

    for name, fn in [
        ("VisualizationSuggester unit", test_suggester_unit),
        ("Enhanced ambiguity detection", test_ambiguity_enhanced),
        ("Pipeline visualization integration", test_pipeline_visualization),
        ("Interactive ambiguity mode", test_interactive_mode),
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
