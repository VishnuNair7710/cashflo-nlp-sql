"""
SQL Explainer
Generates plain-English explanations of generated SQL and result summaries.

Uses lightweight regex parsing to avoid a full SQL parser dependency.
The optional LLM path can be enabled for more natural-sounding output.
"""

from __future__ import annotations

import logging
import re
from typing import Any

log = logging.getLogger(__name__)

# Amount-looking column name patterns — used to auto-detect summary columns
_AMOUNT_COL_RE = re.compile(
    r"(total|amount|grand|revenue|outstanding|payment|value|sum|budget)",
    re.IGNORECASE,
)
_COUNT_COL_RE = re.compile(r"(count|num_|number|qty|quantity)", re.IGNORECASE)


class SQLExplainer:
    """
    Produces human-readable explanations from SQL + execution result.

    Usage:
        explainer = SQLExplainer()
        text = explainer.explain(sql, execution_result, assumption)
        print(text)
    """

    def explain(
        self,
        sql: str,
        result: dict[str, Any],
        assumption: str = "",
        llm_explanation: str = "",
    ) -> str:
        """
        Build a step-by-step explanation of what the SQL does and what was found.

        Args:
            sql:             The generated SELECT statement.
            result:          Execution result dict from SQLExecutor.execute().
            assumption:      Assumption string from the LLM (may be empty).
            llm_explanation: Optional LLM-generated explanation to use as base.

        Returns:
            A plain-English string suitable for display to a business user.
        """
        parts: list[str] = []

        # If we already have a good LLM explanation, use it as the first sentence
        if llm_explanation and len(llm_explanation) > 20:
            parts.append(llm_explanation.rstrip(".") + ".")
        else:
            # Build from SQL structure
            structural = self._explain_from_sql(sql)
            if structural:
                parts.append(structural)

        # Result summary
        summary = self._summarise_result(result)
        if summary:
            parts.append(summary)

        # Assumption note
        if assumption and assumption.strip():
            parts.append(f"Note: {assumption.rstrip('.')}")

        return " ".join(parts) if parts else "Query executed successfully."

    # -----------------------------------------------------------------------
    # Structural SQL explanation
    # -----------------------------------------------------------------------

    def _explain_from_sql(self, sql: str) -> str:
        """Parse key SQL clauses and narrate them in plain English."""
        if not sql:
            return ""

        sql_norm = re.sub(r"\s+", " ", sql.strip())

        sentences: list[str] = []

        # FROM clause — main table
        from_match = re.search(r"\bFROM\s+(\w+)(?:\s+(\w+))?", sql_norm, re.IGNORECASE)
        main_table = from_match.group(1) if from_match else "the database"
        sentences.append(f"I queried the {self._friendly(main_table)} table")

        # JOINs
        joins = re.findall(r"\bJOIN\s+(\w+)", sql_norm, re.IGNORECASE)
        if joins:
            joined = ", ".join(self._friendly(j) for j in joins)
            sentences[-1] += f", joined with {joined}"

        sentences[-1] += "."

        # WHERE clause
        where_match = re.search(
            r"\bWHERE\s+(.+?)(?:\bGROUP\b|\bORDER\b|\bHAVING\b|\bLIMIT\b|$)",
            sql_norm, re.IGNORECASE | re.DOTALL,
        )
        if where_match:
            where_text = where_match.group(1).strip()
            conditions = self._parse_conditions(where_text)
            if conditions:
                sentences.append("Filters applied: " + "; ".join(conditions) + ".")

        # GROUP BY
        group_match = re.search(
            r"\bGROUP\s+BY\s+(.+?)(?:\bHAVING\b|\bORDER\b|\bLIMIT\b|$)",
            sql_norm, re.IGNORECASE | re.DOTALL,
        )
        if group_match:
            group_cols = group_match.group(1).strip().split(",")
            group_readable = [self._strip_alias(c.strip()) for c in group_cols[:3]]
            sentences.append(f"Results grouped by: {', '.join(group_readable)}.")

        # HAVING
        having_match = re.search(
            r"\bHAVING\s+(.+?)(?:\bORDER\b|\bLIMIT\b|$)",
            sql_norm, re.IGNORECASE | re.DOTALL,
        )
        if having_match:
            sentences.append(
                f"Post-aggregation filter: {having_match.group(1).strip()[:100]}."
            )

        # Aggregations in SELECT
        agg_funcs = re.findall(
            r"\b(SUM|COUNT|AVG|MAX|MIN|ROUND)\s*\(", sql_norm, re.IGNORECASE
        )
        if agg_funcs:
            unique_aggs = list(dict.fromkeys(a.upper() for a in agg_funcs))
            sentences.append(f"Aggregations used: {', '.join(unique_aggs)}.")

        # Window functions
        if re.search(r"\bOVER\s*\(", sql_norm, re.IGNORECASE):
            sentences.append("Window functions applied for running/ranked calculations.")

        # ORDER BY + LIMIT
        order_match = re.search(
            r"\bORDER\s+BY\s+(.+?)(?:\bLIMIT\b|$)", sql_norm, re.IGNORECASE | re.DOTALL
        )
        limit_match = re.search(r"\bLIMIT\s+(\d+)", sql_norm, re.IGNORECASE)
        if order_match:
            order_col = order_match.group(1).strip()[:60]
            direction = "descending" if "DESC" in order_col.upper() else "ascending"
            sentences.append(f"Ordered {direction} by {self._strip_alias(order_col.replace('DESC','').replace('ASC','').strip())}.")
        if limit_match:
            sentences.append(f"Showing top {limit_match.group(1)} results.")

        return " ".join(sentences)

    # -----------------------------------------------------------------------
    # Result summary
    # -----------------------------------------------------------------------

    def _summarise_result(self, result: dict[str, Any]) -> str:
        """Generate a brief summary of the result set."""
        if result.get("error"):
            return f"Execution error: {result['error']}"

        row_count = result.get("row_count", 0)
        columns = result.get("columns", [])
        rows = result.get("rows", [])

        if row_count == 0:
            return "No results were found."

        parts: list[str] = [f"Found {row_count} result{'s' if row_count != 1 else ''}."]

        # Auto-detect amount/count columns and compute totals
        for col in columns:
            if _AMOUNT_COL_RE.search(col) and rows:
                val = rows[0].get(col)
                if row_count == 1 and val is not None:
                    try:
                        parts.append(f"{self._friendly_col(col)}: {self._format_inr(float(val))}.")
                    except (TypeError, ValueError):
                        pass
                elif row_count > 1:
                    total = self._sum_col(rows, col)
                    if total is not None:
                        parts.append(
                            f"Total {self._friendly_col(col)}: {self._format_inr(total)}."
                        )
                break  # only summarise first amount column

        return " ".join(parts)

    # -----------------------------------------------------------------------
    # Parsing helpers
    # -----------------------------------------------------------------------

    def _parse_conditions(self, where_clause: str) -> list[str]:
        """Extract readable conditions from a WHERE clause string."""
        conditions: list[str] = []

        # Status filters
        status_match = re.search(
            r"status\s*(NOT\s+)?IN\s*\(([^)]+)\)", where_clause, re.IGNORECASE
        )
        if status_match:
            negation = "not " if status_match.group(1) else ""
            values = status_match.group(2).replace("'", "")
            conditions.append(f"status is {negation}in ({values})")

        # Due date / overdue
        if re.search(r"due_date\s*<\s*DATE\('now'\)", where_clause, re.IGNORECASE):
            conditions.append("due date is past (overdue)")

        # Date range filters
        date_range = re.findall(
            r"(\w+_date)\s*>=\s*(DATE\([^)]+\))", where_clause, re.IGNORECASE
        )
        for col, expr in date_range:
            conditions.append(f"{col} from {expr}")

        # is_watchlist
        if re.search(r"is_watchlist\s*=\s*1", where_clause, re.IGNORECASE):
            conditions.append("watchlist vendors only")

        # deviation_type
        if re.search(r"deviation_type\s+IS\s+NOT\s+NULL", where_clause, re.IGNORECASE):
            conditions.append("invoices with deviations only")

        # rating
        rating_match = re.search(r"rating\s*=\s*'([ABCD])'", where_clause, re.IGNORECASE)
        if rating_match:
            labels = {"A": "Excellent", "B": "Good", "C": "Average", "D": "Poor"}
            r = rating_match.group(1).upper()
            conditions.append(f"vendor rating = {r} ({labels.get(r, r)})")

        return conditions

    # -----------------------------------------------------------------------
    # Display helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _friendly(table_name: str) -> str:
        """Convert table_name to a readable label."""
        mapping = {
            "invoices": "invoices",
            "vendors": "vendors",
            "purchase_orders": "purchase orders",
            "po_line_items": "PO line items",
            "invoice_line_items": "invoice line items",
            "grns": "GRNs (goods receipts)",
            "grn_line_items": "GRN line items",
            "payments": "payments",
            "companies": "companies",
            "departments": "departments",
            "products": "products",
            "approval_matrix": "approval matrix",
        }
        return mapping.get(table_name.lower(), table_name.replace("_", " "))

    @staticmethod
    def _friendly_col(col: str) -> str:
        """Make a column name readable."""
        return col.replace("_", " ").title()

    @staticmethod
    def _strip_alias(expr: str) -> str:
        """Strip table alias prefix (e.g. 'v.name' -> 'name')."""
        return re.sub(r"^\w+\.", "", expr.strip())

    @staticmethod
    def _sum_col(rows: list[dict], col: str) -> float | None:
        total = 0.0
        found = False
        for row in rows:
            val = row.get(col)
            if val is not None:
                try:
                    total += float(val)
                    found = True
                except (TypeError, ValueError):
                    pass
        return round(total, 2) if found else None

    @staticmethod
    def _format_inr(amount: float) -> str:
        """Compact INR formatter for use in explanations."""
        if amount >= 10_000_000:
            return f"Rs. {amount / 10_000_000:.2f} Cr"
        if amount >= 100_000:
            return f"Rs. {amount / 100_000:.2f} L"
        return f"Rs. {amount:,.2f}"
