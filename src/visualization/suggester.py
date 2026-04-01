"""
Visualization Suggester
Analyzes query results and recommends the most appropriate chart type.

Decision priority (first match wins):
  1. KPI        — 1 row, 1-2 numeric columns
  2. Pie        — 2 cols (categorical + numeric), ≤8 rows, distribution keywords
  3. Line       — date column + numeric, >3 rows, ordered by date
  4. H-Bar      — rank column present OR question asks for rank/top/bottom
  5. Bar         — 1 categorical + 1 numeric col, 2-20 rows
  6. Grouped Bar — 1 categorical + 2+ numeric cols
  7. Table       — everything else or >20 rows
"""

from __future__ import annotations

import re
from typing import Any


# ---------------------------------------------------------------------------
# Column name heuristics
# ---------------------------------------------------------------------------

# Words in column names that suggest a numeric/amount value.
# These are matched as whole tokens (split by underscore), NOT substrings,
# to avoid false positives like "payment_terms_days" → date via "day".
_NUMERIC_NAME_TOKENS = frozenset(
    {
        "amount", "total", "value", "revenue",
        "outstanding", "tax", "cgst", "sgst", "igst", "rate", "count",
        "qty", "quantity", "sum", "avg", "average",
        "balance", "invoiced", "paid", "score", "budget",
        "rank", "percent", "pct", "payment",
    }
)

# Words in column names that suggest a date/temporal value (whole tokens only).
_DATE_NAME_TOKENS = frozenset(
    {
        "date", "month", "year", "period", "week", "quarter",
        # full compound column names that are always dates
        "created_at", "approved_at",
    }
)

# Column name suffixes / exact names that indicate reference/ID fields (never chart axes).
_ID_SUFFIXES = ("_id", "_number", "_code", "_key", "_ref", "_gstin", "_pan")


def _try_float(v: object) -> bool:
    """Return True if v can be parsed as a float (but is not a typical ID string)."""
    try:
        float(str(v).replace(",", ""))
        return True
    except (ValueError, TypeError):
        return False

# INR currency columns — format values as ₹
_CURRENCY_NAME_TOKENS = frozenset(
    {
        "amount", "total", "grand_total", "value", "revenue", "payment",
        "outstanding", "balance", "invoiced", "paid", "budget",
        "standard_rate", "running_total",
    }
)

# Question keywords that suggest distribution / pie
_DISTRIBUTION_KEYWORDS = re.compile(
    r"\b(breakdown|distribution|share|proportion|split|percentage|percent|"
    r"composition|makeup|mix)\b",
    re.IGNORECASE,
)

# Question keywords that signal ranking
_RANK_KEYWORDS = re.compile(
    r"\b(rank|top\s+\d+|top\s+\w+|bottom\s+\d+|bottom\s+\w+|leaderboard|"
    r"highest|lowest|most|least|best|worst)\b",
    re.IGNORECASE,
)

# Question keywords that hint at time-series
_TIMESERIES_KEYWORDS = re.compile(
    r"\b(trend|over\s+time|over\s+the\s+(?:last|past)|monthly|weekly|daily|"
    r"quarterly|by\s+month|by\s+quarter|by\s+week|per\s+month|per\s+quarter|"
    r"compare.*quarter|compare.*month|compare.*year)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# VisualizationSuggester
# ---------------------------------------------------------------------------

class VisualizationSuggester:
    """
    Suggests chart type and axis configuration given query results.

    Usage:
        suggester = VisualizationSuggester()
        viz = suggester.suggest(columns, rows, sql, question)
        if viz:
            print(viz["chart_type"], viz["x_axis"], viz["y_axis"])
    """

    def suggest(
        self,
        columns: list[str],
        rows: list[dict],
        sql: str,
        question: str,
    ) -> dict[str, Any] | None:
        """
        Analyse result set and return a visualization recommendation, or None
        if no meaningful chart can be drawn (e.g. empty results, single text cell).

        Returns:
            {
                "chart_type": str,
                "x_axis":     str | None,
                "y_axis":     str | list[str] | None,
                "title":      str,
                "reasoning":  str,
                "config":     dict,
            }
        """
        if not columns or not rows:
            return None

        col_types = self._detect_column_types(columns, rows)
        numeric_cols = [c for c in columns if col_types[c] == "numeric"]
        date_cols    = [c for c in columns if col_types[c] == "date"]
        cat_cols     = [c for c in columns if col_types[c] in ("categorical", "text")]
        row_count    = len(rows)

        # ------------------------------------------------------------------
        # 1. KPI — single aggregate value
        # ------------------------------------------------------------------
        if row_count == 1 and len(numeric_cols) >= 1 and len(columns) <= 3:
            y = numeric_cols[0]
            return {
                "chart_type": "kpi",
                "x_axis": None,
                "y_axis": y,
                "title": self._make_title(question),
                "reasoning": "Single-row aggregate — best displayed as a KPI card.",
                "config": {
                    "format_y": "currency" if self._is_currency_col(y) else "number",
                    "secondary": numeric_cols[1] if len(numeric_cols) > 1 else None,
                },
            }

        # ------------------------------------------------------------------
        # 2. Pie — categorical breakdown
        # ------------------------------------------------------------------
        if (
            len(columns) == 2
            and len(cat_cols) >= 1
            and len(numeric_cols) >= 1
            and 2 <= row_count <= 8
            and _DISTRIBUTION_KEYWORDS.search(question)
        ):
            x = cat_cols[0]
            y = numeric_cols[0]
            return {
                "chart_type": "pie",
                "x_axis": x,
                "y_axis": y,
                "title": self._make_title(question),
                "reasoning": (
                    f"Distribution question with {row_count} categories — pie chart shows proportions."
                ),
                "config": {
                    "format_y": "currency" if self._is_currency_col(y) else "number",
                },
            }

        # ------------------------------------------------------------------
        # 3. Line — time series
        # ------------------------------------------------------------------
        if (
            date_cols
            and numeric_cols
            and row_count > 3
            and (self._is_time_series(date_cols, rows, date_cols[0]) or _TIMESERIES_KEYWORDS.search(question))
        ):
            x = date_cols[0]
            y = numeric_cols[0]
            return {
                "chart_type": "line",
                "x_axis": x,
                "y_axis": y,
                "title": self._make_title(question),
                "reasoning": "Date column detected with ordered numeric values — line chart shows trend.",
                "config": {
                    "sort": "asc",
                    "format_y": "currency" if self._is_currency_col(y) else "number",
                },
            }

        # ------------------------------------------------------------------
        # 4. Horizontal bar — rankings
        # ------------------------------------------------------------------
        if (
            self._has_rank_column(columns)
            or _RANK_KEYWORDS.search(question)
        ) and cat_cols and numeric_cols:
            x = numeric_cols[0]
            y = cat_cols[0]
            return {
                "chart_type": "horizontal_bar",
                "x_axis": x,
                "y_axis": y,
                "title": self._make_title(question),
                "reasoning": "Ranking query — horizontal bar makes comparison of long labels easy.",
                "config": {
                    "sort": "desc",
                    "format_y": "currency" if self._is_currency_col(x) else "number",
                },
            }

        # ------------------------------------------------------------------
        # 5. Grouped bar — one category, multiple metrics
        # ------------------------------------------------------------------
        if cat_cols and len(numeric_cols) >= 2 and row_count <= 20:
            x = cat_cols[0]
            y_list = numeric_cols[:4]  # cap at 4 series
            return {
                "chart_type": "grouped_bar",
                "x_axis": x,
                "y_axis": y_list,
                "title": self._make_title(question),
                "reasoning": (
                    f"Multiple numeric metrics ({', '.join(y_list)}) per category — grouped bar."
                ),
                "config": {
                    "format_y": "currency" if any(self._is_currency_col(c) for c in y_list) else "number",
                },
            }

        # ------------------------------------------------------------------
        # 6. Bar — one category, one metric
        # ------------------------------------------------------------------
        if cat_cols and numeric_cols and 2 <= row_count <= 20:
            x = cat_cols[0]
            y = numeric_cols[0]
            return {
                "chart_type": "bar",
                "x_axis": x,
                "y_axis": y,
                "title": self._make_title(question),
                "reasoning": f"Categorical column '{x}' with numeric '{y}' — standard bar chart.",
                "config": {
                    "sort": "desc",
                    "format_y": "currency" if self._is_currency_col(y) else "number",
                },
            }

        # ------------------------------------------------------------------
        # 7. Table — default fallback
        # ------------------------------------------------------------------
        return {
            "chart_type": "table",
            "x_axis": None,
            "y_axis": None,
            "title": self._make_title(question),
            "reasoning": (
                "Detail/list query or too many rows for a chart — data grid is clearest."
            ),
            "config": {
                "currency_columns": self._detect_currency_columns(columns),
            },
        }

    # -----------------------------------------------------------------------
    # Column type detection
    # -----------------------------------------------------------------------

    def _detect_column_types(
        self,
        columns: list[str],
        rows: list[dict],
    ) -> dict[str, str]:
        """
        Classify each column as "numeric", "date", "categorical", or "text".

        Name-based heuristics use whole-token matching (split on '_') to avoid
        false positives like "payment_terms_days" → date via substring "day".
        Reference/ID columns (ending in _id, _number, _code, etc.) are always categorical.
        Value-based check runs when name heuristics are inconclusive.
        """
        types: dict[str, str] = {}
        date_re = re.compile(r"^\d{4}-\d{2}(-\d{2})?$")

        for col in columns:
            col_lower = col.lower()

            # 1. Reference/ID fields → always categorical (they're keys, not metrics)
            if col_lower == "id" or any(col_lower.endswith(s) for s in _ID_SUFFIXES):
                types[col] = "categorical"
                continue

            # Tokenise column name for whole-word matching
            col_tokens = set(col_lower.split("_"))

            # 2. Date name heuristic (whole tokens)
            if col_tokens & _DATE_NAME_TOKENS:
                types[col] = "date"
                continue

            # 3. Numeric name heuristic (whole tokens)
            if col_tokens & _NUMERIC_NAME_TOKENS:
                types[col] = "numeric"
                continue

            # 4. Value-based heuristics (sample up to 5 rows)
            sample_values = [rows[i].get(col) for i in range(min(5, len(rows)))]
            non_null = [v for v in sample_values if v is not None and v != ""]

            if not non_null:
                types[col] = "categorical"
                continue

            # Numeric values?
            numeric_count = sum(
                1 for v in non_null
                if _try_float(v)
            )
            if numeric_count == len(non_null):
                types[col] = "numeric"
                continue

            # Date-formatted values?
            date_count = sum(1 for v in non_null if date_re.match(str(v)))
            if date_count >= len(non_null) * 0.8:
                types[col] = "date"
                continue

            # Long strings → text; short strings → categorical
            avg_len = sum(len(str(v)) for v in non_null) / len(non_null)
            types[col] = "text" if avg_len > 40 else "categorical"

        return types

    def _has_rank_column(self, columns: list[str]) -> bool:
        return any("rank" in c.lower() for c in columns)

    def _is_time_series(
        self,
        date_cols: list[str],
        rows: list[dict],
        date_col: str,
    ) -> bool:
        """
        Return True if the date column has at least 2 distinct values
        and appears to be ordered chronologically (asc or desc).
        """
        if len(rows) < 2:
            return False
        dates = [str(r.get(date_col, "")) for r in rows if r.get(date_col)]
        distinct = set(dates)
        if len(distinct) < 2:
            return False  # all same date → not a time series
        return dates == sorted(dates) or dates == sorted(dates, reverse=True)

    @staticmethod
    def _is_currency_col(col: str) -> bool:
        col_lower = col.lower()
        return any(tok in col_lower for tok in _CURRENCY_NAME_TOKENS)

    def _detect_currency_columns(self, columns: list[str]) -> list[str]:
        return [c for c in columns if self._is_currency_col(c)]

    @staticmethod
    def _make_title(question: str) -> str:
        """Convert a question to a chart title (strip trailing question mark)."""
        title = question.strip().rstrip("?")
        # Capitalise first letter
        return title[0].upper() + title[1:] if title else "Query Results"
