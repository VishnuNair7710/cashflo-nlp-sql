"""
SQL Executor
Executes validated SQL against the SQLite database and returns
structured results with basic formatting helpers.
"""

from __future__ import annotations

import logging
import sqlite3
from decimal import Decimal
from typing import Any

log = logging.getLogger(__name__)

_QUERY_TIMEOUT_SECONDS = 5


class SQLExecutor:
    """
    Executes a SELECT query and returns normalised results.

    Usage:
        executor = SQLExecutor()
        result = executor.execute(sql, "db/cashflo_sample.db")
        print(result["columns"])
        print(result["rows"][0])
        print(result["row_count"])
    """

    def execute(self, sql: str, db_path: str) -> dict[str, Any]:
        """
        Run the SQL and return:
          {
              "columns":   list[str],
              "rows":      list[dict],   each dict keyed by column name
              "row_count": int,
              "error":     str | None,
          }
        """
        if not sql or not sql.strip():
            return self._empty_result("Empty SQL string provided.")

        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(db_path, timeout=_QUERY_TIMEOUT_SECONDS)
            conn.row_factory = sqlite3.Row

            cursor = conn.execute(sql)
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            raw_rows = cursor.fetchall()

            rows = []
            for raw in raw_rows:
                row: dict[str, Any] = {}
                for col, val in zip(columns, raw):
                    row[col] = self._format_value(col, val)
                rows.append(row)

            return {
                "columns": columns,
                "rows": rows,
                "row_count": len(rows),
                "error": None,
            }

        except sqlite3.OperationalError as e:
            log.error("SQLite operational error: %s | SQL: %s", e, sql[:200])
            return self._empty_result(f"Database error: {e}")
        except sqlite3.Error as e:
            log.error("SQLite error: %s | SQL: %s", e, sql[:200])
            return self._empty_result(f"Database error: {e}")
        except Exception as e:
            log.exception("Unexpected error executing SQL")
            return self._empty_result(f"Unexpected error: {e}")
        finally:
            if conn:
                conn.close()

    # -----------------------------------------------------------------------
    # Formatting helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _format_value(col_name: str, value: Any) -> Any:
        """
        Normalise a single cell value:
        - Round floats to 2 decimal places
        - Leave strings, ints, None as-is
        """
        if value is None:
            return None
        if isinstance(value, float):
            return round(value, 2)
        return value

    @staticmethod
    def _empty_result(error: str) -> dict[str, Any]:
        return {"columns": [], "rows": [], "row_count": 0, "error": error}

    # -----------------------------------------------------------------------
    # INR formatting (for display, not for data)
    # -----------------------------------------------------------------------

    @staticmethod
    def format_inr(amount: float | int | None, symbol: bool = True) -> str:
        """
        Format a number in Indian numbering system.

        Examples:
            1234567.89  ->  "Rs. 12,34,567.89"
            100000      ->  "Rs. 1,00,000.00"
            9876543210  ->  "Rs. 98,76,54,321.00" (crore-level)
        """
        if amount is None:
            return "N/A"

        try:
            amount_f = float(amount)
        except (TypeError, ValueError):
            return str(amount)

        negative = amount_f < 0
        amount_f = abs(amount_f)

        # Split into integer and decimal parts
        integer_part = int(amount_f)
        decimal_part = round((amount_f - integer_part) * 100)
        decimal_str = f"{decimal_part:02d}"

        # Indian grouping: last 3 digits, then groups of 2
        s = str(integer_part)
        if len(s) <= 3:
            formatted_int = s
        else:
            # Last 3 digits
            last3 = s[-3:]
            remaining = s[:-3]
            # Group remaining in pairs from the right
            groups = []
            while len(remaining) > 2:
                groups.append(remaining[-2:])
                remaining = remaining[:-2]
            if remaining:
                groups.append(remaining)
            groups.reverse()
            formatted_int = ",".join(groups) + "," + last3

        prefix = "-" if negative else ""
        sym = "Rs. " if symbol else ""
        return f"{prefix}{sym}{formatted_int}.{decimal_str}"

    @staticmethod
    def humanise_inr(amount: float | None) -> str:
        """
        Return a compact human-readable INR label.

        Examples:
            150000000  ->  "Rs. 15.00 Cr"
            2500000    ->  "Rs. 25.00 L"
            75000      ->  "Rs. 75,000.00"
        """
        if amount is None:
            return "N/A"
        try:
            amount_f = float(amount)
        except (TypeError, ValueError):
            return str(amount)

        abs_val = abs(amount_f)
        sign = "-" if amount_f < 0 else ""

        if abs_val >= 10_000_000:
            return f"{sign}Rs. {abs_val / 10_000_000:.2f} Cr"
        if abs_val >= 100_000:
            return f"{sign}Rs. {abs_val / 100_000:.2f} L"
        return SQLExecutor.format_inr(amount_f)

    # -----------------------------------------------------------------------
    # Summary helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def compute_column_sum(result: dict[str, Any], col_name: str) -> float | None:
        """Sum a numeric column across all rows. Returns None if column absent."""
        rows = result.get("rows", [])
        if not rows or col_name not in rows[0]:
            return None
        total = 0.0
        for row in rows:
            val = row.get(col_name)
            if val is not None:
                try:
                    total += float(val)
                except (TypeError, ValueError):
                    pass
        return round(total, 2)

    @staticmethod
    def find_numeric_columns(result: dict[str, Any]) -> list[str]:
        """Return column names whose values look numeric (float/int)."""
        rows = result.get("rows", [])
        if not rows:
            return []
        numeric = []
        for col in result.get("columns", []):
            val = rows[0].get(col)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                numeric.append(col)
        return numeric
