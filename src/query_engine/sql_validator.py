"""
SQL Validator
Validates generated SQL before execution:
  1. Blocklist check — rejects any mutating statements
  2. Syntax check   — must start with SELECT or WITH
  3. Schema check   — all referenced tables must exist in the DB
  4. EXPLAIN check  — SQLite parses/plans the query without running it

Also provides validate_and_retry() which loops back through the generator
up to max_retries times when validation fails.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.query_engine.sql_generator import SQLGenerator
    from src.semantic_layer.loader import SemanticLayer

log = logging.getLogger(__name__)

# Statements that must never appear in generated SQL
_BLOCKLIST_KEYWORDS = frozenset([
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER",
    "CREATE", "TRUNCATE", "GRANT", "REVOKE", "ATTACH",
    "DETACH", "PRAGMA", "VACUUM",
])


class SQLValidator:
    """
    Validates SQL safety and correctness before handing to SQLExecutor.

    Usage:
        validator = SQLValidator()
        ok, err = validator.validate(sql, db_path)
        if not ok:
            result = validator.validate_and_retry(question, sql, err, sl, generator)
    """

    # -----------------------------------------------------------------------
    # Core validation
    # -----------------------------------------------------------------------

    def validate(self, sql: str, db_path: str) -> tuple[bool, str]:
        """
        Run all validation checks in order.

        Returns:
            (True, "")             on success
            (False, error_message) on any failure
        """
        if not sql or not sql.strip():
            return False, "Empty SQL string."

        # 1. Blocklist
        ok, err = self._check_blocklist(sql)
        if not ok:
            return False, err

        # 2. Syntax — must start with SELECT or WITH
        ok, err = self._check_syntax(sql)
        if not ok:
            return False, err

        # 3. Schema — referenced tables must exist
        ok, err = self._check_tables_exist(sql, db_path)
        if not ok:
            return False, err

        # 4. EXPLAIN — SQLite dry-run
        ok, err = self._check_explain(sql, db_path)
        if not ok:
            return False, err

        return True, ""

    # -----------------------------------------------------------------------
    # Individual checks
    # -----------------------------------------------------------------------

    def _check_blocklist(self, sql: str) -> tuple[bool, str]:
        """Reject any SQL that contains write/DDL keywords."""
        upper = sql.upper()
        for kw in _BLOCKLIST_KEYWORDS:
            # Use word-boundary to avoid matching e.g. "CREATED_AT" for "CREATE"
            if re.search(rf"\b{kw}\b", upper):
                return False, f"Only SELECT queries are allowed. Found forbidden keyword: {kw}"
        return True, ""

    def _check_syntax(self, sql: str) -> tuple[bool, str]:
        """SQL must begin with SELECT or WITH (CTEs)."""
        stripped = sql.strip().upper()
        if not (stripped.startswith("SELECT") or stripped.startswith("WITH")):
            return False, f"SQL must start with SELECT or WITH. Got: {sql[:60]!r}"
        return True, ""

    def _check_tables_exist(self, sql: str, db_path: str) -> tuple[bool, str]:
        """Extract table names from SQL and verify each exists in sqlite_master."""
        referenced = self._extract_table_names(sql)
        if not referenced:
            return True, ""  # couldn't parse — let EXPLAIN catch it

        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
            existing = {row[0].lower() for row in cursor.fetchall()}
            conn.close()
        except sqlite3.Error as e:
            return False, f"Could not connect to database: {e}"

        missing = [t for t in referenced if t.lower() not in existing]
        if missing:
            return False, (
                f"SQL references table(s) that do not exist: {missing}. "
                f"Available tables: {sorted(existing)}"
            )
        return True, ""

    def _check_explain(self, sql: str, db_path: str) -> tuple[bool, str]:
        """Run EXPLAIN QUERY PLAN to detect parse errors without executing."""
        try:
            conn = sqlite3.connect(db_path)
            conn.execute(f"EXPLAIN QUERY PLAN {sql}")
            conn.close()
            return True, ""
        except sqlite3.Error as e:
            return False, f"SQL syntax/semantic error: {e}"

    # -----------------------------------------------------------------------
    # Table name extraction (regex-based, good-enough for generated SQL)
    # -----------------------------------------------------------------------

    @staticmethod
    def _extract_table_names(sql: str) -> list[str]:
        """
        Extract bare table names referenced in FROM / JOIN clauses.
        Handles aliases: 'FROM invoices i', 'JOIN vendors v ON ...'
        Does not extract subquery table names (they get checked by EXPLAIN).
        """
        # Normalise whitespace
        normalised = re.sub(r"\s+", " ", sql.strip())

        # Match  FROM table_name [alias]  and  JOIN table_name [alias]
        pattern = re.compile(
            r"\b(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)\b",
            re.IGNORECASE,
        )
        tables = pattern.findall(normalised)
        # Exclude SQL keywords that might follow FROM/JOIN in edge cases
        _kw = {"SELECT", "WHERE", "ON", "SET", "VALUES"}
        return [t for t in tables if t.upper() not in _kw]

    # -----------------------------------------------------------------------
    # Retry loop
    # -----------------------------------------------------------------------

    def validate_and_retry(
        self,
        original_question: str,
        bad_sql: str,
        error_message: str,
        semantic_layer: "SemanticLayer",
        sql_generator: "SQLGenerator",
        max_retries: int = 3,
    ) -> dict[str, Any]:
        """
        Re-prompt the LLM with the error message until the SQL is valid
        or max_retries is exhausted.

        Returns the generator result dict with an added 'retry_count' key.
        """
        attempt = 0
        current_sql = bad_sql
        current_error = error_message

        while attempt < max_retries:
            attempt += 1
            log.warning(
                "SQL validation failed (attempt %d/%d): %s",
                attempt, max_retries, current_error,
            )

            # Build corrective prompt
            sys_p, usr_p = sql_generator.prompt_builder.build_retry_prompt(
                original_question, current_sql, current_error
            )

            # Re-generate
            result = sql_generator.generate(
                original_question,
                system_prompt=sys_p,
                user_message=usr_p,
            )
            result["retry_count"] = attempt

            new_sql = result.get("sql", "")
            if not new_sql:
                current_error = "LLM returned empty SQL on retry."
                continue

            ok, err = self.validate(new_sql, _resolve_db_path(semantic_layer))
            if ok:
                log.info("SQL validated successfully after %d retry/retries.", attempt)
                return result

            current_sql = new_sql
            current_error = err

        # All retries exhausted
        log.error("All %d retry attempts failed. Last error: %s", max_retries, current_error)
        return {
            "sql": current_sql,
            "assumption": "",
            "explanation": f"Could not generate valid SQL after {max_retries} attempts. Last error: {current_error}",
            "retry_count": attempt,
            "validation_error": current_error,
        }


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _resolve_db_path(semantic_layer: "SemanticLayer") -> str:
    """Derive the DB path from the semantic layer config path."""
    import os
    config_dir = os.path.dirname(str(semantic_layer._path))
    project_root = os.path.dirname(config_dir)
    return os.path.join(project_root, "db", "cashflo_sample.db")
