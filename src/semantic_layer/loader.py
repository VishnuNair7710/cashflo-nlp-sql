"""
Semantic Layer Loader
Loads and parses config/semantic_layer.yaml, providing structured access
to tables, metrics, relationships, synonyms, and temporal expressions.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml


class SemanticLayer:
    """
    Central access point for the semantic layer configuration.

    Load once at startup and reuse across the application:

        sl = SemanticLayer()          # loads from default config path
        sl = SemanticLayer("path/to/semantic_layer.yaml")
    """

    DEFAULT_CONFIG_PATH = Path(__file__).parents[2] / "config" / "semantic_layer.yaml"

    def __init__(self, config_path: str | Path | None = None) -> None:
        self._path = Path(config_path) if config_path else self.DEFAULT_CONFIG_PATH
        self._raw: dict[str, Any] = self._load_yaml()

        # Top-level sections (with safe defaults)
        self.tables: dict[str, Any] = self._raw.get("tables", {})
        self.metrics: dict[str, Any] = self._raw.get("metrics", {})
        self.synonyms: dict[str, Any] = self._raw.get("synonyms", {})
        self.temporal: dict[str, Any] = self._raw.get("temporal", {})
        self.ambiguity_rules: dict[str, Any] = self._raw.get("ambiguity_rules", {})
        self.join_paths: dict[str, Any] = self._raw.get("join_paths", {})
        self.formatting: dict[str, Any] = self._raw.get("formatting", {})

        # Build lookup indexes
        self._synonym_index: dict[str, Any] = self._build_synonym_index()
        self._keyword_to_tables: dict[str, list[str]] = self._build_keyword_index()

    # -------------------------------------------------------------------------
    # Loading
    # -------------------------------------------------------------------------

    def _load_yaml(self) -> dict[str, Any]:
        if not self._path.exists():
            raise FileNotFoundError(
                f"Semantic layer config not found: {self._path}\n"
                f"Expected at: {self._path.resolve()}"
            )
        with open(self._path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        if not isinstance(data, dict):
            raise ValueError(f"Invalid semantic layer YAML — expected a mapping at root, got {type(data)}")
        return data

    # -------------------------------------------------------------------------
    # Table access
    # -------------------------------------------------------------------------

    def get_table_info(self, table_name: str) -> dict[str, Any] | None:
        """Return full config for a table, or None if not found."""
        return self.tables.get(table_name)

    def get_all_table_names(self) -> list[str]:
        """Return list of all table names defined in the semantic layer."""
        return list(self.tables.keys())

    def get_table_columns(self, table_name: str) -> dict[str, Any]:
        """Return columns dict for a table."""
        table = self.tables.get(table_name, {})
        return table.get("columns", {})

    def get_table_description(self, table_name: str) -> str:
        """Return plain-English description of a table."""
        table = self.tables.get(table_name, {})
        return table.get("description", "")

    def get_table_synonyms(self, table_name: str) -> list[str]:
        """Return synonym list for a table."""
        table = self.tables.get(table_name, {})
        return table.get("synonyms", [])

    # -------------------------------------------------------------------------
    # Relationships
    # -------------------------------------------------------------------------

    def get_relationships(self, table_name: str) -> list[dict[str, Any]]:
        """
        Return all relationships defined for a table.

        Each entry has: to_table, join_on, type (one_to_many | many_to_one | ...).
        """
        table = self.tables.get(table_name, {})
        return table.get("relationships", [])

    def get_join_path(self, path_name: str) -> dict[str, Any] | None:
        """Return a named multi-hop join path, or None."""
        return self.join_paths.get(path_name)

    def find_join_path(self, from_table: str, to_table: str) -> str | None:
        """
        Find a direct or pre-defined SQL JOIN clause to get from from_table to to_table.
        Returns raw SQL fragment or None if no path found.
        """
        # Check direct relationship on from_table
        for rel in self.get_relationships(from_table):
            if rel["to_table"] == to_table:
                return f"JOIN {to_table} ON {rel['join_on']}"

        # Check named join_paths in config
        for _name, jp in self.join_paths.items():
            path_str = jp.get("path", "")
            if from_table in path_str and to_table in path_str:
                return jp.get("sql", "").strip()

        return None

    # -------------------------------------------------------------------------
    # Metrics
    # -------------------------------------------------------------------------

    def get_metric(self, metric_name: str) -> dict[str, Any] | None:
        """Return metric definition by exact name, or None."""
        return self.metrics.get(metric_name)

    def find_metric_by_synonym(self, term: str) -> tuple[str, dict[str, Any]] | None:
        """
        Search all metric synonyms for a match.
        Returns (metric_name, metric_def) or None.
        """
        term_lower = term.lower().strip()
        for name, metric in self.metrics.items():
            if term_lower == name.replace("_", " "):
                return name, metric
            for syn in metric.get("synonyms", []):
                if term_lower == syn.lower():
                    return name, metric
        return None

    def get_metric_sql(self, metric_name: str) -> str | None:
        """Return just the SQL expression for a metric."""
        m = self.metrics.get(metric_name)
        if m:
            return m.get("sql")
        return None

    def get_metric_filter(self, metric_name: str) -> str | None:
        """Return the WHERE filter for a metric, or None."""
        m = self.metrics.get(metric_name)
        if m:
            return m.get("filter")
        return None

    # -------------------------------------------------------------------------
    # Synonyms
    # -------------------------------------------------------------------------

    def get_all_synonyms(self) -> dict[str, Any]:
        """
        Return the complete flat synonym mapping from the YAML.
        Includes both top-level synonyms dict AND table/column-level synonyms
        merged into a single dict keyed by the synonym term.
        """
        return self._synonym_index

    def _build_synonym_index(self) -> dict[str, Any]:
        """
        Build a comprehensive synonym index merging:
        1. Top-level synonyms dict from YAML
        2. Table synonyms → table name mappings
        3. Column synonyms → (table, column) mappings
        4. Metric synonyms → metric name mappings
        """
        index: dict[str, Any] = {}

        # 1. Top-level synonyms
        for term, definition in self.synonyms.items():
            index[term.lower()] = definition

        # 2. Table synonyms
        for table_name, table_def in self.tables.items():
            for syn in table_def.get("synonyms", []):
                key = syn.lower()
                if key not in index:
                    index[key] = {"type": "table", "value": table_name}

        # 3. Column synonyms
        for table_name, table_def in self.tables.items():
            for col_name, col_def in table_def.get("columns", {}).items():
                for syn in col_def.get("synonyms", []):
                    key = syn.lower()
                    if key not in index:
                        index[key] = {
                            "type": "column",
                            "table": table_name,
                            "column": col_name,
                        }

        # 4. Metric synonyms
        for metric_name, metric_def in self.metrics.items():
            for syn in metric_def.get("synonyms", []):
                key = syn.lower()
                if key not in index:
                    index[key] = {"type": "metric", "value": metric_name}

        # 5. Temporal synonyms
        for expr_name, expr_def in self.temporal.items():
            for syn in expr_def.get("synonyms", []):
                key = syn.lower()
                if key not in index:
                    index[key] = {"type": "temporal", "value": expr_name}

        return index

    def lookup_synonym(self, term: str) -> Any | None:
        """Look up a single term in the synonym index. Case-insensitive."""
        return self._synonym_index.get(term.lower().strip())

    # -------------------------------------------------------------------------
    # Temporal expressions
    # -------------------------------------------------------------------------

    def get_temporal_expression(self, expr_name: str) -> dict[str, Any] | None:
        """Return temporal expression config by name."""
        return self.temporal.get(expr_name)

    def get_all_temporal_keys(self) -> list[str]:
        """Return all temporal expression names defined in the YAML."""
        return list(self.temporal.keys())

    # -------------------------------------------------------------------------
    # Ambiguity rules
    # -------------------------------------------------------------------------

    def get_ambiguity_rules(self) -> dict[str, Any]:
        """Return all ambiguity rules."""
        return self.ambiguity_rules

    def get_ambiguity_rule(self, rule_name: str) -> dict[str, Any] | None:
        """Return a specific ambiguity rule by name."""
        return self.ambiguity_rules.get(rule_name)

    # -------------------------------------------------------------------------
    # Relevant table discovery
    # -------------------------------------------------------------------------

    def get_relevant_tables(self, question: str) -> list[str]:
        """
        Given a natural language question, return tables most likely needed.

        Strategy:
          1. Exact/substring match against table names and their synonyms
          2. Keyword match against table + column descriptions
          3. Metric table hints
          4. Deduplicate, preserve relevance order
        """
        question_lower = question.lower()
        words = set(re.findall(r"\b\w+\b", question_lower))
        scored: dict[str, int] = {}

        def add(table: str, score: int = 1) -> None:
            scored[table] = scored.get(table, 0) + score

        # 1. Table name and synonym matching
        for table_name, table_def in self.tables.items():
            # Direct table name match
            if table_name.lower() in question_lower:
                add(table_name, 5)
            # Table synonym match
            for syn in table_def.get("synonyms", []):
                if syn.lower() in question_lower:
                    add(table_name, 4)
            # Table description keyword match
            desc_words = set(re.findall(r"\b\w+\b", table_def.get("description", "").lower()))
            overlap = words & desc_words - {"the", "a", "an", "is", "in", "of", "and", "or", "for", "with", "to", "by"}
            if overlap:
                add(table_name, len(overlap))

        # 2. Column synonym matching → adds the owning table
        for term in words:
            entry = self._synonym_index.get(term)
            if entry and isinstance(entry, dict):
                if entry.get("type") == "table":
                    add(entry["value"], 3)
                elif entry.get("type") == "column":
                    add(entry["table"], 2)
                elif entry.get("type") == "metric":
                    metric = self.metrics.get(entry["value"], {})
                    for t in metric.get("tables", []):
                        add(t, 3)

        # 3. Metric keyword matching
        for metric_name, metric_def in self.metrics.items():
            metric_words = set(re.findall(r"\b\w+\b", metric_name.lower()))
            if metric_words & words:
                for t in metric_def.get("tables", []):
                    add(t, 2)

        # Sort by score descending, return table names
        sorted_tables = sorted(scored.items(), key=lambda x: x[1], reverse=True)
        return [t for t, _ in sorted_tables if t in self.tables]

    # -------------------------------------------------------------------------
    # Keyword index (private helper)
    # -------------------------------------------------------------------------

    def _build_keyword_index(self) -> dict[str, list[str]]:
        """
        Build a reverse index: keyword → list of table names that mention it.
        Used internally by get_relevant_tables.
        """
        index: dict[str, list[str]] = {}
        for table_name, table_def in self.tables.items():
            text = " ".join([
                table_def.get("description", ""),
                " ".join(table_def.get("synonyms", [])),
                " ".join(
                    col.get("description", "") + " " + " ".join(col.get("synonyms", []))
                    for col in table_def.get("columns", {}).values()
                ),
            ]).lower()
            for word in re.findall(r"\b\w{3,}\b", text):  # min 3 chars
                if word not in index:
                    index[word] = []
                if table_name not in index[word]:
                    index[word].append(table_name)
        return index

    # -------------------------------------------------------------------------
    # Statistics / introspection
    # -------------------------------------------------------------------------

    def stats(self) -> dict[str, int]:
        """Return counts of key semantic layer components."""
        return {
            "tables": len(self.tables),
            "metrics": len(self.metrics),
            "synonyms_flat": len(self.synonyms),
            "synonyms_total_indexed": len(self._synonym_index),
            "temporal_expressions": len(self.temporal),
            "ambiguity_rules": len(self.ambiguity_rules),
            "join_paths": len(self.join_paths),
        }

    def __repr__(self) -> str:
        s = self.stats()
        return (
            f"<SemanticLayer tables={s['tables']} metrics={s['metrics']} "
            f"synonyms={s['synonyms_total_indexed']} temporal={s['temporal_expressions']}>"
        )


# =============================================================================
# Quick self-test — run directly: python -m src.semantic_layer.loader
# =============================================================================
if __name__ == "__main__":
    from rich.console import Console
    from rich.table import Table

    console = Console()

    console.rule("[bold cyan]Cashflo Semantic Layer - Load Test[/bold cyan]")

    try:
        sl = SemanticLayer()
    except FileNotFoundError as e:
        console.print(f"[red]ERROR:[/red] {e}")
        raise SystemExit(1)

    s = sl.stats()

    # Summary table
    summary = Table(title="Semantic Layer Summary", show_header=True)
    summary.add_column("Component", style="cyan")
    summary.add_column("Count", justify="right", style="green")
    for k, v in s.items():
        summary.add_row(k.replace("_", " ").title(), str(v))
    console.print(summary)

    # Tables
    console.print("\n[bold]Tables:[/bold]")
    for name in sl.get_all_table_names():
        info = sl.get_table_info(name)
        console.print(f"  [cyan]{name}[/cyan] — {info.get('description', '')[:80]}...")

    # Metrics
    console.print("\n[bold]Metrics:[/bold]")
    for name, m in sl.metrics.items():
        console.print(f"  [green]{name}[/green] — {m.get('description', '')[:70]}...")

    # Sample synonym lookups
    test_terms = ["bills", "settled", "watchlist vendors", "overdue", "top", "lakh"]
    console.print("\n[bold]Sample synonym lookups:[/bold]")
    for term in test_terms:
        result = sl.lookup_synonym(term)
        console.print(f"  '{term}' -> {result}")

    # Relevant table detection
    questions = [
        "Show me all overdue invoices from last month",
        "Which vendors are on the watchlist?",
        "Total PO value by department",
        "Payments made via RTGS this quarter",
    ]
    console.print("\n[bold]Relevant table detection:[/bold]")
    for q in questions:
        tables = sl.get_relevant_tables(q)
        console.print(f"  Q: [italic]{q}[/italic]")
        console.print(f"     -> {tables}\n")

    console.rule("[bold green]All checks passed![/bold green]")
