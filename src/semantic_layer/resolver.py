"""
Semantic Resolver
Transforms natural language questions by:
  - Replacing business synonyms with SQL-friendly terms
  - Detecting and expanding temporal expressions
  - Identifying metric references and returning SQL fragments
  - Detecting ambiguity and returning clarification prompts or safe defaults
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .loader import SemanticLayer


# =============================================================================
# Data classes for resolver output
# =============================================================================

@dataclass
class SynonymResolution:
    """Result of synonym resolution pass."""
    original_question: str
    resolved_question: str
    replacements: list[tuple[str, str]] = field(default_factory=list)  # (original, replacement)
    sql_filters: list[dict[str, Any]] = field(default_factory=list)    # filter hints extracted


@dataclass
class TemporalResolution:
    """Result of temporal expression resolution."""
    original_question: str
    detected_expressions: list[dict[str, Any]] = field(default_factory=list)
    # Each entry: {phrase, expr_name, filter_template, col_placeholder}


@dataclass
class MetricResolution:
    """Result of metric detection."""
    detected_metrics: list[dict[str, Any]] = field(default_factory=list)
    # Each entry: {phrase, metric_name, sql, filter, tables, description}


@dataclass
class AmbiguityResult:
    """Result of ambiguity detection."""
    is_ambiguous: bool
    rules_triggered: list[dict[str, Any]] = field(default_factory=list)
    # Each entry: {rule_name, trigger_phrase, default_assumption, clarification_question}
    default_sql_hints: list[str] = field(default_factory=list)

    # Enhanced fields (Phase 4)
    ambiguity_type: str | None = None          # "metric" | "scope" | "timeframe" | "entity"
    clarifying_question: str | None = None     # Question to present to user
    options: list[str] | None = None           # Possible interpretations
    default_assumption: str | None = None      # Top-level default (first rule)
    confidence: float = 1.0                    # Confidence in the default (0-1)


# =============================================================================
# Resolver
# =============================================================================

class Resolver:
    """
    Applies semantic layer knowledge to enrich and clarify NL questions.

    Usage:
        sl = SemanticLayer()
        r = Resolver(sl)

        syn = r.resolve_synonyms("Show unpaid bills from watchlist vendors")
        temporal = r.resolve_temporal("invoices from last quarter")
        metrics = r.resolve_metrics("total outstanding amount by vendor")
        ambiguity = r.detect_ambiguity("show me top vendors")
    """

    def __init__(self, semantic_layer: SemanticLayer) -> None:
        self.sl = semantic_layer
        self._temporal_patterns = self._compile_temporal_patterns()
        self._metric_patterns = self._compile_metric_patterns()

    # -------------------------------------------------------------------------
    # Synonym Resolution
    # -------------------------------------------------------------------------

    def resolve_synonyms(self, question: str) -> SynonymResolution:
        """
        Replace known business terms with SQL-friendly equivalents.

        Returns a SynonymResolution with:
          - resolved_question: question with terms replaced by canonical SQL names
          - replacements: list of (original_term, replacement) pairs
          - sql_filters: structured filter hints for the query builder
        """
        result = SynonymResolution(original_question=question, resolved_question=question)
        text = question

        # Build sorted synonym list (longer phrases first to avoid partial matches)
        all_synonyms = self.sl.get_all_synonyms()
        sorted_terms = sorted(all_synonyms.keys(), key=len, reverse=True)

        for term in sorted_terms:
            entry = all_synonyms[term]
            if not isinstance(entry, dict):
                continue

            pattern = re.compile(r"\b" + re.escape(term.replace("_", " ")) + r"\b", re.IGNORECASE)
            if pattern.search(text):
                entry_type = entry.get("type")

                if entry_type == "table":
                    canonical = entry["value"]
                    text = pattern.sub(canonical, text)
                    result.replacements.append((term, canonical))

                elif entry_type == "column":
                    canonical = f"{entry['table']}.{entry['column']}"
                    text = pattern.sub(canonical, text)
                    result.replacements.append((term, canonical))

                elif entry_type == "filter":
                    # Extract filter hint and note the replacement
                    filter_hint = self._build_filter_hint(term, entry)
                    if filter_hint:
                        result.sql_filters.append(filter_hint)
                    # Replace in text with a human-readable note
                    canonical_label = self._filter_to_label(entry)
                    text = pattern.sub(canonical_label, text)
                    result.replacements.append((term, canonical_label))

                elif entry_type == "metric":
                    # Leave metric terms as-is (handled by resolve_metrics)
                    pass

                elif entry_type == "temporal":
                    # Leave temporal terms for resolve_temporal
                    pass

                elif entry_type == "multiplier":
                    # Leave multipliers in the text — LLM will handle numeric parsing
                    pass

                elif entry_type == "order":
                    # Leave ordering hints in place
                    pass

        result.resolved_question = text
        return result

    def _build_filter_hint(self, term: str, entry: dict[str, Any]) -> dict[str, Any] | None:
        """Build a structured filter hint from a synonym entry."""
        hint: dict[str, Any] = {"trigger": term}
        if "table" in entry:
            hint["table"] = entry["table"]
        if "column" in entry:
            hint["column"] = entry["column"]
        if "value" in entry:
            hint["operator"] = "="
            hint["value"] = entry["value"]
            hint["sql"] = f"{entry.get('table', '')}.{entry.get('column', '')} = '{entry['value']}'"
        elif "sql" in entry:
            hint["sql"] = entry["sql"]
        else:
            return None
        return hint

    def _filter_to_label(self, entry: dict[str, Any]) -> str:
        """Convert a filter entry to a short human-readable label."""
        if "value" in entry:
            col = entry.get("column", "")
            return f"[{col}={entry['value']}]"
        elif "sql" in entry:
            return f"[{entry['sql'][:40]}]"
        return "[filtered]"

    # -------------------------------------------------------------------------
    # Temporal Resolution
    # -------------------------------------------------------------------------

    def resolve_temporal(self, question: str) -> TemporalResolution:
        """
        Detect time expressions in the question and return SQLite date range info.

        Returns TemporalResolution with detected_expressions, each containing:
          - phrase: the text that matched (e.g., "last month")
          - expr_name: key into semantic_layer.temporal (e.g., "last_month")
          - filter_template: SQLite date filter with {col} placeholder
          - sql_start / sql_end if available
        """
        result = TemporalResolution(original_question=question)
        question_lower = question.lower()

        for pattern, expr_name in self._temporal_patterns:
            match = pattern.search(question_lower)
            if match:
                expr = self.sl.get_temporal_expression(expr_name)
                if not expr:
                    continue
                detection = {
                    "phrase": match.group(0),
                    "expr_name": expr_name,
                    "description": expr.get("description", ""),
                    "filter_template": expr.get("filter_template", ""),
                    "type": expr.get("type", "range"),
                }
                if "sql_start" in expr:
                    detection["sql_start"] = expr["sql_start"]
                if "sql_end" in expr:
                    detection["sql_end"] = expr["sql_end"]
                if "sql_condition" in expr:
                    detection["sql_condition"] = expr["sql_condition"]
                result.detected_expressions.append(detection)

        return result

    def _compile_temporal_patterns(self) -> list[tuple[re.Pattern, str]]:
        """
        Build regex patterns for each temporal expression.
        Longer/more-specific patterns first to avoid early partial matches.
        """
        patterns: list[tuple[re.Pattern, str]] = []

        # Manual high-priority patterns (exact phrase matches)
        priority_phrases = {
            "last 12 months": "last_12_months",
            "trailing twelve months": "last_12_months",
            "last 6 months": "last_6_months",
            "last 90 days": "last_90_days",
            "last 3 months": "last_90_days",
            "last 30 days": "last_30_days",
            "last 7 days": "last_7_days",
            "past week": "last_7_days",
            "past month": "last_30_days",
            "this fiscal year": "this_fy",
            "current fiscal year": "this_fy",
            "fiscal year to date": "fytd",
            "fy ytd": "fytd",
            "year to date": "ytd",
            "this quarter": "this_quarter",
            "current quarter": "this_quarter",
            "last quarter": "last_quarter",
            "previous quarter": "last_quarter",
            "this month": "this_month",
            "current month": "this_month",
            "last month": "last_month",
            "previous month": "last_month",
            "this week": "this_week",
            "last week": "last_7_days",
            "this year": "this_year",
            "current year": "this_year",
            "last year": "last_year",
            "previous year": "last_year",
            "today": "today",
            "ytd": "ytd",
            "q1": "q1_fy",
            "q2": "q2_fy",
            "q3": "q3_fy",
            "q4": "q4_fy",
        }

        for phrase, expr_name in sorted(priority_phrases.items(), key=lambda x: len(x[0]), reverse=True):
            pat = re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE)
            patterns.append((pat, expr_name))

        # Also add patterns from temporal synonyms in YAML
        for expr_name, expr_def in self.sl.temporal.items():
            for syn in expr_def.get("synonyms", []):
                pat = re.compile(r"\b" + re.escape(syn) + r"\b", re.IGNORECASE)
                patterns.append((pat, expr_name))

        return patterns

    # -------------------------------------------------------------------------
    # Metric Resolution
    # -------------------------------------------------------------------------

    def resolve_metrics(self, question: str) -> MetricResolution:
        """
        Detect references to business metrics in the question.

        Returns MetricResolution with detected_metrics, each containing:
          - phrase: matched text in the question
          - metric_name: key in semantic_layer.metrics
          - sql: the aggregation SQL expression
          - filter: optional WHERE clause fragment
          - tables: tables needed for this metric
          - description: human-readable description
        """
        result = MetricResolution()
        question_lower = question.lower()

        for pattern, metric_name in self._metric_patterns:
            if pattern.search(question_lower):
                metric = self.sl.get_metric(metric_name)
                if not metric:
                    continue
                # Avoid duplicate detections for same metric
                already = any(d["metric_name"] == metric_name for d in result.detected_metrics)
                if not already:
                    result.detected_metrics.append({
                        "phrase": pattern.pattern.replace(r"\b", "").replace("(?:", "").replace(")", ""),
                        "metric_name": metric_name,
                        "sql": metric.get("sql", ""),
                        "filter": metric.get("filter"),
                        "tables": metric.get("tables", []),
                        "description": metric.get("description", ""),
                        "format": metric.get("format", "number"),
                    })

        return result

    def _compile_metric_patterns(self) -> list[tuple[re.Pattern, str]]:
        """Build regex patterns for metric detection."""
        patterns: list[tuple[re.Pattern, str]] = []

        for metric_name, metric_def in self.sl.metrics.items():
            phrases = [metric_name.replace("_", " ")]
            phrases.extend(metric_def.get("synonyms", []))

            # Sort longest first
            for phrase in sorted(phrases, key=len, reverse=True):
                escaped = re.escape(phrase)
                pat = re.compile(r"\b" + escaped + r"\b", re.IGNORECASE)
                patterns.append((pat, metric_name))

        return patterns

    # -------------------------------------------------------------------------
    # Ambiguity Detection
    # -------------------------------------------------------------------------

    # Hardcoded enhanced ambiguity rules (supplement YAML rules)
    _ENHANCED_RULES: list[dict[str, Any]] = [
        {
            "rule_name": "top_without_metric",
            "ambiguity_type": "metric",
            "triggers": re.compile(
                r"\b(top|best|worst|leading|highest|lowest)\b.{0,30}"
                r"\b(vendors?|products?|departments?|invoices?|categories?|customers?)\b",
                re.IGNORECASE,
            ),
            "clarifying_question": "What metric should we rank by?",
            "options": ["Total invoice value", "Number of invoices", "Average payment time", "Rating"],
            "default_assumption": "Ranked by total invoice value (grand_total)",
            "confidence": 0.6,
        },
        {
            "rule_name": "vague_size_threshold",
            "ambiguity_type": "scope",
            "triggers": re.compile(
                r"\b(large|small|big|high|low|significant|minor)\b.{0,20}"
                r"\b(invoices?|payments?|amounts?|bills?|orders?)\b",
                re.IGNORECASE,
            ),
            "clarifying_question": "What threshold defines 'large' or 'small'?",
            "options": ["> Rs.10,00,000", "> Rs.5,00,000", "> Rs.1,00,000", "Top 20% by value"],
            "default_assumption": "Large = grand_total > 100000; Small = grand_total < 10000",
            "confidence": 0.5,
        },
        {
            "rule_name": "trend_without_timeframe",
            "ambiguity_type": "timeframe",
            "triggers": re.compile(
                r"\b(trend(?:ing)?|growth|decline|over\s+time|historically|"
                r"how.{0,10}(?:changing|changed|grown|declined))\b",
                re.IGNORECASE,
            ),
            "clarifying_question": "Over what time period should we show the trend?",
            "options": ["Last 6 months", "Last 12 months", "This financial year", "Last 3 months"],
            "default_assumption": "Default time window: last 6 months",
            "confidence": 0.7,
        },
        {
            "rule_name": "compare_without_metric",
            "ambiguity_type": "metric",
            "triggers": re.compile(
                r"\bcompare\b.{0,40}\b(vendors?|departments?|products?|categories?|months?|quarters?)\b",
                re.IGNORECASE,
            ),
            "clarifying_question": "What metric should be compared?",
            "options": ["Total invoice value", "Invoice count", "Average payment time", "Outstanding amount"],
            "default_assumption": "Comparing by total invoice value (SUM(grand_total))",
            "confidence": 0.5,
        },
        {
            "rule_name": "ambiguous_department_scope",
            "ambiguity_type": "entity",
            "triggers": re.compile(
                r"\b(engineering|operations|marketing|hr|human\s+resources|finance)\b"
                r".{0,20}\b(data|invoices?|orders?|payments?|expenses?)\b",
                re.IGNORECASE,
            ),
            "clarifying_question": "Should this apply to all companies or a specific one?",
            "options": ["All companies", "Specific company"],
            "default_assumption": "Across all companies (no company filter applied)",
            "confidence": 0.7,
        },
    ]

    def detect_ambiguity(self, question: str) -> AmbiguityResult:
        """
        Check if the question triggers any ambiguity rules.

        Runs two passes:
          1. YAML-defined rules (backward compatible, populates rules_triggered)
          2. Hardcoded enhanced rules (adds type, clarifying_question, options, confidence)

        Returns AmbiguityResult with all fields populated.
        """
        result = AmbiguityResult(is_ambiguous=False)
        question_lower = question.lower()

        # ------------------------------------------------------------------
        # Pass 1: YAML rules (existing behaviour)
        # ------------------------------------------------------------------
        for rule_name, rule in self.sl.ambiguity_rules.items():
            for phrase in rule.get("trigger_phrases", []):
                if phrase.lower() in question_lower:
                    result.is_ambiguous = True
                    result.rules_triggered.append({
                        "rule_name": rule_name,
                        "trigger_phrase": phrase,
                        "ambiguity": rule.get("ambiguity", ""),
                        "default_assumption": rule.get("default_assumption", ""),
                        "clarification_question": rule.get("clarification_question", ""),
                        "sql_hint": rule.get("sql_hint", ""),
                    })
                    default = rule.get("default_assumption", "")
                    if default:
                        result.default_sql_hints.append(default)
                    break

        # ------------------------------------------------------------------
        # Pass 2: Enhanced hardcoded rules
        # ------------------------------------------------------------------
        for erule in self._ENHANCED_RULES:
            if erule["triggers"].search(question):
                result.is_ambiguous = True
                # Only set enhanced fields once (first match wins)
                if result.ambiguity_type is None:
                    result.ambiguity_type = erule["ambiguity_type"]
                    result.clarifying_question = erule["clarifying_question"]
                    result.options = erule["options"]
                    result.default_assumption = erule["default_assumption"]
                    result.confidence = erule["confidence"]
                # Add to rules_triggered for completeness
                if not any(r["rule_name"] == erule["rule_name"] for r in result.rules_triggered):
                    result.rules_triggered.append({
                        "rule_name": erule["rule_name"],
                        "trigger_phrase": erule["rule_name"],
                        "ambiguity": erule["ambiguity_type"],
                        "default_assumption": erule["default_assumption"],
                        "clarification_question": erule["clarifying_question"],
                        "sql_hint": "",
                    })
                    if erule["default_assumption"] not in result.default_sql_hints:
                        result.default_sql_hints.append(erule["default_assumption"])

        # Set top-level default_assumption from first triggered rule if not set
        if result.is_ambiguous and result.default_assumption is None and result.rules_triggered:
            result.default_assumption = result.rules_triggered[0].get("default_assumption", "")

        return result

    # -------------------------------------------------------------------------
    # Combined enrichment (convenience method)
    # -------------------------------------------------------------------------

    def enrich(self, question: str) -> dict[str, Any]:
        """
        Run all resolution passes and return a combined enrichment dict.

        Returns:
          {
            "original": str,
            "synonyms": SynonymResolution,
            "temporal": TemporalResolution,
            "metrics": MetricResolution,
            "ambiguity": AmbiguityResult,
            "relevant_tables": list[str],
            "sql_filters": list[dict],
          }
        """
        synonyms = self.resolve_synonyms(question)
        temporal = self.resolve_temporal(question)
        metrics = self.resolve_metrics(question)
        ambiguity = self.detect_ambiguity(question)
        relevant_tables = self.sl.get_relevant_tables(question)

        # Merge SQL filters from synonyms + metrics
        sql_filters = list(synonyms.sql_filters)
        for m in metrics.detected_metrics:
            if m.get("filter"):
                sql_filters.append({"sql": m["filter"], "source": "metric", "metric": m["metric_name"]})

        return {
            "original": question,
            "synonyms": synonyms,
            "temporal": temporal,
            "metrics": metrics,
            "ambiguity": ambiguity,
            "relevant_tables": relevant_tables,
            "sql_filters": sql_filters,
        }

    def build_context_prompt(self, question: str) -> str:
        """
        Build a rich context string suitable for including in an LLM prompt.
        Summarises all semantic enrichments in plain text.
        """
        enrichment = self.enrich(question)
        lines: list[str] = []

        lines.append(f"Original question: {question}")

        # Relevant tables
        if enrichment["relevant_tables"]:
            lines.append(f"\nRelevant tables: {', '.join(enrichment['relevant_tables'])}")

        # Synonym replacements
        syn: SynonymResolution = enrichment["synonyms"]
        if syn.replacements:
            lines.append("\nSynonym mappings applied:")
            for orig, replacement in syn.replacements:
                lines.append(f"  '{orig}' → '{replacement}'")

        # SQL filters from synonyms
        if enrichment["sql_filters"]:
            lines.append("\nSQL filter hints:")
            for f in enrichment["sql_filters"]:
                lines.append(f"  WHERE {f.get('sql', '')}")

        # Temporal expressions
        temporal: TemporalResolution = enrichment["temporal"]
        if temporal.detected_expressions:
            lines.append("\nTime expressions detected:")
            for expr in temporal.detected_expressions:
                lines.append(f"  '{expr['phrase']}' → {expr['description']}")
                tmpl = expr.get("filter_template", "").strip()
                if tmpl:
                    lines.append(f"    SQL: {tmpl[:120]}")

        # Metrics
        metrics: MetricResolution = enrichment["metrics"]
        if metrics.detected_metrics:
            lines.append("\nMetrics detected:")
            for m in metrics.detected_metrics:
                lines.append(f"  {m['metric_name']}: {m['sql']}")
                if m.get("filter"):
                    lines.append(f"    WHERE {m['filter']}")

        # Ambiguity
        ambiguity: AmbiguityResult = enrichment["ambiguity"]
        if ambiguity.is_ambiguous:
            lines.append("\nAmbiguity detected — using defaults:")
            for rule in ambiguity.rules_triggered:
                lines.append(f"  {rule['rule_name']}: {rule['default_assumption']}")

        return "\n".join(lines)


# =============================================================================
# Quick self-test
# =============================================================================
if __name__ == "__main__":
    from rich.console import Console
    from rich.panel import Panel

    console = Console()
    sl = SemanticLayer()
    resolver = Resolver(sl)

    test_questions = [
        "Show all unpaid bills from watchlist vendors last month",
        "Total outstanding amount by department this quarter",
        "Top 5 vendors by invoice value YTD",
        "Overdue invoices with rate mismatch",
        "Payments made via NEFT in the last 30 days",
        "Which top vendors have the most invoices?",
    ]

    for q in test_questions:
        console.rule(f"[cyan]{q}[/cyan]")
        context = resolver.build_context_prompt(q)
        console.print(Panel(context, expand=False))
        console.print()
