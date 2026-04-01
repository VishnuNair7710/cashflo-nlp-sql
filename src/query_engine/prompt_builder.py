"""
Prompt Builder
Constructs the LLM system prompt and user message for NL-to-SQL generation.

The prompt is assembled in this order:
  1. System instruction (strict rules + output format)
  2. Schema context (only tables relevant to the question)
  3. Semantic enrichments (synonyms, temporals, metrics, ambiguity defaults)
  4. Five-shot examples covering the query complexity spectrum
  5. Conversation history (last 3 turns)
  6. User question
"""

from __future__ import annotations

from typing import Any

from src.semantic_layer.loader import SemanticLayer
from src.semantic_layer.resolver import Resolver


# ---------------------------------------------------------------------------
# Column lists: canonical compact representation used in schema context
# Keeps prompts tight — full details live in the YAML for the resolver
# ---------------------------------------------------------------------------
_TABLE_SCHEMA: dict[str, str] = {
    "companies": (
        "id, name, gstin, pan, "
        "state_code [27=Maharashtra/Mumbai, 29=Karnataka/Bangalore], "
        "city, is_buyer"
    ),
    "departments": (
        "id, company_id FK->companies, name [Engineering/Operations/Marketing/HR], "
        "head_name, head_email, budget_annual DECIMAL"
    ),
    "vendors": (
        "id, name, gstin, pan, state_code, city, "
        "payment_terms_days [15/30/45/60], "
        "is_watchlist [1=flagged], "
        "rating [A=Excellent/B=Good/C=Average/D=Poor], "
        "onboarded_date DATE"
    ),
    "products": (
        "id, code [SRV-001/HW-001/...], name, "
        "category [IT Services/Hardware/Stationery/Facility/Consulting/Logistics/Chemicals], "
        "hsn_code, unit [NOS/MOS/PKT/DAY], standard_rate DECIMAL"
    ),
    "purchase_orders": (
        "id, po_number, company_id FK->companies, vendor_id FK->vendors, "
        "department_id FK->departments, po_date DATE, total_amount DECIMAL, "
        "status [draft/approved/partially_received/received/closed/cancelled], "
        "approved_by, created_at TIMESTAMP"
    ),
    "po_line_items": (
        "id, po_id FK->purchase_orders, product_id FK->products, "
        "quantity DECIMAL, unit_rate DECIMAL, total_amount DECIMAL, tax_rate DECIMAL"
    ),
    "grns": (
        "id, grn_number, po_id FK->purchase_orders, vendor_id FK->vendors, "
        "grn_date DATE, received_by, status [draft/confirmed/partial]"
    ),
    "grn_line_items": (
        "id, grn_id FK->grns, product_id FK->products, "
        "po_line_item_id FK->po_line_items, "
        "quantity_received DECIMAL, quantity_rejected DECIMAL, remarks"
    ),
    "invoices": (
        "id, invoice_number, vendor_id FK->vendors, company_id FK->companies, "
        "po_id FK->purchase_orders, invoice_date DATE, due_date DATE, "
        "total_taxable_amount DECIMAL, total_tax DECIMAL, grand_total DECIMAL, "
        "currency [INR], "
        "status [received/validated/approved/rejected/on_hold/paid/partially_paid], "
        "deviation_type [NULL/Rate Mismatch/Amount Mismatch > 10%%/Missing GRN], "
        "deviation_details, approved_by, approval_date DATE, created_at TIMESTAMP"
    ),
    "invoice_line_items": (
        "id, invoice_id FK->invoices, product_id FK->products, "
        "description, hsn_code, quantity DECIMAL, unit_rate DECIMAL, "
        "total_amount DECIMAL, cgst DECIMAL, sgst DECIMAL, igst DECIMAL"
    ),
    "payments": (
        "id, invoice_id FK->invoices, payment_date DATE, amount DECIMAL, "
        "payment_mode [NEFT/RTGS/UPI/cheque], reference_number, bank_account"
    ),
    "approval_matrix": (
        "id, min_amount DECIMAL, max_amount DECIMAL, "
        "approver_role [Auto/Department Head/Finance Controller/CFO], "
        "approver_name, approver_email"
    ),
}

# Canonical join conditions — used to emit only relevant JOINs
_ALL_JOINS: list[tuple[str, str, str]] = [
    ("invoices", "vendors",          "i.vendor_id = v.id"),
    ("invoices", "companies",        "i.company_id = co.id"),
    ("invoices", "purchase_orders",  "i.po_id = po.id"),
    ("purchase_orders", "vendors",   "po.vendor_id = v.id"),
    ("purchase_orders", "departments","po.department_id = d.id"),
    ("purchase_orders", "companies", "po.company_id = co.id"),
    ("po_line_items", "purchase_orders", "pli.po_id = po.id"),
    ("po_line_items", "products",    "pli.product_id = p.id"),
    ("invoice_line_items", "invoices",   "ili.invoice_id = i.id"),
    ("invoice_line_items", "products",   "ili.product_id = p.id"),
    ("grns", "purchase_orders",      "g.po_id = po.id"),
    ("grns", "vendors",              "g.vendor_id = v.id"),
    ("grn_line_items", "grns",       "gli.grn_id = g.id"),
    ("grn_line_items", "products",   "gli.product_id = p.id"),
    ("grn_line_items", "po_line_items", "gli.po_line_item_id = pli.id"),
    ("payments", "invoices",         "p.invoice_id = i.id"),
    ("departments", "companies",     "d.company_id = co.id"),
]

# ---------------------------------------------------------------------------
# System prompt — immutable rules section
# ---------------------------------------------------------------------------
_SYSTEM_PROMPT = """You are an expert SQL analyst for an Indian B2B Accounts Payable automation platform running on SQLite.
Generate precise SQL queries from natural language questions.

STRICT RULES:
- SQLite syntax ONLY: use DATE('now'), strftime(), julianday(). Never use MySQL/PostgreSQL functions.
- Always use table aliases (e.g. SELECT i.invoice_number FROM invoices i)
- Never use SELECT * — always name columns explicitly
- Use ROUND(value, 2) for all decimal outputs
- Add LIMIT for "top N" queries; default to LIMIT 10 when unspecified
- All monetary amounts are INR. 1 lakh = 100000, 1 crore = 10000000
- Handle NULLs with COALESCE() where relevant
- OVERDUE definition: status NOT IN ('paid','rejected') AND due_date < DATE('now')
- REVENUE / PAID definition: SUM(grand_total) WHERE status = 'paid'
- OUTSTANDING definition: SUM(grand_total) WHERE status IN ('approved','validated','on_hold','received','partially_paid')
- For department queries join: invoices -> purchase_orders -> departments
- For inter-state (IGST): companies.state_code != vendors.state_code; intra-state: codes match
- Respond ONLY with valid JSON — no markdown, no preamble:
  {"sql": "...", "assumption": "...", "explanation": "..."}"""

# ---------------------------------------------------------------------------
# Few-shot examples
# ---------------------------------------------------------------------------
_FEW_SHOT_EXAMPLES: list[dict[str, str]] = [
    {
        "q": "List all vendors on the watchlist.",
        "a": (
            '{"sql": "SELECT v.id, v.name, v.rating, v.city, v.payment_terms_days'
            ' FROM vendors v WHERE v.is_watchlist = 1 ORDER BY v.name",'
            ' "assumption": "Watchlist vendors have is_watchlist = 1",'
            ' "explanation": "Filtered vendors table for flagged watchlist entries."}'
        ),
    },
    {
        "q": "Show me all invoices for the Engineering department.",
        "a": (
            '{"sql": "SELECT i.invoice_number, v.name AS vendor_name,'
            ' ROUND(i.grand_total, 2) AS grand_total, i.status, i.invoice_date'
            ' FROM invoices i'
            ' JOIN purchase_orders po ON i.po_id = po.id'
            ' JOIN departments d ON po.department_id = d.id'
            ' JOIN vendors v ON i.vendor_id = v.id'
            " WHERE d.name = 'Engineering' ORDER BY i.invoice_date DESC\","
            ' "assumption": "Invoices linked to departments via purchase_orders",'
            ' "explanation": "Joined invoices->purchase_orders->departments, filtered for Engineering."}'
        ),
    },
    {
        "q": "Which product has the highest total invoiced value?",
        "a": (
            '{"sql": "SELECT p.name AS product_name, p.category,'
            ' ROUND(SUM(ili.total_amount), 2) AS total_invoiced_value'
            ' FROM invoice_line_items ili'
            ' JOIN products p ON ili.product_id = p.id'
            ' GROUP BY p.id, p.name, p.category'
            ' ORDER BY total_invoiced_value DESC LIMIT 1",'
            ' "assumption": "Using invoice_line_items.total_amount (pre-tax line value)",'
            ' "explanation": "Summed line item values per product and returned the highest."}'
        ),
    },
    {
        "q": "For each vendor, show the running total of payments received.",
        "a": (
            '{"sql": "SELECT v.name AS vendor_name, p.payment_date,'
            ' ROUND(p.amount, 2) AS amount,'
            ' ROUND(SUM(p.amount) OVER (PARTITION BY v.id ORDER BY p.payment_date), 2) AS running_total'
            ' FROM payments p'
            ' JOIN invoices i ON p.invoice_id = i.id'
            ' JOIN vendors v ON i.vendor_id = v.id'
            ' ORDER BY v.name, p.payment_date",'
            ' "assumption": "Running total partitioned by vendor, ordered by payment date",'
            ' "explanation": "Used a window SUM OVER PARTITION BY vendor to compute running totals."}'
        ),
    },
    {
        "q": "Show me all unpaid bills.",
        "a": (
            '{"sql": "SELECT i.invoice_number, v.name AS vendor_name,'
            ' ROUND(i.grand_total, 2) AS grand_total, i.status, i.due_date'
            ' FROM invoices i'
            ' JOIN vendors v ON i.vendor_id = v.id'
            " WHERE i.status NOT IN ('paid', 'rejected')"
            ' ORDER BY i.due_date ASC LIMIT 50",'
            ' "assumption": "Resolved: bills->invoices, unpaid->status not paid/rejected",'
            ' "explanation": "Found all invoices not yet paid or rejected, ordered by due date."}'
        ),
    },
]


class PromptBuilder:
    """
    Builds the two-part prompt (system + user) for the LLM.

    The system message contains all static rules and few-shot examples.
    The user message is assembled fresh per question with dynamic schema
    context and semantic enrichments.
    """

    def __init__(self, semantic_layer: SemanticLayer) -> None:
        self.sl = semantic_layer
        self.resolver = Resolver(semantic_layer)

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def build_system_prompt(self) -> str:
        """Return the static system prompt including few-shot examples."""
        lines: list[str] = [_SYSTEM_PROMPT, "", "FEW-SHOT EXAMPLES:"]
        for i, ex in enumerate(_FEW_SHOT_EXAMPLES, 1):
            lines.append(f"\nExample {i}:")
            lines.append(f'Q: "{ex["q"]}"')
            lines.append(f"A: {ex['a']}")
        return "\n".join(lines)

    def build_user_message(
        self,
        question: str,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> str:
        """
        Build the user-facing part of the prompt:
          - Schema context (relevant tables + joins only)
          - Semantic enrichments (synonyms, temporal, metrics, ambiguity)
          - Conversation history (last 3 turns)
          - The actual question
        """
        enrichment = self.resolver.enrich(question)
        relevant_tables = enrichment["relevant_tables"]

        # Ensure at minimum the top-3 tables are included even if scoring missed them
        if not relevant_tables:
            relevant_tables = list(_TABLE_SCHEMA.keys())[:5]

        parts: list[str] = []

        # 1. Schema context
        parts.append(self._build_schema_section(relevant_tables))

        # 2. Semantic enrichments
        semantic_section = self._build_semantic_section(enrichment)
        if semantic_section:
            parts.append(semantic_section)

        # 3. Conversation history (last 3 turns max)
        if conversation_history:
            history_section = self._build_history_section(conversation_history)
            if history_section:
                parts.append(history_section)

        # 4. Question
        parts.append(f"QUESTION: {question}")

        return "\n\n".join(parts)

    def build_prompt(
        self,
        question: str,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> tuple[str, str]:
        """
        Convenience method returning (system_prompt, user_message) tuple.
        The caller passes system_prompt as the system role and user_message
        as the user role to the LLM API.
        """
        return self.build_system_prompt(), self.build_user_message(question, conversation_history)

    # -----------------------------------------------------------------------
    # Schema section
    # -----------------------------------------------------------------------

    def _build_schema_section(self, relevant_tables: list[str]) -> str:
        lines: list[str] = ["DATABASE SCHEMA (SQLite):"]

        # Emit only relevant table definitions
        for table in relevant_tables:
            if table in _TABLE_SCHEMA:
                lines.append(f"\n{table}({_TABLE_SCHEMA[table]})")

        # Emit only joins between pairs of relevant tables
        relevant_set = set(relevant_tables)
        join_lines: list[str] = []
        for t1, t2, cond in _ALL_JOINS:
            if t1 in relevant_set and t2 in relevant_set:
                join_lines.append(f"  {t1}.* JOIN {t2} ON {cond}")

        if join_lines:
            lines.append("\nRELEVANT JOINS:")
            lines.extend(join_lines)

        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # Semantic enrichment section
    # -----------------------------------------------------------------------

    def _build_semantic_section(self, enrichment: dict[str, Any]) -> str:
        lines: list[str] = []

        # Synonym replacements
        syn = enrichment["synonyms"]
        if syn.replacements:
            lines.append("SYNONYM MAPPINGS:")
            for orig, replacement in syn.replacements:
                lines.append(f"  '{orig}' -> '{replacement}'")

        # SQL filter hints
        if enrichment["sql_filters"]:
            lines.append("SQL FILTER HINTS (apply these in WHERE clause):")
            for f in enrichment["sql_filters"]:
                sql_hint = f.get("sql", "")
                if sql_hint:
                    lines.append(f"  {sql_hint}")

        # Temporal expressions
        temporal = enrichment["temporal"]
        if temporal.detected_expressions:
            lines.append("TIME EXPRESSION MAPPINGS:")
            for expr in temporal.detected_expressions:
                lines.append(f"  '{expr['phrase']}' = {expr['description']}")
                tmpl = expr.get("filter_template", "").strip()
                if tmpl:
                    # Show the filter template with a generic column placeholder
                    compact = tmpl.replace("\n", " ").replace("    ", " ")[:200]
                    lines.append(f"  SQLite filter: {compact}")

        # Metric SQL fragments
        metrics = enrichment["metrics"]
        if metrics.detected_metrics:
            lines.append("METRIC DEFINITIONS:")
            for m in metrics.detected_metrics:
                lines.append(f"  {m['metric_name']}: {m['sql']}")
                if m.get("filter"):
                    lines.append(f"    WHERE {m['filter']}")

        # Ambiguity defaults
        ambiguity = enrichment["ambiguity"]
        if ambiguity.is_ambiguous:
            lines.append("AMBIGUITY RESOLUTION (using these defaults):")
            for rule in ambiguity.rules_triggered:
                lines.append(f"  [{rule['rule_name']}] {rule['default_assumption']}")

        return "\n".join(lines) if lines else ""

    # -----------------------------------------------------------------------
    # Conversation history section
    # -----------------------------------------------------------------------

    def _build_history_section(self, history: list[dict[str, str]]) -> str:
        # Take last 3 turns (each turn = user + assistant)
        recent = history[-6:] if len(history) > 6 else history
        if not recent:
            return ""
        lines = ["CONVERSATION HISTORY:"]
        for turn in recent:
            role = turn.get("role", "user").upper()
            content = turn.get("content", "")[:300]  # truncate long SQL responses
            lines.append(f"  {role}: {content}")
        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # Retry prompt (used by SQLValidator on failure)
    # -----------------------------------------------------------------------

    def build_retry_prompt(
        self,
        original_question: str,
        bad_sql: str,
        error_message: str,
    ) -> tuple[str, str]:
        """Build a corrective prompt when the first SQL had an error."""
        system = self.build_system_prompt()
        schema_context = self._build_schema_section(
            self.sl.get_relevant_tables(original_question) or list(_TABLE_SCHEMA.keys())
        )
        user = (
            f"{schema_context}\n\n"
            f"PREVIOUS ATTEMPT HAD AN ERROR:\n"
            f"  SQL: {bad_sql}\n"
            f"  Error: {error_message}\n\n"
            f"Please fix the SQL for this question:\n"
            f"QUESTION: {original_question}"
        )
        return system, user
