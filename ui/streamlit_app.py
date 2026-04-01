"""
Cashflo NLP-SQL — Streamlit Demo UI
=====================================
Interactive demo for the NLP-to-SQL pipeline.

Run:
    cd cashflo-nlp-sql
    streamlit run ui/streamlit_app.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

# ── path setup ─────────────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

# ── page config must be first Streamlit call ───────────────────────────────────
st.set_page_config(
    page_title="Cashflo NLP-SQL",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

from dotenv import load_dotenv
load_dotenv(_PROJECT_ROOT / ".env")

from src.query_engine import QueryPipeline
from src.query_engine.executor import SQLExecutor

_DB_PATH = _PROJECT_ROOT / "db" / "cashflo_sample.db"

# ── Example questions ──────────────────────────────────────────────────────────

EXAMPLE_QUESTIONS = {
    "Simple": [
        "List all vendors on the watchlist",
        "How many invoices were raised this month?",
        "Show all invoices on hold",
    ],
    "Joins": [
        "Show invoices for the Engineering department",
        "Which vendors supplied IT Services products?",
    ],
    "Analytics": [
        "What is the total outstanding amount?",
        "Rank vendors by total invoice value",
        "Show invoice distribution by status",
    ],
    "Complex": [
        "Show monthly invoice volume over time",
        "For each vendor, show the running total of payments received",
        "Compare this quarter vs last quarter invoice volume",
    ],
}

# ── INR formatting ─────────────────────────────────────────────────────────────

_CURRENCY_TOKENS = frozenset({"amount", "total", "value", "revenue", "payment",
                               "outstanding", "balance", "invoiced", "paid", "budget"})

def _is_currency_col(col: str) -> bool:
    return any(t in col.lower() for t in _CURRENCY_TOKENS)

def _fmt_inr(v: float) -> str:
    """Format a number in Indian style (lakhs/crores)."""
    try:
        n = float(v)
    except (TypeError, ValueError):
        return str(v)
    if abs(n) >= 1e7:
        return f"₹{n/1e7:.2f} Cr"
    if abs(n) >= 1e5:
        return f"₹{n/1e5:.2f} L"
    # Standard Indian grouping
    s = f"{abs(n):,.2f}"
    parts = s.split(".")
    integer = parts[0].replace(",", "")
    if len(integer) > 3:
        last3 = integer[-3:]
        rest  = integer[:-3]
        grouped = ",".join(
            rest[max(0, i-2):i] for i in range(len(rest), 0, -2)
        )[::-1].lstrip(",")
        integer = f"{grouped},{last3}" if grouped else last3
    return f"{'−' if n < 0 else ''}₹{integer}.{parts[1]}"

# ── Session state init ─────────────────────────────────────────────────────────

def _init_state() -> None:
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = QueryPipeline(
            db_path=_DB_PATH,
            config_path=_PROJECT_ROOT / "config" / "semantic_layer.yaml",
        )
    if "history" not in st.session_state:
        st.session_state.history = []   # list of result dicts
    if "question_input" not in st.session_state:
        st.session_state.question_input = ""
    if "pending_clarification" not in st.session_state:
        st.session_state.pending_clarification = None   # result dict needing clarification
    if "show_debug" not in st.session_state:
        st.session_state.show_debug = False

_init_state()

# ── Chart rendering ────────────────────────────────────────────────────────────

def _render_chart(viz: dict[str, Any], rows: list[dict], columns: list[str]) -> None:
    """Render a Plotly chart based on the visualization suggestion."""
    try:
        import pandas as pd
        import plotly.express as px
    except ImportError:
        st.info("Install plotly and pandas to enable chart rendering: `pip install plotly pandas`")
        return

    if not rows:
        return

    df = pd.DataFrame(rows, columns=columns)
    chart_type = viz.get("chart_type", "table")
    x  = viz.get("x_axis")
    y  = viz.get("y_axis")
    title = viz.get("title", "")

    try:
        if chart_type == "kpi":
            # Render as metric card(s)
            num_cols = [c for c in columns if _is_currency_col(c) or (df[c].dtype in ("float64", "int64"))]
            metric_cols = st.columns(min(len(num_cols), 3))
            for i, col in enumerate(num_cols[:3]):
                val = df[col].iloc[0]
                label = col.replace("_", " ").title()
                formatted = _fmt_inr(val) if _is_currency_col(col) else f"{val:,.2f}" if isinstance(val, float) else str(val)
                metric_cols[i].metric(label=label, value=formatted)
            return

        if chart_type == "bar" and x and y:
            fig = px.bar(df, x=x, y=y, title=title, text_auto=True)
            fig.update_layout(xaxis_tickangle=-30)

        elif chart_type == "horizontal_bar" and x and y:
            # spec: x=numeric value col, y=category col
            fig = px.bar(df, x=x, y=y, orientation="h", title=title, text_auto=True)
            fig.update_layout(yaxis={"categoryorder": "total ascending"})

        elif chart_type == "grouped_bar" and x and isinstance(y, list):
            import plotly.graph_objects as go
            fig = go.Figure()
            for col in y:
                fig.add_trace(go.Bar(name=col.replace("_", " ").title(), x=df[x], y=df[col]))
            fig.update_layout(barmode="group", title=title)

        elif chart_type == "line" and x and y:
            fig = px.line(df, x=x, y=y, title=title, markers=True)

        elif chart_type == "pie" and x and y:
            fig = px.pie(df, names=x, values=y, title=title)

        else:
            return   # table — handled by dataframe display

        st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.caption(f"Chart could not be rendered: {e}")


# ── Main content ───────────────────────────────────────────────────────────────

st.title("🔍 Cashflo NLP-to-SQL Engine")
st.caption("Ask questions about your Accounts Payable data in plain English.")

if not _DB_PATH.exists():
    st.error(f"Database not found at `{_DB_PATH}`. Please seed the database first.")
    st.stop()

# ── Example question buttons ───────────────────────────────────────────────────

with st.expander("📋 Example questions — click to load", expanded=True):
    for category, questions in EXAMPLE_QUESTIONS.items():
        st.caption(f"**{category}**")
        cols = st.columns(len(questions))
        for i, q in enumerate(questions):
            if cols[i].button(q, key=f"ex_{category}_{i}", use_container_width=True):
                st.session_state.question_input = q
                st.rerun()

# ── Input ──────────────────────────────────────────────────────────────────────

col_input, col_btn = st.columns([5, 1])
question = col_input.text_input(
    label="Your question",
    value=st.session_state.question_input,
    placeholder="Ask a question about your AP data...",
    label_visibility="collapsed",
    key="question_text",
)
ask_clicked = col_btn.button("Ask ▶", type="primary", use_container_width=True)

# ── Clarification handling ─────────────────────────────────────────────────────

if st.session_state.pending_clarification:
    amb = st.session_state.pending_clarification["ambiguity"]
    st.warning(f"**Clarification needed:** {amb.get('clarifying_question', 'Please clarify.')}")
    options = amb.get("options") or []
    if options:
        chosen = st.radio(
            "Choose an interpretation:",
            options,
            index=0,
            key="clarification_choice",
        )
        c1, c2 = st.columns(2)
        if c1.button("Confirm", type="primary"):
            orig_q = st.session_state.pending_clarification["question"]
            combined = f"{orig_q.rstrip('.')} (specifically: {chosen})"
            with st.spinner("Generating SQL..."):
                t0 = time.perf_counter()
                result = st.session_state.pipeline.ask(combined, interactive=False)
                result["processing_time_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            st.session_state.history.append(result)
            st.session_state.pending_clarification = None
            st.session_state.question_input = ""
            st.rerun()
        if c2.button("Use default assumption"):
            orig_q = st.session_state.pending_clarification["question"]
            with st.spinner("Generating SQL..."):
                t0 = time.perf_counter()
                result = st.session_state.pipeline.ask(orig_q, interactive=False)
                result["processing_time_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            st.session_state.history.append(result)
            st.session_state.pending_clarification = None
            st.session_state.question_input = ""
            st.rerun()
    st.divider()

# ── Execute query ──────────────────────────────────────────────────────────────

if ask_clicked and question.strip():
    st.session_state.question_input = ""
    with st.spinner("Thinking..."):
        t0 = time.perf_counter()
        result = st.session_state.pipeline.ask(question.strip(), interactive=True)
        result["processing_time_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    if result.get("needs_clarification"):
        st.session_state.pending_clarification = result
        st.rerun()
    else:
        st.session_state.history.append(result)
        st.rerun()

# ── Display latest result ──────────────────────────────────────────────────────

if st.session_state.history:
    latest = st.session_state.history[-1]

    # Pipeline error banner
    if latest.get("error") and not latest.get("sql"):
        st.error(latest["error"])
    else:
        # SQL
        if latest.get("sql"):
            with st.expander("🗄 Generated SQL", expanded=True):
                st.code(latest["sql"], language="sql")

        # Metadata badges
        badge_cols = st.columns(4)
        badge_cols[0].metric("Validation", "✅ Passed" if latest.get("validation_passed") else "❌ Failed")
        badge_cols[1].metric("Cache", "Hit" if latest.get("from_cache") else "Miss")
        badge_cols[2].metric("Retries", latest.get("retry_count", 0))
        badge_cols[3].metric("Time", f"{latest.get('processing_time_ms', 0):.0f} ms")

        # Assumption
        if latest.get("assumption"):
            st.warning(f"**Assumption:** {latest['assumption']}")

        # Explanation
        if latest.get("explanation"):
            st.info(latest["explanation"])

        # Error during execution
        if latest.get("error"):
            st.error(f"Execution error: {latest['error']}")

        # Ambiguity info (non-blocking)
        amb = latest.get("ambiguity", {})
        if amb.get("is_ambiguous") and amb.get("default_assumption"):
            with st.expander("💡 Ambiguity resolved automatically"):
                st.caption(f"Type: `{amb.get('ambiguity_type')}` | Confidence: {amb.get('confidence', 1.0):.0%}")
                st.caption(f"Default used: {amb['default_assumption']}")

        # Results
        exec_result = latest.get("result", {})
        rows    = exec_result.get("rows", [])
        columns = exec_result.get("columns", [])
        row_count = exec_result.get("row_count", 0)

        if rows and columns:
            st.subheader(f"📊 Results ({row_count} row{'s' if row_count != 1 else ''})")

            # Visualization chart
            viz = latest.get("visualization")
            if viz and viz.get("chart_type") not in ("table", None):
                st.caption(f"Chart type: **{viz['chart_type']}** — {viz.get('reasoning', '')}")
                _render_chart(viz, rows, columns)

            # Dataframe — format currency columns
            try:
                import pandas as pd
                df = pd.DataFrame(rows, columns=columns)
                format_map = {c: "{:,.2f}" for c in columns if _is_currency_col(c) and pd.api.types.is_numeric_dtype(df[c])}
                st.dataframe(df.style.format(format_map), use_container_width=True, hide_index=True)
            except ImportError:
                st.table(rows[:50])

        elif exec_result.get("error"):
            st.error(f"SQL execution error: {exec_result['error']}")
        elif latest.get("sql"):
            st.caption("No rows returned for this query.")

# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Cashflo NLP-SQL")

    # Debug toggle
    st.session_state.show_debug = st.checkbox("🔧 Show debug info", value=st.session_state.show_debug)

    # Cache stats
    cache_stats = st.session_state.pipeline.cache.get_stats()
    st.subheader("📈 Cache Stats")
    c1, c2 = st.columns(2)
    c1.metric("Hits",   cache_stats.get("hits", 0))
    c2.metric("Misses", cache_stats.get("misses", 0))
    st.progress(cache_stats.get("hit_rate", 0.0), text=f"Hit rate: {cache_stats.get('hit_rate', 0.0):.0%}")

    # Reset conversation
    st.divider()
    if st.button("🔄 Reset Conversation", use_container_width=True):
        st.session_state.pipeline.reset_conversation()
        st.session_state.history = []
        st.session_state.pending_clarification = None
        st.toast("Conversation cleared.")
        st.rerun()

    # Conversation history
    if st.session_state.history:
        st.subheader("📜 Conversation History")
        for i, h in enumerate(reversed(st.session_state.history[-10:]), 1):
            q = h.get("question", "")
            with st.expander(f"{i}. {q[:50]}{'…' if len(q) > 50 else ''}", expanded=False):
                if h.get("sql"):
                    st.code(h["sql"], language="sql")
                rows = h.get("result", {}).get("row_count", 0)
                st.caption(f"{rows} rows | cache={'hit' if h.get('from_cache') else 'miss'}")

    # Debug panel
    if st.session_state.show_debug and st.session_state.history:
        latest = st.session_state.history[-1]
        st.subheader("🔧 Debug Info")
        with st.expander("Semantic resolution", expanded=False):
            resolved = latest.get("resolved", {})
            st.json({
                "relevant_tables": resolved.get("relevant_tables", []),
                "synonyms":        resolved.get("synonym_replacements", []),
                "temporal":        resolved.get("temporal_expressions", []),
                "metrics":         resolved.get("metrics_detected", []),
            })
        with st.expander("Visualization suggestion", expanded=False):
            st.json(latest.get("visualization") or {})
        with st.expander("Ambiguity", expanded=False):
            st.json(latest.get("ambiguity") or {})

    # About
    st.divider()
    with st.expander("ℹ About"):
        st.caption(
            "This demo converts plain-English questions into SQL queries against "
            "a sample Accounts Payable database. The semantic layer maps business "
            "terms (e.g. 'bills' → invoices, 'last quarter' → date range) before "
            "sending the prompt to Google Gemini."
        )
        sl_stats = st.session_state.pipeline.semantic_layer.stats()
        st.caption(
            f"Semantic layer: {sl_stats.get('tables', 0)} tables, "
            f"{sl_stats.get('metrics', 0)} metrics, "
            f"{sl_stats.get('total_synonyms', 0)} synonyms"
        )
