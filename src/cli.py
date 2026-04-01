"""
Cashflo NLP-SQL — Interactive CLI (Rich REPL)
===============================================
Quick-test interface for the NLP-to-SQL pipeline.

Usage:
    cd cashflo-nlp-sql
    python -m src.cli

Commands inside the REPL:
    quit / exit / q    Exit
    reset              Clear conversation history
    help               Show this help

Environment:
    Requires GEMINI_API_KEY in the environment or .env file.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# ── path setup ─────────────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(_PROJECT_ROOT / ".env")

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from rich import box

from src.query_engine import QueryPipeline

# ── Constants ──────────────────────────────────────────────────────────────────

_DB_PATH     = _PROJECT_ROOT / "db" / "cashflo_sample.db"
_CONFIG_PATH = _PROJECT_ROOT / "config" / "semantic_layer.yaml"

_CURRENCY_TOKENS = frozenset({
    "amount", "total", "value", "revenue", "payment",
    "outstanding", "balance", "invoiced", "paid", "budget", "running",
})

console = Console()


# ── Helpers ────────────────────────────────────────────────────────────────────

def _is_currency_col(col: str) -> bool:
    return any(t in col.lower() for t in _CURRENCY_TOKENS)


def _fmt_inr(v: object) -> str:
    """Format a number in Indian style (lakhs/crores)."""
    try:
        n = float(str(v).replace(",", ""))
    except (TypeError, ValueError):
        return str(v)
    if abs(n) >= 1e7:
        return f"₹{n/1e7:.2f} Cr"
    if abs(n) >= 1e5:
        return f"₹{n/1e5:.2f} L"
    s = f"{abs(n):,.2f}"
    parts = s.split(".")
    integer = parts[0].replace(",", "")
    if len(integer) > 3:
        last3 = integer[-3:]
        rest = integer[:-3]
        grouped = ",".join(
            rest[max(0, i - 2):i] for i in range(len(rest), 0, -2)
        )[::-1].lstrip(",")
        integer = f"{grouped},{last3}" if grouped else last3
    return f"{'−' if n < 0 else ''}₹{integer}.{parts[1]}"


def _fmt_cell(col: str, val: object) -> str:
    if val is None:
        return "[dim]NULL[/dim]"
    if _is_currency_col(col):
        try:
            float(str(val).replace(",", ""))
            return _fmt_inr(val)
        except (TypeError, ValueError):
            pass
    return str(val)


def _print_help() -> None:
    console.print(Panel(
        "[bold]Commands:[/bold]\n"
        "  [cyan]quit[/cyan] / [cyan]exit[/cyan] / [cyan]q[/cyan]  — Exit the REPL\n"
        "  [cyan]reset[/cyan]                — Clear conversation history\n"
        "  [cyan]help[/cyan]                 — Show this help\n\n"
        "[bold]Tips:[/bold]\n"
        "  • Ask in plain English, e.g. [italic]\"What is the total outstanding amount?\"[/italic]\n"
        "  • Follow-up questions use conversation context automatically\n"
        "  • Ambiguous questions will prompt for clarification",
        title="[bold blue]Cashflo NLP-SQL CLI[/bold blue]",
        border_style="blue",
    ))


def _print_result(result: dict, elapsed_ms: float) -> None:
    """Render a pipeline result dict using Rich."""

    # ── SQL ───────────────────────────────────────────────────────────────────
    sql = result.get("sql", "")
    if sql:
        console.print(Panel(
            Syntax(sql, "sql", theme="monokai", word_wrap=True),
            title="[bold green]Generated SQL[/bold green]",
            border_style="green",
            padding=(0, 1),
        ))

    # ── Metadata badges ───────────────────────────────────────────────────────
    cache_str  = "[green]HIT[/green]"  if result.get("from_cache")        else "[yellow]MISS[/yellow]"
    valid_str  = "[green]PASS[/green]" if result.get("validation_passed") else "[red]FAIL[/red]"
    retry_str  = str(result.get("retry_count", 0))
    time_str   = f"{elapsed_ms:.0f} ms"

    meta = Text()
    meta.append("  Validation: "); meta.append_text(Text.from_markup(valid_str))
    meta.append("  | Cache: ");    meta.append_text(Text.from_markup(cache_str))
    meta.append(f"  | Retries: {retry_str}")
    meta.append(f"  | Time: {time_str}")
    console.print(meta)

    # ── Assumption / explanation ──────────────────────────────────────────────
    if result.get("assumption"):
        console.print(f"[yellow]Assumption:[/yellow] {result['assumption']}")

    if result.get("explanation"):
        console.print(Panel(
            result["explanation"],
            title="[bold]Explanation[/bold]",
            border_style="dim",
            padding=(0, 1),
        ))

    # ── Execution error ───────────────────────────────────────────────────────
    if result.get("error"):
        console.print(f"[bold red]Error:[/bold red] {result['error']}")
        return

    # ── Results table ─────────────────────────────────────────────────────────
    exec_result = result.get("result", {})
    rows    = exec_result.get("rows", [])
    columns = exec_result.get("columns", [])
    row_count = exec_result.get("row_count", 0)

    if exec_result.get("error"):
        console.print(f"[bold red]SQL execution error:[/bold red] {exec_result['error']}")
        return

    if not rows:
        console.print("[dim]No rows returned.[/dim]")
        return

    # Cap display at 50 rows to keep output readable
    display_rows = rows[:50]
    truncated    = row_count > 50

    table = Table(
        box=box.SIMPLE,
        show_header=True,
        header_style="bold cyan",
        row_styles=["", "dim"],
        pad_edge=False,
    )
    for col in columns:
        justify = "right" if _is_currency_col(col) else "left"
        table.add_column(col.replace("_", " ").title(), justify=justify, no_wrap=False)

    for row in display_rows:
        table.add_row(*[_fmt_cell(col, row.get(col)) for col in columns])

    suffix = f" [dim](showing 50 of {row_count})[/dim]" if truncated else ""
    console.print(Panel(
        table,
        title=f"[bold]Results — {row_count} row{'s' if row_count != 1 else ''}[/bold]{suffix}",
        border_style="cyan",
        padding=(0, 0),
    ))

    # ── Visualization hint ────────────────────────────────────────────────────
    viz = result.get("visualization")
    if viz and viz.get("chart_type") not in ("table", None):
        console.print(
            f"[dim]Chart suggestion: [bold]{viz['chart_type']}[/bold] "
            f"(x={viz.get('x_axis')}, y={viz.get('y_axis')}) — {viz.get('reasoning', '')}[/dim]"
        )


def _handle_clarification(pipeline: QueryPipeline, result: dict) -> dict | None:
    """
    Interactively prompt the user to resolve an ambiguous question.
    Returns the follow-up result, or None if the user chose to skip.
    """
    amb = result.get("ambiguity", {})
    cq  = amb.get("clarifying_question", "Please clarify your question.")
    options = amb.get("options") or []

    console.print(Panel(
        f"[yellow]{cq}[/yellow]",
        title="[bold yellow]Clarification needed[/bold yellow]",
        border_style="yellow",
    ))

    if not options:
        console.print("[dim]No options available — proceeding with default assumption.[/dim]")
        return None

    for i, opt in enumerate(options, 1):
        console.print(f"  [cyan]{i}[/cyan]. {opt}")
    console.print(f"  [cyan]0[/cyan]. Proceed with default assumption")

    while True:
        try:
            raw = console.input("\n[bold]Choice (number):[/bold] ").strip()
        except (EOFError, KeyboardInterrupt):
            return None

        if raw == "0":
            return None

        try:
            choice = int(raw) - 1
            if 0 <= choice < len(options):
                chosen = options[choice]
                break
        except ValueError:
            pass
        console.print("[red]Invalid choice, try again.[/red]")

    orig_q   = result["question"]
    combined = f"{orig_q.rstrip('.')} (specifically: {chosen})"
    console.print(f"[dim]Re-running: {combined}[/dim]")
    with console.status("Generating SQL..."):
        t0  = time.perf_counter()
        res = pipeline.ask(combined, interactive=False)
        ms  = round((time.perf_counter() - t0) * 1000, 1)
    _print_result(res, ms)
    return res


# ── REPL ───────────────────────────────────────────────────────────────────────

def run() -> None:
    console.print()
    console.print(Panel(
        "[bold blue]Cashflo NLP-to-SQL[/bold blue]  [dim]Interactive CLI[/dim]\n"
        "Ask questions about your Accounts Payable data in plain English.\n"
        "Type [cyan]help[/cyan] for commands, [cyan]quit[/cyan] to exit.",
        border_style="blue",
        padding=(0, 1),
    ))

    if not _DB_PATH.exists():
        console.print(f"[bold red]Error:[/bold red] Database not found at [bold]{_DB_PATH}[/bold].")
        console.print("Run the database seeder first:  python db/seed.py")
        sys.exit(1)

    with console.status("Loading pipeline..."):
        pipeline = QueryPipeline(db_path=_DB_PATH, config_path=_CONFIG_PATH)

    console.print("[green]Pipeline ready.[/green]\n")

    while True:
        try:
            question = console.input("[bold blue]>[/bold blue] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not question:
            continue

        # ── Built-in commands ─────────────────────────────────────────────────
        if question.lower() in ("quit", "exit", "q"):
            console.print("[dim]Goodbye.[/dim]")
            break

        if question.lower() == "reset":
            pipeline.reset_conversation()
            console.print("[green]Conversation cleared.[/green]")
            continue

        if question.lower() == "help":
            _print_help()
            continue

        # ── Run query ─────────────────────────────────────────────────────────
        with console.status("Thinking..."):
            t0     = time.perf_counter()
            result = pipeline.ask(question, interactive=True)
            ms     = round((time.perf_counter() - t0) * 1000, 1)

        if result.get("needs_clarification"):
            _handle_clarification(pipeline, result)
        else:
            _print_result(result, ms)

        console.print()


if __name__ == "__main__":
    run()
