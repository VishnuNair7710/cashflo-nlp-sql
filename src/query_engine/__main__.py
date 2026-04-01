"""
Entry point for: python -m src.query_engine
Runs the Phase 2 CLI test against the live Gemini API.
"""

import sys
from pathlib import Path

# Ensure project root is importable
_project_root = Path(__file__).parents[2]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.query_engine import QueryPipeline

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

db_path = _project_root / "db" / "cashflo_sample.db"
if not db_path.exists():
    console.print(
        f"[red]ERROR:[/red] Database not found at {db_path}\n"
        "Place cashflo_sample.db in the db/ directory first."
    )
    sys.exit(1)

console.rule("[bold cyan]Cashflo NLP-SQL - Phase 2 CLI Test[/bold cyan]")

try:
    pipeline = QueryPipeline(db_path)
except Exception as e:
    console.print(f"[red]Failed to initialise pipeline:[/red] {e}")
    sys.exit(1)

console.print(f"[green]Pipeline ready.[/green] DB: {db_path}\n")

test_questions = [
    "List all vendors on the watchlist",
    "What is the total outstanding amount?",
    "Rank vendors by total invoice value",
]

for q in test_questions:
    console.rule(f"[bold yellow]{q}[/bold yellow]")
    result = pipeline.ask(q)

    sql_display = result.get("sql", "").strip()
    if sql_display:
        console.print(Panel(sql_display, title="Generated SQL", border_style="cyan"))
    else:
        console.print("[red]No SQL generated.[/red]")

    if result.get("error"):
        console.print(f"[red]Error:[/red] {result['error']}")

    meta = Table.grid(padding=(0, 2))
    meta.add_column()
    meta.add_column()
    meta.add_row(
        "[dim]Validation:[/dim]",
        "[green]passed[/green]" if result["validation_passed"] else "[red]failed[/red]",
    )
    if result["retry_count"]:
        meta.add_row("[dim]Retries:[/dim]", str(result["retry_count"]))
    if result["resolved"]["temporal_expressions"]:
        meta.add_row(
            "[dim]Temporal:[/dim]",
            ", ".join(result["resolved"]["temporal_expressions"]),
        )
    if result["ambiguity"]["is_ambiguous"]:
        meta.add_row(
            "[dim]Ambiguity defaults:[/dim]",
            "; ".join(result["ambiguity"]["defaults_applied"])[:80],
        )
    console.print(meta)

    if result.get("assumption"):
        console.print(f"[dim]Assumption:[/dim] {result['assumption']}")

    if result.get("explanation"):
        console.print(Panel(result["explanation"], title="Explanation", border_style="green"))

    exec_result = result.get("result", {})
    rows = exec_result.get("rows", [])
    columns = exec_result.get("columns", [])
    row_count = exec_result.get("row_count", 0)

    if rows and columns:
        tbl = Table(
            title=f"Results ({row_count} row{'s' if row_count != 1 else ''})",
            show_header=True,
            header_style="bold magenta",
        )
        for col in columns:
            tbl.add_column(col, overflow="fold")
        for row in rows[:15]:
            tbl.add_row(*[str(row.get(c, "")) for c in columns])
        console.print(tbl)
        if row_count > 15:
            console.print(f"[dim]... and {row_count - 15} more rows.[/dim]")
    elif exec_result.get("error"):
        console.print(f"[red]Execution error:[/red] {exec_result['error']}")
    else:
        console.print("[yellow]No rows returned.[/yellow]")

    console.print()

console.rule("[bold green]Done[/bold green]")
