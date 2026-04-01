"""
Query Engine Package — NL-to-SQL Pipeline
==========================================
Orchestrates the full question-to-answer pipeline:

  question
    -> QueryCache      (return cached result if similar question seen before)
    -> ConversationManager (detect follow-ups, build context)
    -> Resolver        (synonym / temporal / metric / ambiguity enrichment)
    -> PromptBuilder   (schema context + few-shot + semantic hints)
    -> SQLGenerator    (Gemini LLM call)
    -> SQLValidator    (blocklist + schema + EXPLAIN; retry loop)
    -> SQLExecutor     (run SQL, get rows)
    -> SQLExplainer    (plain-English explanation)
    -> ConversationManager.add_exchange()
    -> QueryCache.store()
    -> structured result dict

Usage:
    pipeline = QueryPipeline("db/cashflo_sample.db")
    result = pipeline.ask("Show overdue invoices from last month")
    print(result["sql"])
    print(result["explanation"])
    for row in result["result"]["rows"]:
        print(row)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from src.semantic_layer.loader import SemanticLayer
from src.semantic_layer.resolver import Resolver
from src.query_engine.prompt_builder import PromptBuilder
from src.query_engine.sql_generator import SQLGenerator
from src.query_engine.sql_validator import SQLValidator
from src.query_engine.executor import SQLExecutor
from src.query_engine.explainer import SQLExplainer
from src.conversation.manager import ConversationManager
from src.conversation.cache import QueryCache
from src.visualization.suggester import VisualizationSuggester

log = logging.getLogger(__name__)


class QueryPipeline:
    """
    End-to-end NL-to-SQL pipeline for the Cashflo AP platform.

    Args:
        db_path:      Path to the SQLite database file.
        config_path:  Optional path to semantic_layer.yaml.
                      Defaults to config/semantic_layer.yaml relative to project root.
    """

    def __init__(
        self,
        db_path: str | Path,
        config_path: str | Path | None = None,
    ) -> None:
        self.db_path = str(Path(db_path).resolve())

        self.semantic_layer = SemanticLayer(config_path)
        self.resolver = Resolver(self.semantic_layer)
        self.prompt_builder = PromptBuilder(self.semantic_layer)
        self.sql_generator = SQLGenerator(self.semantic_layer)
        self.sql_validator = SQLValidator()
        self.sql_executor = SQLExecutor()
        self.sql_explainer = SQLExplainer()

        # Phase 3: multi-turn conversation + query caching
        self.conversation = ConversationManager()
        self.cache = QueryCache()

        # Phase 4: visualization suggestions
        self.viz_suggester = VisualizationSuggester()

        log.info("QueryPipeline ready. DB: %s  %s", self.db_path, self.semantic_layer)

    # -----------------------------------------------------------------------
    # Main pipeline method
    # -----------------------------------------------------------------------

    def ask(
        self,
        question: str,
        conversation_history: list[dict[str, str]] | None = None,
        interactive: bool = False,
    ) -> dict[str, Any]:
        """
        Full NL-to-SQL pipeline with conversation awareness, caching,
        visualization suggestions, and interactive ambiguity handling.

        Args:
            question:             Plain-English question from the user.
            conversation_history: Optional explicit history to pass to the LLM
                                  (overrides the manager's tracked history when supplied).
            interactive:          If True and the question is ambiguous, return early
                                  with needs_clarification=True before calling the LLM.

        Returns:
            {
                "question":           str,      original question
                "resolved":           dict,     semantic enrichment details
                "ambiguity":          dict,     ambiguity check result (enhanced)
                "sql":                str,      the generated SELECT statement
                "assumption":         str,      LLM's stated assumption
                "explanation":        str,      plain-English explanation
                "result":             dict,     {columns, rows, row_count, error}
                "retry_count":        int,      how many LLM retries were needed
                "validation_passed":  bool,
                "from_cache":         bool,     True when result came from cache
                "followup":           dict,     follow-up context if detected
                "visualization":      dict|None chart type recommendation
                "needs_clarification":bool,     True when interactive + ambiguous
                "error":              str|None, pipeline-level error if any
            }
        """
        result: dict[str, Any] = {
            "question": question,
            "resolved": {},
            "ambiguity": {},
            "sql": "",
            "assumption": "",
            "explanation": "",
            "result": {"columns": [], "rows": [], "row_count": 0, "error": None},
            "retry_count": 0,
            "validation_passed": False,
            "from_cache": False,
            "followup": {"is_followup": False, "modification_type": "", "hint": ""},
            "visualization": None,
            "needs_clarification": False,
            "error": None,
        }

        try:
            # ------------------------------------------------------------------
            # Step 0: Cache lookup (skip for follow-ups — context may differ)
            # ------------------------------------------------------------------
            is_followup = self.conversation.is_followup(question)

            if not is_followup:
                cached = self.cache.lookup(question)
                if cached is not None:
                    log.info("Cache hit for question: %s", question)
                    execution = self.sql_executor.execute(cached.sql, self.db_path)
                    result.update(
                        {
                            "sql": cached.sql,
                            "assumption": cached.assumption,
                            "explanation": cached.explanation,
                            "result": execution,
                            "validation_passed": True,
                            "from_cache": True,
                        }
                    )
                    # Update conversation state even for cache hits
                    self.conversation.add_exchange(
                        question,
                        cached.sql,
                        cached.assumption,
                        execution.get("row_count", 0),
                    )
                    return result

            # ------------------------------------------------------------------
            # Step 1: Follow-up context
            # ------------------------------------------------------------------
            followup_ctx = None
            if is_followup:
                followup_ctx = self.conversation.build_followup_context(question)
                result["followup"] = {
                    "is_followup": True,
                    "modification_type": followup_ctx.modification_type,
                    "hint": followup_ctx.modification_hint,
                }
                log.info(
                    "Follow-up detected [%s]: %s", followup_ctx.modification_type, question
                )

            # ------------------------------------------------------------------
            # Step 2: Semantic enrichment
            # ------------------------------------------------------------------
            enrichment = self.resolver.enrich(question)
            ambiguity = enrichment["ambiguity"]

            result["resolved"] = {
                "relevant_tables": enrichment["relevant_tables"],
                "synonym_replacements": enrichment["synonyms"].replacements,
                "temporal_expressions": [
                    e["expr_name"] for e in enrichment["temporal"].detected_expressions
                ],
                "metrics_detected": [
                    m["metric_name"] for m in enrichment["metrics"].detected_metrics
                ],
                "sql_filters": enrichment["sql_filters"],
            }
            result["ambiguity"] = {
                "is_ambiguous": ambiguity.is_ambiguous,
                "rules_triggered": [r["rule_name"] for r in ambiguity.rules_triggered],
                "defaults_applied": ambiguity.default_sql_hints,
                # Enhanced Phase 4 fields
                "ambiguity_type": ambiguity.ambiguity_type,
                "clarifying_question": ambiguity.clarifying_question,
                "options": ambiguity.options,
                "default_assumption": ambiguity.default_assumption,
                "confidence": ambiguity.confidence,
            }

            # ------------------------------------------------------------------
            # Interactive clarification — stop before the LLM call
            # ------------------------------------------------------------------
            if interactive and ambiguity.is_ambiguous:
                result["needs_clarification"] = True
                result["error"] = None
                log.info("Interactive clarification requested for: %s", question)
                return result

            log.debug(
                "Relevant tables: %s | Temporal: %s",
                enrichment["relevant_tables"],
                result["resolved"]["temporal_expressions"],
            )

            # ------------------------------------------------------------------
            # Step 3: Build conversation history for LLM
            # ------------------------------------------------------------------
            # Use manager's tracked history unless caller provided an explicit one
            if conversation_history is None:
                conversation_history = self.conversation.get_prompt_context()

            # Inject follow-up hint as a system-level user message
            if followup_ctx and followup_ctx.is_followup:
                followup_user_msg = (
                    f"[FOLLOW-UP] {followup_ctx.modification_hint}\n"
                    f"Base SQL from previous turn:\n{followup_ctx.base_sql}"
                )
                # Prepend so the LLM sees it clearly at the end of history
                conversation_history = list(conversation_history) + [
                    {"role": "user", "content": followup_user_msg}
                ]

            # ------------------------------------------------------------------
            # Step 4: Generate SQL via LLM
            # ------------------------------------------------------------------
            gen_result = self.sql_generator.generate(question, conversation_history)
            sql = gen_result.get("sql", "")
            assumption = gen_result.get("assumption", "")
            llm_explanation = gen_result.get("explanation", "")

            result["sql"] = sql
            result["assumption"] = assumption

            # ------------------------------------------------------------------
            # Step 5: Validate SQL
            # ------------------------------------------------------------------
            is_valid, validation_error = self.sql_validator.validate(sql, self.db_path)

            if not is_valid:
                log.warning("Validation failed: %s", validation_error)
                retry_result = self.sql_validator.validate_and_retry(
                    question,
                    sql,
                    validation_error,
                    self.semantic_layer,
                    self.sql_generator,
                )
                sql = retry_result.get("sql", sql)
                assumption = retry_result.get("assumption", assumption) or assumption
                llm_explanation = (
                    retry_result.get("explanation", llm_explanation) or llm_explanation
                )
                result["sql"] = sql
                result["assumption"] = assumption
                result["retry_count"] = retry_result.get("retry_count", 0)

                is_valid, validation_error = self.sql_validator.validate(sql, self.db_path)

            result["validation_passed"] = is_valid

            if not is_valid:
                result["error"] = f"SQL validation failed after retries: {validation_error}"
                result["explanation"] = (
                    f"Could not generate valid SQL. Last error: {validation_error}"
                )
                return result

            # ------------------------------------------------------------------
            # Step 6: Execute SQL
            # ------------------------------------------------------------------
            execution = self.sql_executor.execute(sql, self.db_path)
            result["result"] = execution

            if execution.get("error"):
                result["error"] = f"Execution error: {execution['error']}"

            # ------------------------------------------------------------------
            # Step 7: Generate explanation
            # ------------------------------------------------------------------
            explanation = self.sql_explainer.explain(
                sql, execution, assumption, llm_explanation
            )
            result["explanation"] = explanation

            # ------------------------------------------------------------------
            # Step 7b: Suggest visualization
            # ------------------------------------------------------------------
            viz = self.viz_suggester.suggest(
                execution.get("columns", []),
                execution.get("rows", []),
                sql,
                question,
            )
            result["visualization"] = viz
            if viz:
                log.debug("Visualization suggestion: %s", viz["chart_type"])

            # ------------------------------------------------------------------
            # Step 8: Update conversation state + cache
            # ------------------------------------------------------------------
            row_count = execution.get("row_count", 0)
            self.conversation.add_exchange(question, sql, assumption, row_count)

            # Cache only clean, non-follow-up results with valid SQL
            if not is_followup and sql.strip():
                self.cache.store(question, sql, assumption, explanation, row_count)

        except EnvironmentError as e:
            result["error"] = str(e)
            result["explanation"] = str(e)
        except Exception as e:
            log.exception("Unexpected pipeline error for question: %s", question)
            result["error"] = f"Unexpected error: {e}"
            result["explanation"] = f"An unexpected error occurred: {e}"

        return result

    # -----------------------------------------------------------------------
    # Convenience wrappers
    # -----------------------------------------------------------------------

    def preview_prompt(self, question: str) -> str:
        """Return the full prompt that would be sent to the LLM (for debugging)."""
        sys_p, usr_p = self.prompt_builder.build_prompt(question)
        return f"=== SYSTEM ===\n{sys_p}\n\n=== USER ===\n{usr_p}"

    def validate_only(self, sql: str) -> tuple[bool, str]:
        """Shortcut to run just the SQL validator."""
        return self.sql_validator.validate(sql, self.db_path)

    def reset_conversation(self) -> None:
        """Clear conversation history (start a new topic)."""
        self.conversation.reset()
        log.info("Conversation history cleared.")


# =============================================================================
# CLI test — run directly: python -m src.query_engine
# =============================================================================
if __name__ == "__main__":
    import sys
    from pathlib import Path

    _project_root = Path(__file__).parents[2]
    if str(_project_root) not in sys.path:
        sys.path.insert(0, str(_project_root))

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
        if result["resolved"].get("temporal_expressions"):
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
