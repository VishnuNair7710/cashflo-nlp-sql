"""
Conversation Manager
Maintains multi-turn conversation state so users can ask follow-up questions
that reference prior results, e.g. "break it down by department" or "top 5 only".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Follow-up detection patterns
# ---------------------------------------------------------------------------

# Phrases that strongly signal "this question continues the previous one"
_FOLLOWUP_START_PATTERNS = re.compile(
    r"^(now|also|and|then|what about|how about|additionally|furthermore)\b",
    re.IGNORECASE,
)

# References to prior context (pronouns / demonstratives)
_REFERENCE_PATTERNS = re.compile(
    r"\b(that|those|these|them|it|the above|from above|previous|prior|same)\b",
    re.IGNORECASE,
)

# Modification keywords — user wants to transform a previous result
_MODIFICATION_PATTERNS: list[tuple[str, str]] = [
    (r"\bbreak\b.{0,30}\bdown\b", "breakdown"),   # "break it down", "break those down", etc.
    (r"\bgroup\s+by\b", "breakdown"),
    (r"\bfilter\s+(?:by|to|for)\b", "filter"),
    (r"\bonly\s+(?:show|include|for)\b", "filter"),
    (r"\bwhere\b", "filter"),
    (r"\bsort(?:ed)?\s+by\b", "sort"),
    (r"\border\s+by\b", "sort"),
    (r"\brank(?:ed)?\s+by\b", "sort"),
    (r"\btop\s+\d+\b", "limit"),
    (r"\blimit\s+to\b", "limit"),
    (r"\bjust\s+the\s+top\b", "limit"),
    (r"\bfirst\s+\d+\b", "limit"),
    (r"\bcount\s+(?:of\s+)?them\b", "aggregate"),
    (r"\btotal\s+(?:of\s+)?(?:that|those|them)\b", "aggregate"),
    (r"\bsum\s+(?:of\s+)?(?:that|those|them)\b", "aggregate"),
    (r"\baverage\b", "aggregate"),
    (r"\bexclude\b", "filter"),
    (r"\bexcept\b", "filter"),
    (r"\bremove\b", "filter"),
    (r"\badd\s+(?:also\s+)?(?:the\s+)?\w+\s+column\b", "add_column"),
    (r"\binclude\s+(?:also\s+)?\w+\b", "add_column"),
]

# Short questions (under 7 words) are likely follow-ups
_SHORT_QUESTION_WORD_LIMIT = 7


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Exchange:
    """One question-answer turn in the conversation."""
    question: str
    sql: str
    assumption: str
    row_count: int


@dataclass
class FollowupContext:
    """
    Returned by build_followup_context() when a follow-up is detected.
    Passes structured hints to the prompt builder.
    """
    is_followup: bool
    modification_type: str        # "breakdown" | "filter" | "sort" | "limit" | "aggregate" | "add_column" | "general"
    base_sql: str                 # SQL from the previous turn
    modification_hint: str        # natural-language description of what changed
    prior_question: str           # the previous question, for context


@dataclass
class ConversationState:
    """Complete conversation state held by ConversationManager."""
    exchanges: list[Exchange] = field(default_factory=list)
    session_id: str = ""

    @property
    def last_exchange(self) -> Exchange | None:
        return self.exchanges[-1] if self.exchanges else None

    @property
    def turn_count(self) -> int:
        return len(self.exchanges)


# ---------------------------------------------------------------------------
# ConversationManager
# ---------------------------------------------------------------------------

class ConversationManager:
    """
    Tracks multi-turn conversations and detects follow-up questions.

    Usage:
        mgr = ConversationManager()
        mgr.add_exchange("Show overdue invoices", sql, "...", 12)
        ctx = mgr.build_followup_context("Break it down by vendor")
        if ctx.is_followup:
            # inject ctx.base_sql and ctx.modification_hint into the prompt
    """

    MAX_HISTORY = 5  # keep last N exchanges in memory

    def __init__(self) -> None:
        self.state = ConversationState()

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def is_followup(self, question: str) -> bool:
        """
        Return True if the question appears to continue the previous turn.
        Always False when there is no prior exchange.
        """
        if not self.state.last_exchange:
            return False

        q = question.strip()

        # Short question heuristic
        if len(q.split()) <= _SHORT_QUESTION_WORD_LIMIT:
            if _REFERENCE_PATTERNS.search(q) or _FOLLOWUP_START_PATTERNS.match(q):
                return True
            # Check modification keywords
            for pattern, _ in _MODIFICATION_PATTERNS:
                if re.search(pattern, q, re.IGNORECASE):
                    return True

        # Even longer questions can be follow-ups if they start with a trigger
        if _FOLLOWUP_START_PATTERNS.match(q):
            return True

        # Contains pronoun/demonstrative reference
        if _REFERENCE_PATTERNS.search(q):
            return True

        return False

    def build_followup_context(self, question: str) -> FollowupContext:
        """
        Analyse the question and build a FollowupContext struct.
        Should be called only when is_followup() returns True.
        Returns a non-followup context (is_followup=False, empty base_sql)
        if there is nothing to reference.
        """
        last = self.state.last_exchange
        if not last:
            return FollowupContext(
                is_followup=False,
                modification_type="general",
                base_sql="",
                modification_hint="",
                prior_question="",
            )

        mod_type = self._detect_modification_type(question)
        hint = self._build_hint(question, mod_type, last)

        return FollowupContext(
            is_followup=True,
            modification_type=mod_type,
            base_sql=last.sql,
            modification_hint=hint,
            prior_question=last.question,
        )

    def add_exchange(
        self,
        question: str,
        sql: str,
        assumption: str,
        row_count: int,
    ) -> None:
        """Record a completed question-answer exchange."""
        exchange = Exchange(
            question=question,
            sql=sql,
            assumption=assumption,
            row_count=row_count,
        )
        self.state.exchanges.append(exchange)
        # Trim history to keep only the last MAX_HISTORY exchanges
        if len(self.state.exchanges) > self.MAX_HISTORY:
            self.state.exchanges = self.state.exchanges[-self.MAX_HISTORY:]

    def get_prompt_context(self) -> list[dict[str, str]]:
        """
        Return conversation history in the format expected by PromptBuilder
        (list of {"role": "user"/"assistant", "content": "..."}).
        Includes the last 3 exchanges (6 messages).
        """
        recent = self.state.exchanges[-3:]
        history: list[dict[str, str]] = []
        for ex in recent:
            history.append({"role": "user", "content": ex.question})
            history.append({"role": "assistant", "content": ex.sql})
        return history

    def reset(self) -> None:
        """Clear all conversation history."""
        self.state = ConversationState()

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    def _detect_modification_type(self, question: str) -> str:
        """Return the dominant modification type for this follow-up."""
        for pattern, mod_type in _MODIFICATION_PATTERNS:
            if re.search(pattern, question, re.IGNORECASE):
                return mod_type
        return "general"

    def _build_hint(self, question: str, mod_type: str, last: Exchange) -> str:
        """Construct a natural-language modification hint for the prompt."""
        q = question.strip().rstrip("?")

        if mod_type == "breakdown":
            # Extract what they want to break down by
            m = re.search(r"(?:break(?:\s+it)?\s+down|group)\s+by\s+(.+)", q, re.IGNORECASE)
            dimension = m.group(1).strip() if m else "the grouping dimension"
            return (
                f"Extend the previous query (see base SQL below) to GROUP BY {dimension}. "
                f"Keep the same WHERE filters as before."
            )

        if mod_type == "filter":
            m = re.search(
                r"(?:filter|only|where|exclude|except|remove)\s+(?:by\s+|to\s+|for\s+)?(.+)",
                q, re.IGNORECASE,
            )
            condition = m.group(1).strip() if m else q
            return (
                f"Add a WHERE/AND filter to the previous query: {condition}. "
                f"Base query had {last.row_count} rows."
            )

        if mod_type == "sort":
            m = re.search(r"(?:sort(?:ed)?|order|rank(?:ed)?)\s+by\s+(.+)", q, re.IGNORECASE)
            col = m.group(1).strip() if m else "the specified column"
            return (
                f"Change the ORDER BY of the previous query to sort by {col}."
            )

        if mod_type == "limit":
            m = re.search(r"(?:top|first|limit\s+to)\s+(\d+)", q, re.IGNORECASE)
            n = m.group(1) if m else "10"
            return f"Add LIMIT {n} to the previous query (or replace existing LIMIT)."

        if mod_type == "aggregate":
            return (
                f"Aggregate the results of the previous query ({last.row_count} rows). "
                f"Request: {q}"
            )

        if mod_type == "add_column":
            return f"Add the requested column(s) to the previous query's SELECT list: {q}"

        # general follow-up
        return (
            f"This is a follow-up to: '{last.question}'. "
            f"Modify or extend that query to answer: {q}"
        )
