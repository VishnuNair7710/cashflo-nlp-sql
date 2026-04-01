"""
SQL Generator
Calls Groq (Llama 3.3 70B) to convert a natural-language question into SQL.

Expects env var GROQ_API_KEY (loaded from .env at project root).
Falls back to GEMINI_API_KEY + Google Gemini if GROQ_API_KEY is not set.

Returns a structured dict with sql, assumption, explanation fields.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from dotenv import load_dotenv

from src.semantic_layer.loader import SemanticLayer
from src.query_engine.prompt_builder import PromptBuilder

log = logging.getLogger(__name__)

# Load .env from project root (two levels above this file).
# override=True ensures .env values always win over stale OS-level env vars.
_ENV_PATH = os.path.join(os.path.dirname(__file__), "..", "..", ".env")
load_dotenv(_ENV_PATH, override=True)


class SQLGenerator:
    """
    Wraps an LLM (Groq by default, Gemini as fallback) to generate SQL
    from natural language.

    Provider selection (checked in order):
      1. GROQ_API_KEY set   → Groq  (llama-3.3-70b-versatile, 14 400 free req/day)
      2. GEMINI_API_KEY set → Google Gemini (gemini-2.0-flash)

    Usage:
        generator = SQLGenerator(semantic_layer)
        result = generator.generate("Show overdue invoices from last month")
        print(result["sql"])
        print(result["explanation"])
    """

    # ── Groq settings ─────────────────────────────────────────────────────────
    # Override with GROQ_MODEL env var, e.g. llama-3.1-8b-instant (500k TPD)
    GROQ_MODEL_DEFAULT = "llama-3.3-70b-versatile"

    # ── Gemini fallback settings ───────────────────────────────────────────────
    GEMINI_MODEL = "gemini-2.0-flash"

    @property
    def GROQ_MODEL(self) -> str:  # noqa: N802
        return os.getenv("GROQ_MODEL", self.GROQ_MODEL_DEFAULT)

    def __init__(self, semantic_layer: SemanticLayer) -> None:
        self.sl = semantic_layer
        self.prompt_builder = PromptBuilder(semantic_layer)
        self._client   = None   # lazy-loaded
        self._provider = None   # "groq" | "gemini"

    # -----------------------------------------------------------------------
    # LLM client (lazy init so import doesn't crash without the key)
    # -----------------------------------------------------------------------

    def _get_client(self):
        if self._client is not None:
            return self._client

        groq_key   = os.getenv("GROQ_API_KEY")
        gemini_key = os.getenv("GEMINI_API_KEY")

        if groq_key:
            try:
                import httpx          # type: ignore
                from groq import Groq  # type: ignore
                # Corporate networks that do SSL inspection need verify=False.
                # Set DISABLE_SSL_VERIFY=true in .env to bypass certificate checks.
                _verify = os.getenv("DISABLE_SSL_VERIFY", "").lower() not in ("1", "true", "yes")
                _http   = httpx.Client(verify=_verify)
                self._client   = Groq(api_key=groq_key, http_client=_http)
                self._provider = "groq"
                log.info("SQLGenerator: using Groq (%s, ssl_verify=%s)", self.GROQ_MODEL, _verify)
                return self._client
            except ImportError:
                log.warning("groq package not installed; falling back to Gemini")

        if gemini_key:
            from google import genai        # type: ignore
            from google.genai import types  # type: ignore
            self._client      = genai.Client(api_key=gemini_key)
            self._genai_types = types
            self._provider    = "gemini"
            log.info("SQLGenerator: using Gemini (%s)", self.GEMINI_MODEL)
            return self._client

        raise EnvironmentError(
            "No LLM API key found. Add one of these to your .env file:\n"
            "  GROQ_API_KEY=your_groq_key     (free at console.groq.com)\n"
            "  GEMINI_API_KEY=your_gemini_key  (free at aistudio.google.com)"
        )

    # -----------------------------------------------------------------------
    # Core generate method
    # -----------------------------------------------------------------------

    def generate(
        self,
        question: str,
        conversation_history: list[dict[str, str]] | None = None,
        system_prompt: str | None = None,
        user_message: str | None = None,
    ) -> dict[str, Any]:
        """
        Generate SQL for a natural-language question.

        Args:
            question: The user's question in plain English.
            conversation_history: Optional list of prior turns
                [{"role": "user"/"assistant", "content": "..."}]
            system_prompt: Override the auto-built system prompt.
            user_message: Override the auto-built user message.

        Returns:
            {
                "sql": str,
                "assumption": str,
                "explanation": str,
                "raw_response": str,
                "prompt_used": str,   # for debugging
            }
        """
        # Build prompts
        if system_prompt is None or user_message is None:
            sys_p, usr_p = self.prompt_builder.build_prompt(question, conversation_history)
            system_prompt = system_prompt or sys_p
            user_message  = user_message  or usr_p

        client = self._get_client()

        if self._provider == "groq":
            raw_text = self._call_groq(client, system_prompt, user_message)
        else:
            raw_text = self._call_gemini(client, system_prompt, user_message)

        log.debug("Raw LLM response: %s", raw_text[:500])

        parsed = self._parse_response(raw_text)
        parsed["raw_response"] = raw_text
        parsed["prompt_used"]  = f"{system_prompt}\n\n{user_message}"
        return parsed

    # -----------------------------------------------------------------------
    # Provider-specific call helpers
    # -----------------------------------------------------------------------

    def _call_groq(self, client, system_prompt: str, user_message: str) -> str:
        response = client.chat.completions.create(
            model=self.GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_message},
            ],
            temperature=0,
            max_tokens=2048,
        )
        return response.choices[0].message.content.strip()

    def _call_gemini(self, client, system_prompt: str, user_message: str) -> str:
        types = self._genai_types
        full_prompt = f"{system_prompt}\n\n{user_message}"
        response = client.models.generate_content(
            model=self.GEMINI_MODEL,
            contents=full_prompt,
            config=types.GenerateContentConfig(
                temperature=0,
                max_output_tokens=2048,
            ),
        )
        return response.text.strip()

    # -----------------------------------------------------------------------
    # Response parsing  (provider-agnostic)
    # -----------------------------------------------------------------------

    def _parse_response(self, raw_text: str) -> dict[str, Any]:
        """
        Extract the JSON payload from the LLM response.

        Handles:
          - Clean JSON:   {"sql": "...", ...}
          - Fenced JSON:  ```json\n{...}\n```
          - Partial JSON: tries to extract the sql field as fallback
        """
        text = raw_text.strip()

        # Strip markdown code fences if present
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()

        # Attempt full JSON parse
        try:
            data = json.loads(text)
            return self._normalise(data)
        except json.JSONDecodeError:
            pass

        # Try extracting JSON object from within surrounding text
        json_match = re.search(r"\{[\s\S]*\}", text)
        if json_match:
            try:
                data = json.loads(json_match.group(0))
                return self._normalise(data)
            except json.JSONDecodeError:
                pass

        # Last-resort: extract sql field value from the raw string
        sql_match = re.search(r'"sql"\s*:\s*"((?:[^"\\]|\\.)*)"', text, re.DOTALL)
        if sql_match:
            sql = sql_match.group(1).replace('\\"', '"').replace("\\n", "\n")
            log.warning("JSON parse failed; extracted sql via regex fallback")
            return {
                "sql": sql,
                "assumption": "Could not parse full response — SQL extracted via fallback",
                "explanation": "JSON parse failed; see raw_response for details.",
            }

        # Nothing worked
        log.error("Could not parse any SQL from LLM response: %s", raw_text[:300])
        return {
            "sql": "",
            "assumption": "",
            "explanation": "Failed to generate SQL. The model response was not parseable.",
        }

    @staticmethod
    def _normalise(data: dict[str, Any]) -> dict[str, Any]:
        """Ensure all expected keys are present."""
        return {
            "sql":        str(data.get("sql", "")).strip(),
            "assumption": str(data.get("assumption", "")),
            "explanation": str(data.get("explanation", "")),
        }
