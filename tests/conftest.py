"""
Shared pytest configuration for the cashflo-nlp-sql test suite.
- Adds the project root to sys.path so all test files can import src.*
- Loads .env before test collection so pytestmark skipif conditions
  can see GROQ_API_KEY / GEMINI_API_KEY at module-import time.
"""

from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Load .env early — must happen before any test module is imported so that
# pytest.mark.skipif conditions that call os.getenv() see the real values.
load_dotenv(_PROJECT_ROOT / ".env")
