"""Result type shared by the agent tools (search, trends, graph queries).

Every tool returns the rows it found plus the exact query it ran, so the app can show an
evidence panel (P2 section 10) and the agent can cite what it looked up.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

# Default cap on rows passed to the model; the agent passes `agent.MODEL_ROW_LIMIT` from settings.
# The app still shows all rows.
MODEL_ROW_LIMIT = 25


@dataclass
class ToolResult:
    tool: str                      # tool name, e.g. "hybrid_search"
    rows: list[dict[str, Any]]     # result rows, JSON-serialisable
    query: str                     # executed SQL or Gremlin text
    params: dict[str, Any] = field(default_factory=dict)  # bound parameters; vectors summarised
    ru: float = 0.0                # request charge in RU (0 for local sources)
    note: str | None = None        # caveat for the reader, e.g. periods left out under 30 postings

    def to_model(self, limit: int = MODEL_ROW_LIMIT) -> str:
        """Compact JSON for the chat model: rows (at most `limit`) and the note, not the query text.

        When rows are cut, the payload says so (`truncated: true`, `rows_shown`), so the model
        does not mistake the first rows for the whole result.
        """
        limit = max(0, int(limit))
        shown = self.rows[:limit]
        payload: dict[str, Any] = {"tool": self.tool, "row_count": len(self.rows), "rows": shown}
        if len(shown) < len(self.rows):
            payload["truncated"] = True
            payload["rows_shown"] = len(shown)
        if self.note:
            payload["note"] = self.note
        return json.dumps(payload, ensure_ascii=False, default=str)
