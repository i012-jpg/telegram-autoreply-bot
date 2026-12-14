"""Unlimited zero-quota keyword/FAQ auto-reply rules."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import re

logger = logging.getLogger(__name__)

DEFAULT_EMERGENCY_REPLY = (
    "Abhi AI server par heavy traffic hai, lekin aapka message mil gaya hai! "
    "Kripya thodi der baad dobara poochhein."
)


class RuleBasedReplyService:
    """Matches incoming messages against local keyword/FAQ rules without any external API."""

    def __init__(self, rules_path: str | Path = "faq_rules.json") -> None:
        self._rules_path = Path(rules_path)
        self.default_fallback, self.rules = self._load_rules()

    def _load_rules(self) -> tuple[str, list[tuple[tuple[str, ...], str]]]:
        if not self._rules_path.exists():
            return DEFAULT_EMERGENCY_REPLY, []

        try:
            payload = json.loads(self._rules_path.read_text(encoding="utf-8"))
        except Exception:
            logger.exception("Failed to parse FAQ rules file: %s", self._rules_path)
            return DEFAULT_EMERGENCY_REPLY, []

        default_fallback = str(payload.get("default_fallback") or DEFAULT_EMERGENCY_REPLY).strip()
        parsed_rules: list[tuple[tuple[str, ...], str]] = []
        for entry in payload.get("rules", []):
            keywords = tuple(str(k).strip().lower() for k in entry.get("keywords", []) if str(k).strip())
            reply = str(entry.get("reply") or "").strip()
            if keywords and reply:
                parsed_rules.append((keywords, reply))
        return default_fallback, parsed_rules

    def match_rule(self, text: str) -> str | None:
        """Return a rule reply if any keyword matches as a whole word, else None."""
        cleaned = text.strip().lower()
        if not cleaned:
            return None

        for keywords, reply in self.rules:
            for keyword in keywords:
                pattern = rf"(?<!\w){re.escape(keyword)}(?!\w)"
                if re.search(pattern, cleaned):
                    return reply
        return None

    def get_fallback_reply(self, text: str) -> str:
        """Return a matching keyword reply or the unlimited default fallback reply."""
        return self.match_rule(text) or self.default_fallback
