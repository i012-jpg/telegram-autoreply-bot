"""Configuration loading and validation for the Telegram auto-reply bot."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv


DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, friendly Telegram auto-reply assistant. "
    "Reply concisely, clearly, and naturally in the same language as the user "
    "(e.g., English, Hindi, or Hinglish)."
)


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int_set(value: str | None) -> set[int]:
    if not value or not value.strip():
        return set()
    result: set[int] = set()
    for part in value.split(","):
        cleaned = part.strip()
        if cleaned:
            result.add(int(cleaned))
    return result


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    telegram_bot_token: str
    ai_provider: str = "gemini"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    groq_api_key: str | None = None
    groq_model: str = "openai/gpt-oss-120b"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str | None = None
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    reply_in_groups: bool = True
    max_history_messages: int = 10
    cooldown_seconds: float = 1.0
    allowed_user_ids: set[int] = field(default_factory=set)
    webhook_url: str | None = None
    webhook_secret: str | None = None
    port: int = 8080

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None, load_file: bool = True) -> "Settings":
        """Build and validate Settings from environment variables or a provided mapping."""
        if load_file and env is None:
            load_dotenv()

        source = os.environ if env is None else env
        token = (source.get("TELEGRAM_BOT_TOKEN") or "").strip()
        if not token:
            raise ValueError("TELEGRAM_BOT_TOKEN is required. Get one from @BotFather on Telegram.")

        provider = (source.get("AI_PROVIDER") or "gemini").strip().lower()
        if provider not in {"gemini", "groq", "openai"}:
            raise ValueError("AI_PROVIDER must be 'gemini', 'groq', or 'openai'.")

        gemini_key = (source.get("GEMINI_API_KEY") or "").strip() or None
        groq_key = (source.get("GROQ_API_KEY") or "").strip() or None
        openai_key = (source.get("OPENAI_API_KEY") or "").strip() or None

        if provider == "gemini" and not gemini_key:
            raise ValueError("GEMINI_API_KEY is required when AI_PROVIDER=gemini.")
        if provider == "groq" and not groq_key:
            raise ValueError("GROQ_API_KEY is required when AI_PROVIDER=groq.")
        if provider == "openai" and not openai_key:
            raise ValueError("OPENAI_API_KEY is required when AI_PROVIDER=openai.")

        max_history = int(source.get("MAX_HISTORY_MESSAGES") or 10)
        if max_history < 0:
            raise ValueError("MAX_HISTORY_MESSAGES must be >= 0.")

        cooldown = float(source.get("COOLDOWN_SECONDS") or 1.0)
        if cooldown < 0:
            raise ValueError("COOLDOWN_SECONDS must be >= 0.")

        raw_webhook_url = (
            (source.get("WEBHOOK_URL") or source.get("RENDER_EXTERNAL_URL") or "").strip().rstrip("/") or None
        )
        raw_port = int(source.get("PORT") or 8080)
        if raw_port <= 0 or raw_port > 65535:
            raise ValueError("PORT must be between 1 and 65535.")

        return cls(
            telegram_bot_token=token,
            ai_provider=provider,
            gemini_api_key=gemini_key,
            gemini_model=(source.get("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip(),
            groq_api_key=groq_key,
            groq_model=(source.get("GROQ_MODEL") or "openai/gpt-oss-120b").strip(),
            openai_api_key=openai_key,
            openai_model=(source.get("OPENAI_MODEL") or "gpt-4o-mini").strip(),
            openai_base_url=(source.get("OPENAI_BASE_URL") or "").strip() or None,
            system_prompt=(source.get("SYSTEM_PROMPT") or DEFAULT_SYSTEM_PROMPT).strip(),
            reply_in_groups=_parse_bool(source.get("REPLY_IN_GROUPS"), default=True),
            max_history_messages=max_history,
            cooldown_seconds=cooldown,
            allowed_user_ids=_parse_int_set(source.get("ALLOWED_USER_IDS")),
            webhook_url=raw_webhook_url,
            webhook_secret=(source.get("WEBHOOK_SECRET") or "").strip() or None,
            port=raw_port,
        )
