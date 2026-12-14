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


def _parse_key_tuple(single: str | None, multi: str | None) -> tuple[str, ...]:
    """Combine single and comma-separated API keys into a deduplicated tuple."""
    seen: list[str] = []
    for raw in (single, multi):
        if not raw:
            continue
        for part in raw.split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in seen:
                seen.append(cleaned)
    return tuple(seen)


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    telegram_bot_token: str
    ai_provider: str = "gemini"
    gemini_api_key: str | None = None
    gemini_api_keys: tuple[str, ...] = field(default_factory=tuple)
    gemini_model: str = "gemini-3.5-flash-lite"
    groq_api_key: str | None = None
    groq_api_keys: tuple[str, ...] = field(default_factory=tuple)
    groq_model: str = "openai/gpt-oss-120b"
    openrouter_api_key: str | None = None
    openrouter_api_keys: tuple[str, ...] = field(default_factory=tuple)
    openrouter_model: str = "openrouter/free"
    mistral_api_key: str | None = None
    mistral_api_keys: tuple[str, ...] = field(default_factory=tuple)
    mistral_model: str = "mistral-small-latest"
    openai_api_key: str | None = None
    openai_api_keys: tuple[str, ...] = field(default_factory=tuple)
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str | None = None
    ollama_base_url: str | None = None
    ollama_model: str = "qwen2.5:3b"
    auto_reply_mode: str = "fallback"  # "fallback", "rules_first", or "rules_only"
    faq_rules_path: str = "faq_rules.json"
    enable_image_generation: bool = True
    pollinations_api_key: str | None = None
    huggingface_api_key: str | None = None
    huggingface_image_model: str = "black-forest-labs/FLUX.1-schnell"
    cloudflare_account_id: str | None = None
    cloudflare_api_token: str | None = None
    cloudflare_image_model: str = "@cf/black-forest-labs/flux-1-schnell"
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    reply_in_groups: bool = True
    max_history_messages: int = 10
    cooldown_seconds: float = 1.0
    allowed_user_ids: set[int] = field(default_factory=set)
    webhook_url: str | None = None
    webhook_secret: str | None = None
    port: int = 8080

    def get_provider_keys(self, provider_name: str) -> tuple[str, ...]:
        """Return all configured API keys for a text provider in order."""
        if provider_name == "ollama":
            return ("ollama",) if self.ollama_base_url else ()
        mapping = {
            "gemini": (self.gemini_api_key, self.gemini_api_keys),
            "groq": (self.groq_api_key, self.groq_api_keys),
            "openrouter": (self.openrouter_api_key, self.openrouter_api_keys),
            "mistral": (self.mistral_api_key, self.mistral_api_keys),
            "openai": (self.openai_api_key, self.openai_api_keys),
        }
        single, multi = mapping.get(provider_name, (None, ()))
        return _parse_key_tuple(single, ",".join(multi) if multi else None)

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
        if provider not in {"gemini", "groq", "openrouter", "mistral", "openai", "ollama"}:
            raise ValueError("AI_PROVIDER must be 'gemini', 'groq', 'openrouter', 'mistral', 'openai', or 'ollama'.")

        auto_reply_mode = (source.get("AUTO_REPLY_MODE") or "fallback").strip().lower()
        if auto_reply_mode not in {"fallback", "rules_first", "rules_only"}:
            raise ValueError("AUTO_REPLY_MODE must be 'fallback', 'rules_first', or 'rules_only'.")

        gemini_keys = _parse_key_tuple(source.get("GEMINI_API_KEY"), source.get("GEMINI_API_KEYS"))
        groq_keys = _parse_key_tuple(source.get("GROQ_API_KEY"), source.get("GROQ_API_KEYS"))
        openrouter_keys = _parse_key_tuple(source.get("OPENROUTER_API_KEY"), source.get("OPENROUTER_API_KEYS"))
        mistral_keys = _parse_key_tuple(source.get("MISTRAL_API_KEY"), source.get("MISTRAL_API_KEYS"))
        openai_keys = _parse_key_tuple(source.get("OPENAI_API_KEY"), source.get("OPENAI_API_KEYS"))
        ollama_base_url = (source.get("OLLAMA_BASE_URL") or "").strip().rstrip("/") or None

        if auto_reply_mode != "rules_only":
            if provider == "ollama":
                if not ollama_base_url:
                    raise ValueError("OLLAMA_BASE_URL is required when AI_PROVIDER=ollama.")
            else:
                required_by_provider = {
                    "gemini": ("GEMINI_API_KEY", gemini_keys),
                    "groq": ("GROQ_API_KEY", groq_keys),
                    "openrouter": ("OPENROUTER_API_KEY", openrouter_keys),
                    "mistral": ("MISTRAL_API_KEY", mistral_keys),
                    "openai": ("OPENAI_API_KEY", openai_keys),
                }
                env_var_name, active_keys = required_by_provider[provider]
                if not active_keys:
                    raise ValueError(f"{env_var_name} is required when AI_PROVIDER={provider}.")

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
            gemini_api_key=gemini_keys[0] if gemini_keys else None,
            gemini_api_keys=gemini_keys,
            gemini_model=(source.get("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip(),
            groq_api_key=groq_keys[0] if groq_keys else None,
            groq_api_keys=groq_keys,
            groq_model=(source.get("GROQ_MODEL") or "openai/gpt-oss-120b").strip(),
            openrouter_api_key=openrouter_keys[0] if openrouter_keys else None,
            openrouter_api_keys=openrouter_keys,
            openrouter_model=(source.get("OPENROUTER_MODEL") or "openrouter/free").strip(),
            mistral_api_key=mistral_keys[0] if mistral_keys else None,
            mistral_api_keys=mistral_keys,
            mistral_model=(source.get("MISTRAL_MODEL") or "mistral-small-latest").strip(),
            openai_api_key=openai_keys[0] if openai_keys else None,
            openai_api_keys=openai_keys,
            openai_model=(source.get("OPENAI_MODEL") or "gpt-4o-mini").strip(),
            openai_base_url=(source.get("OPENAI_BASE_URL") or "").strip() or None,
            ollama_base_url=ollama_base_url,
            ollama_model=(source.get("OLLAMA_MODEL") or "qwen2.5:3b").strip(),
            auto_reply_mode=auto_reply_mode,
            faq_rules_path=(source.get("FAQ_RULES_PATH") or "faq_rules.json").strip(),
            enable_image_generation=_parse_bool(source.get("ENABLE_IMAGE_GENERATION"), default=True),
            pollinations_api_key=(source.get("POLLINATIONS_API_KEY") or "").strip() or None,
            huggingface_api_key=(source.get("HUGGINGFACE_API_KEY") or "").strip() or None,
            huggingface_image_model=(
                source.get("HUGGINGFACE_IMAGE_MODEL") or "black-forest-labs/FLUX.1-schnell"
            ).strip(),
            cloudflare_account_id=(source.get("CLOUDFLARE_ACCOUNT_ID") or "").strip() or None,
            cloudflare_api_token=(source.get("CLOUDFLARE_API_TOKEN") or "").strip() or None,
            cloudflare_image_model=(
                source.get("CLOUDFLARE_IMAGE_MODEL") or "@cf/black-forest-labs/flux-1-schnell"
            ).strip(),
            system_prompt=(source.get("SYSTEM_PROMPT") or DEFAULT_SYSTEM_PROMPT).strip(),
            reply_in_groups=_parse_bool(source.get("REPLY_IN_GROUPS"), default=True),
            max_history_messages=max_history,
            cooldown_seconds=cooldown,
            allowed_user_ids=_parse_int_set(source.get("ALLOWED_USER_IDS")),
            webhook_url=raw_webhook_url,
            webhook_secret=(source.get("WEBHOOK_SECRET") or "").strip() or None,
            port=raw_port,
        )
