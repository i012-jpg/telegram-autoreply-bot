"""AI reply generation and per-chat conversation memory."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from io import BytesIO
import logging
from typing import Protocol, Sequence

from config import Settings
from rules_service import RuleBasedReplyService

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MISTRAL_BASE_URL = "https://api.mistral.ai/v1"
FALLBACK_ORDER = ("gemini", "groq", "openrouter", "mistral", "openai", "ollama")

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChatMessage:
    """Single message turn stored in conversation memory."""

    role: str  # "user" or "assistant"
    content: str


class ReplyProvider(Protocol):
    """Protocol for AI model backends."""

    model_name: str

    def generate(self, system_prompt: str, messages: list[ChatMessage]) -> str:
        """Generate a reply given a system prompt and ordered chat history."""


class GeminiProvider:
    """Google Gemini backend using the google-genai SDK."""

    def __init__(self, api_key: str, model_name: str) -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self.model_name = model_name

    def generate(self, system_prompt: str, messages: list[ChatMessage]) -> str:
        from google.genai import types

        contents = [
            types.Content(
                role="model" if msg.role == "assistant" else "user",
                parts=[types.Part.from_text(text=msg.content)],
            )
            for msg in messages
        ]
        response = self._client.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=types.GenerateContentConfig(system_instruction=system_prompt),
        )
        text = (response.text or "").strip()
        return text or "I couldn't generate a response right now. Please try again."

    def generate_with_image(
        self,
        system_prompt: str,
        prompt: str,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
    ) -> str:
        from google.genai import types

        contents = [
            types.Content(
                role="user",
                parts=[
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                    types.Part.from_text(text=prompt),
                ],
            )
        ]
        response = self._client.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=types.GenerateContentConfig(system_instruction=system_prompt),
        )
        text = (response.text or "").strip()
        return text or "I couldn't analyze this image right now. Please try again."


class OpenAIProvider:
    """OpenAI (or OpenAI-compatible) backend."""

    def __init__(self, api_key: str, model_name: str, base_url: str | None = None) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self.model_name = model_name

    def generate(self, system_prompt: str, messages: list[ChatMessage]) -> str:
        payload = [{"role": "system", "content": system_prompt}]
        payload.extend({"role": msg.role, "content": msg.content} for msg in messages)
        response = self._client.chat.completions.create(
            model=self.model_name,
            messages=payload,
        )
        content = response.choices[0].message.content if response.choices else None
        text = (content or "").strip()
        return text or "I couldn't generate a response right now. Please try again."

    def transcribe_audio(
        self,
        audio_bytes: bytes,
        filename: str = "voice.ogg",
        mime_type: str = "audio/ogg",
        whisper_model: str = "whisper-large-v3-turbo",
    ) -> str:
        audio_file = BytesIO(audio_bytes)
        audio_file.name = filename
        result = self._client.audio.transcriptions.create(
            model=whisper_model,
            file=(filename, audio_file, mime_type),
        )
        text = (getattr(result, "text", None) or "").strip()
        if not text:
            raise RuntimeError("Empty transcription returned.")
        return text


def _build_provider_instance(settings: Settings, name: str, api_key: str) -> ReplyProvider:
    """Instantiate a single provider instance for the given provider name and key."""
    if name == "gemini":
        return GeminiProvider(api_key=api_key, model_name=settings.gemini_model)
    if name == "groq":
        return OpenAIProvider(api_key=api_key, model_name=settings.groq_model, base_url=GROQ_BASE_URL)
    if name == "openrouter":
        return OpenAIProvider(
            api_key=api_key,
            model_name=settings.openrouter_model,
            base_url=OPENROUTER_BASE_URL,
        )
    if name == "mistral":
        return OpenAIProvider(
            api_key=api_key,
            model_name=settings.mistral_model,
            base_url=MISTRAL_BASE_URL,
        )
    if name == "openai":
        return OpenAIProvider(
            api_key=api_key,
            model_name=settings.openai_model,
            base_url=settings.openai_base_url,
        )
    if name == "ollama" and settings.ollama_base_url:
        base_url = settings.ollama_base_url
        if not base_url.endswith("/v1"):
            base_url = f"{base_url}/v1"
        return OpenAIProvider(api_key=api_key, model_name=settings.ollama_model, base_url=base_url)
    raise ValueError(f"Unsupported AI provider: {name}")


def _build_providers_for_name(settings: Settings, name: str) -> list[ReplyProvider]:
    """Instantiate one provider instance per configured API key for a provider."""
    return [_build_provider_instance(settings, name, key) for key in settings.get_provider_keys(name)]


def create_provider(settings: Settings) -> ReplyProvider:
    """Instantiate the primary configured AI provider from Settings."""
    providers = _build_providers_for_name(settings, settings.ai_provider)
    if not providers:
        raise ValueError(f"Missing credentials for primary AI provider: {settings.ai_provider}")
    return providers[0]


def create_fallback_providers(settings: Settings) -> list[ReplyProvider]:
    """Instantiate all extra keys and secondary AI providers in fallback priority order."""
    return [provider for _, provider in create_named_fallback_providers(settings)]


def create_named_fallback_providers(settings: Settings) -> list[tuple[str, ReplyProvider]]:
    """Instantiate backup key rotations and secondary AI providers as (name, provider) pairs."""
    providers: list[tuple[str, ReplyProvider]] = []
    primary_extras = _build_providers_for_name(settings, settings.ai_provider)[1:]
    for provider in primary_extras:
        providers.append((settings.ai_provider, provider))

    for name in FALLBACK_ORDER:
        if name == settings.ai_provider:
            continue
        for provider in _build_providers_for_name(settings, name):
            providers.append((name, provider))
    return providers


class AIReplyService:
    """Manages per-chat conversation history and async reply generation."""

    def __init__(
        self,
        settings: Settings,
        provider: ReplyProvider | None = None,
        fallback_providers: Sequence[ReplyProvider] | None = None,
        rules_service: RuleBasedReplyService | None = None,
    ) -> None:
        self._settings = settings
        self._rules_service = rules_service or RuleBasedReplyService(settings.faq_rules_path)
        if settings.auto_reply_mode == "rules_only" and provider is None:
            self._provider: ReplyProvider | None = None
            self._fallback_providers: list[ReplyProvider] = []
            self._fallback_names: list[str] = []
        else:
            self._provider = provider or create_provider(settings)
            if fallback_providers is not None:
                self._fallback_providers = list(fallback_providers)
                self._fallback_names = [p.model_name for p in self._fallback_providers]
            elif provider is None:
                named = create_named_fallback_providers(settings)
                self._fallback_providers = [p for _, p in named]
                self._fallback_names = [name for name, _ in named]
            else:
                self._fallback_providers = []
                self._fallback_names = []
        self._history: dict[int, deque[ChatMessage]] = {}

    @property
    def provider_name(self) -> str:
        if self._settings.auto_reply_mode == "rules_only":
            return "rules_only"
        return self._settings.ai_provider

    @property
    def model_name(self) -> str:
        if self._provider is None:
            return "faq-rules"
        return self._provider.model_name

    @property
    def fallback_names(self) -> list[str]:
        """Return configured backup provider names in fallback order."""
        return list(self._fallback_names)

    def clear_history(self, chat_id: int) -> None:
        """Clear saved conversation memory for a chat."""
        self._history.pop(chat_id, None)

    def get_history(self, chat_id: int) -> list[ChatMessage]:
        """Return a copy of the saved conversation history for a chat."""
        return list(self._history.get(chat_id, ()))

    def _append_message(self, chat_id: int, role: str, content: str) -> None:
        limit = self._settings.max_history_messages
        if limit == 0:
            return
        if chat_id not in self._history:
            self._history[chat_id] = deque(maxlen=limit)
        self._history[chat_id].append(ChatMessage(role=role, content=content))

    async def generate_reply(self, chat_id: int, user_text: str) -> str:
        """Generate an AI reply for user_text while maintaining bounded chat history."""
        cleaned = user_text.strip()
        if not cleaned:
            return "Please send a text message so I can reply."

        if self._settings.auto_reply_mode == "rules_only":
            reply = self._rules_service.get_fallback_reply(cleaned)
            self._append_message(chat_id, "user", cleaned)
            self._append_message(chat_id, "assistant", reply)
            return reply

        if self._settings.auto_reply_mode == "rules_first":
            matched = self._rules_service.match_rule(cleaned)
            if matched is not None:
                self._append_message(chat_id, "user", cleaned)
                self._append_message(chat_id, "assistant", matched)
                return matched

        history = self.get_history(chat_id)
        messages = [*history, ChatMessage(role="user", content=cleaned)]

        reply: str | None = None
        candidates = [c for c in (self._provider, *self._fallback_providers) if c is not None]
        for idx, candidate in enumerate(candidates):
            try:
                reply = await asyncio.to_thread(
                    candidate.generate,
                    self._settings.system_prompt,
                    messages,
                )
                break
            except Exception:
                role_label = "Primary" if idx == 0 else f"Fallback #{idx}"
                logger.exception(
                    "%s AI provider (%s) failed while generating reply for chat %s",
                    role_label,
                    candidate.model_name,
                    chat_id,
                )

        if reply is None:
            return self._rules_service.get_fallback_reply(cleaned)

        self._append_message(chat_id, "user", cleaned)
        self._append_message(chat_id, "assistant", reply)
        return reply

    async def generate_image_reply(
        self,
        chat_id: int,
        prompt: str,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
    ) -> str:
        """Analyze an image with vision-capable providers and store context in chat history."""
        cleaned = prompt.strip() or (
            "Describe this image concisely and helpfully in the user's language (English, Hindi, or Hinglish)."
        )
        candidates = [
            c
            for c in (self._provider, *self._fallback_providers)
            if c is not None and hasattr(c, "generate_with_image")
        ]
        for candidate in candidates:
            try:
                reply = await asyncio.to_thread(
                    candidate.generate_with_image,
                    self._settings.system_prompt,
                    cleaned,
                    image_bytes,
                    mime_type,
                )
                self._append_message(chat_id, "user", f"[Photo] {cleaned}")
                self._append_message(chat_id, "assistant", reply)
                return reply
            except Exception:
                logger.exception("Vision provider (%s) failed for chat %s", candidate.model_name, chat_id)

        return "Sorry, abhi main yeh photo analyze nahi kar paya. Kripya thodi der baad try karein."

    async def transcribe_voice(
        self,
        audio_bytes: bytes,
        filename: str = "voice.ogg",
        mime_type: str = "audio/ogg",
    ) -> str | None:
        """Transcribe a voice/audio message using Groq Whisper (or OpenAI Whisper fallback)."""
        transcribers: list[tuple[OpenAIProvider, str]] = []
        for key in self._settings.get_provider_keys("groq"):
            transcribers.append(
                (OpenAIProvider(api_key=key, model_name="whisper-large-v3-turbo", base_url=GROQ_BASE_URL), "whisper-large-v3-turbo")
            )
        for key in self._settings.get_provider_keys("openai"):
            transcribers.append(
                (OpenAIProvider(api_key=key, model_name="whisper-1", base_url=self._settings.openai_base_url), "whisper-1")
            )

        for provider, model_name in transcribers:
            try:
                return await asyncio.to_thread(
                    provider.transcribe_audio,
                    audio_bytes,
                    filename,
                    mime_type,
                    model_name,
                )
            except Exception:
                logger.exception("Voice transcription failed with %s", model_name)
        return None
