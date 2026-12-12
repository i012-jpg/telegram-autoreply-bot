"""AI reply generation and per-chat conversation memory."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from dataclasses import dataclass
from typing import Protocol

from config import Settings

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


def create_provider(settings: Settings) -> ReplyProvider:
    """Instantiate the primary configured AI provider from Settings."""
    if settings.ai_provider == "gemini":
        assert settings.gemini_api_key is not None
        return GeminiProvider(api_key=settings.gemini_api_key, model_name=settings.gemini_model)

    assert settings.openai_api_key is not None
    return OpenAIProvider(
        api_key=settings.openai_api_key,
        model_name=settings.openai_model,
        base_url=settings.openai_base_url,
    )


def create_fallback_provider(settings: Settings) -> ReplyProvider | None:
    """Instantiate the secondary AI provider if a backup key is configured."""
    if settings.ai_provider == "gemini" and settings.openai_api_key:
        return OpenAIProvider(
            api_key=settings.openai_api_key,
            model_name=settings.openai_model,
            base_url=settings.openai_base_url,
        )
    if settings.ai_provider == "openai" and settings.gemini_api_key:
        return GeminiProvider(api_key=settings.gemini_api_key, model_name=settings.gemini_model)
    return None


class AIReplyService:
    """Manages per-chat conversation history and async reply generation."""

    def __init__(
        self,
        settings: Settings,
        provider: ReplyProvider | None = None,
        fallback_provider: ReplyProvider | None = None,
    ) -> None:
        self._settings = settings
        self._provider = provider or create_provider(settings)
        if fallback_provider is not None:
            self._fallback_provider: ReplyProvider | None = fallback_provider
        elif provider is None:
            self._fallback_provider = create_fallback_provider(settings)
        else:
            self._fallback_provider = None
        self._history: dict[int, deque[ChatMessage]] = {}

    @property
    def provider_name(self) -> str:
        return self._settings.ai_provider

    @property
    def model_name(self) -> str:
        return self._provider.model_name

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

        history = self.get_history(chat_id)
        messages = [*history, ChatMessage(role="user", content=cleaned)]

        try:
            reply = await asyncio.to_thread(
                self._provider.generate,
                self._settings.system_prompt,
                messages,
            )
        except Exception:
            logger.exception("Primary AI provider failed while generating reply for chat %s", chat_id)
            if self._fallback_provider is None:
                return "Sorry, I ran into a temporary issue generating a reply. Please try again in a moment."
            try:
                logger.info("Trying fallback provider (%s) for chat %s", self._fallback_provider.model_name, chat_id)
                reply = await asyncio.to_thread(
                    self._fallback_provider.generate,
                    self._settings.system_prompt,
                    messages,
                )
            except Exception:
                logger.exception("Fallback AI provider also failed for chat %s", chat_id)
                return "Sorry, I ran into a temporary issue generating a reply. Please try again in a moment."

        self._append_message(chat_id, "user", cleaned)
        self._append_message(chat_id, "assistant", reply)
        return reply
