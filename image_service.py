"""Free AI image generation providers with automatic fallback."""

from __future__ import annotations

import asyncio
import base64
import logging
from typing import Protocol, Sequence
from urllib.parse import quote

import httpx

from config import Settings

logger = logging.getLogger(__name__)


class ImageProvider(Protocol):
    """Protocol for text-to-image backends."""

    name: str

    def generate(self, prompt: str) -> bytes:
        """Return generated image bytes for the given prompt."""


class PollinationsImageProvider:
    """Free zero-key image generator via Pollinations.ai."""

    name = "pollinations"

    def __init__(self, api_key: str | None = None, timeout_seconds: float = 45.0) -> None:
        self._api_key = api_key
        self._timeout = timeout_seconds

    def generate(self, prompt: str) -> bytes:
        encoded = quote(prompt.strip(), safe="")
        url = f"https://image.pollinations.ai/prompt/{encoded}?nologo=true"
        headers = {"User-Agent": "TelegramAutoReplyBot/1.0"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        response = httpx.get(url, headers=headers, timeout=self._timeout, follow_redirects=True)
        response.raise_for_status()
        content_type = (response.headers.get("content-type") or "").lower()
        if not content_type.startswith("image/") or not response.content:
            raise RuntimeError(f"Pollinations returned non-image response ({content_type})")
        return response.content


class CloudflareImageProvider:
    """Free-tier image generator via Cloudflare Workers AI."""

    name = "cloudflare"

    def __init__(
        self,
        account_id: str,
        api_token: str,
        model_name: str = "@cf/black-forest-labs/flux-1-schnell",
        timeout_seconds: float = 45.0,
    ) -> None:
        self._account_id = account_id
        self._api_token = api_token
        self._model_name = model_name
        self._timeout = timeout_seconds

    def generate(self, prompt: str) -> bytes:
        url = f"https://api.cloudflare.com/client/v4/accounts/{self._account_id}/ai/run/{self._model_name}"
        response = httpx.post(
            url,
            headers={"Authorization": f"Bearer {self._api_token}"},
            json={"prompt": prompt.strip()},
            timeout=self._timeout,
        )
        response.raise_for_status()
        content_type = (response.headers.get("content-type") or "").lower()
        if content_type.startswith("image/") and response.content:
            return response.content

        data = response.json()
        b64_image = (data.get("result") or {}).get("image")
        if not b64_image:
            raise RuntimeError("Cloudflare Workers AI did not return an image payload.")
        return base64.b64decode(b64_image)


class HuggingFaceImageProvider:
    """Free-tier image generator via Hugging Face Serverless Inference."""

    name = "huggingface"

    def __init__(
        self,
        api_key: str,
        model_name: str = "black-forest-labs/FLUX.1-schnell",
        timeout_seconds: float = 60.0,
    ) -> None:
        self._api_key = api_key
        self._model_name = model_name
        self._timeout = timeout_seconds

    def generate(self, prompt: str) -> bytes:
        url = f"https://router.huggingface.co/hf-inference/models/{self._model_name}"
        response = httpx.post(
            url,
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={"inputs": prompt.strip()},
            timeout=self._timeout,
        )
        response.raise_for_status()
        content_type = (response.headers.get("content-type") or "").lower()
        if not content_type.startswith("image/") or not response.content:
            raise RuntimeError(f"Hugging Face returned non-image response ({content_type})")
        return response.content


def create_image_providers(settings: Settings) -> list[ImageProvider]:
    """Build ordered image providers (zero-key Pollinations first, then optional free backups)."""
    providers: list[ImageProvider] = [PollinationsImageProvider(api_key=settings.pollinations_api_key)]
    if settings.cloudflare_account_id and settings.cloudflare_api_token:
        providers.append(
            CloudflareImageProvider(
                account_id=settings.cloudflare_account_id,
                api_token=settings.cloudflare_api_token,
                model_name=settings.cloudflare_image_model,
            )
        )
    if settings.huggingface_api_key:
        providers.append(
            HuggingFaceImageProvider(
                api_key=settings.huggingface_api_key,
                model_name=settings.huggingface_image_model,
            )
        )
    return providers


class ImageGenerationService:
    """Generates images asynchronously with provider fallback."""

    def __init__(self, settings: Settings, providers: Sequence[ImageProvider] | None = None) -> None:
        self._settings = settings
        self._providers = list(providers) if providers is not None else create_image_providers(settings)

    async def generate_image(self, prompt: str) -> bytes:
        """Generate an image trying each configured provider in order."""
        cleaned = prompt.strip()
        if not cleaned:
            raise ValueError("Image prompt cannot be empty.")

        last_error: Exception | None = None
        for provider in self._providers:
            try:
                return await asyncio.to_thread(provider.generate, cleaned)
            except Exception as exc:
                last_error = exc
                logger.exception("Image provider (%s) failed for prompt %r", provider.name, cleaned[:80])

        raise RuntimeError("All image providers failed.") from last_error
