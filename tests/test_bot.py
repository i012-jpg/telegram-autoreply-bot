"""Unit tests for the Telegram AI auto-reply bot."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from starlette.testclient import TestClient
from telegram.constants import ChatType

from ai_service import AIReplyService, ChatMessage, create_fallback_providers, create_named_fallback_providers
from bot import (
    TelegramAutoReplyBot,
    create_webhook_app,
    extract_image_prompt,
    extract_prompt_for_chat,
    normalize_webhook_secret,
    split_message,
)
from config import Settings
from image_service import ImageGenerationService


class FakeProvider:
    """In-memory deterministic AI provider for testing."""

    def __init__(self, reply_text: str = "Namaste! Kaise madad karoon?", should_fail: bool = False) -> None:
        self.model_name = "fake-model"
        self.reply_text = reply_text
        self.should_fail = should_fail
        self.calls: list[tuple[str, list[ChatMessage]]] = []

    def generate(self, system_prompt: str, messages: list[ChatMessage]) -> str:
        self.calls.append((system_prompt, list(messages)))
        if self.should_fail:
            raise RuntimeError("API error")
        return self.reply_text


def _make_settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "telegram_bot_token": "test-token",
        "ai_provider": "gemini",
        "gemini_api_key": "test-gemini-key",
        "max_history_messages": 4,
        "cooldown_seconds": 0.0,
        "reply_in_groups": True,
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


def test_settings_from_env_validation() -> None:
    with pytest.raises(ValueError, match="TELEGRAM_BOT_TOKEN"):
        Settings.from_env({}, load_file=False)

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        Settings.from_env({"TELEGRAM_BOT_TOKEN": "abc", "AI_PROVIDER": "gemini"}, load_file=False)

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        Settings.from_env({"TELEGRAM_BOT_TOKEN": "abc", "AI_PROVIDER": "groq"}, load_file=False)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        Settings.from_env({"TELEGRAM_BOT_TOKEN": "abc", "AI_PROVIDER": "openai"}, load_file=False)

    settings = Settings.from_env(
        {
            "TELEGRAM_BOT_TOKEN": "abc",
            "AI_PROVIDER": "gemini",
            "GEMINI_API_KEY": "key-123",
            "ALLOWED_USER_IDS": "101, 202",
            "REPLY_IN_GROUPS": "false",
        },
        load_file=False,
    )
    assert settings.allowed_user_ids == {101, 202}
    assert settings.reply_in_groups is False


@pytest.mark.asyncio
async def test_ai_service_tracks_and_trims_history() -> None:
    provider = FakeProvider(reply_text="Reply 1")
    service = AIReplyService(_make_settings(max_history_messages=2), provider=provider)

    reply1 = await service.generate_reply(chat_id=10, user_text="Hi")
    assert reply1 == "Reply 1"

    provider.reply_text = "Reply 2"
    reply2 = await service.generate_reply(chat_id=10, user_text="How are you?")
    assert reply2 == "Reply 2"

    # Second call should include previous 2 messages (Hi + Reply 1) plus new user message
    assert [m.content for m in provider.calls[1][1]] == ["Hi", "Reply 1", "How are you?"]

    # Bounded to max_history_messages=2
    history = service.get_history(10)
    assert [m.content for m in history] == ["How are you?", "Reply 2"]

    service.clear_history(10)
    assert service.get_history(10) == []


@pytest.mark.asyncio
async def test_ai_service_handles_provider_failure_gracefully() -> None:
    provider = FakeProvider(should_fail=True)
    service = AIReplyService(_make_settings(), provider=provider)

    reply = await service.generate_reply(chat_id=99, user_text="Hello")
    assert "namaste" in reply.lower()
    assert service.get_history(99) == []

    other_reply = await service.generate_reply(chat_id=99, user_text="What is quantum physics?")
    assert "heavy traffic" in other_reply.lower()


@pytest.mark.asyncio
async def test_rules_first_and_rules_only_modes() -> None:
    provider = FakeProvider(reply_text="AI Answer")
    rules_first_settings = _make_settings(auto_reply_mode="rules_first")
    service = AIReplyService(rules_first_settings, provider=provider)

    greeting = await service.generate_reply(chat_id=1, user_text="Hi there")
    assert "namaste" in greeting.lower()
    assert provider.calls == []

    ai_reply = await service.generate_reply(chat_id=1, user_text="Explain gravity")
    assert ai_reply == "AI Answer"
    assert len(provider.calls) == 1

    rules_only_settings = Settings.from_env(
        {"TELEGRAM_BOT_TOKEN": "tok", "AUTO_REPLY_MODE": "rules_only"},
        load_file=False,
    )
    rules_only_service = AIReplyService(rules_only_settings)
    assert "swagat" in (await rules_only_service.generate_reply(chat_id=2, user_text="Thanks!")).lower()


@pytest.mark.asyncio
async def test_ai_service_uses_fallback_provider_on_primary_failure() -> None:
    primary = FakeProvider(should_fail=True)
    groq_backup = FakeProvider(should_fail=True)
    openai_backup = FakeProvider(reply_text="Backup reply works!")
    service = AIReplyService(
        _make_settings(),
        provider=primary,
        fallback_providers=[groq_backup, openai_backup],
    )

    reply = await service.generate_reply(chat_id=77, user_text="Hello")
    assert reply == "Backup reply works!"
    assert [m.content for m in service.get_history(77)] == ["Hello", "Backup reply works!"]


def test_split_message_chunks_long_text() -> None:
    short = "Hello world"
    assert split_message(short, max_length=50) == ["Hello world"]

    long_text = ("word " * 30).strip()
    chunks = split_message(long_text, max_length=40)
    assert len(chunks) > 1
    assert all(len(chunk) <= 40 for chunk in chunks)
    assert " ".join(chunks) == long_text


def test_extract_prompt_for_private_and_group_chats() -> None:
    private_msg = SimpleNamespace(
        text="Kya haal hai?",
        chat=SimpleNamespace(type=ChatType.PRIVATE),
        reply_to_message=None,
    )
    assert extract_prompt_for_chat(private_msg, bot_id=1, bot_username="mybot", reply_in_groups=False) == "Kya haal hai?"

    group_plain_msg = SimpleNamespace(
        text="Random group chat message",
        chat=SimpleNamespace(type=ChatType.GROUP),
        reply_to_message=None,
    )
    assert extract_prompt_for_chat(group_plain_msg, bot_id=1, bot_username="mybot", reply_in_groups=True) is None

    group_mention_msg = SimpleNamespace(
        text="@mybot price kya hai?",
        chat=SimpleNamespace(type=ChatType.SUPERGROUP),
        reply_to_message=None,
    )
    assert extract_prompt_for_chat(group_mention_msg, bot_id=1, bot_username="mybot", reply_in_groups=True) == "price kya hai?"

    group_reply_msg = SimpleNamespace(
        text="Aur detail batao",
        chat=SimpleNamespace(type=ChatType.GROUP),
        reply_to_message=SimpleNamespace(from_user=SimpleNamespace(id=1)),
    )
    assert extract_prompt_for_chat(group_reply_msg, bot_id=1, bot_username="mybot", reply_in_groups=True) == "Aur detail batao"


@pytest.mark.asyncio
async def test_bot_pause_resume_and_cooldown() -> None:
    now = [100.0]
    provider = FakeProvider(reply_text="Auto reply!")
    settings = _make_settings(cooldown_seconds=5.0, allowed_user_ids={42})
    service = AIReplyService(settings, provider=provider)
    bot = TelegramAutoReplyBot(settings=settings, ai_service=service, clock=lambda: now[0])

    replies: list[str] = []
    actions: list[str] = []

    class DummyMessage:
        def __init__(self, text: str, chat_id: int = 42, user_id: int = 42) -> None:
            self.text = text
            self.chat = SimpleNamespace(id=chat_id, type=ChatType.PRIVATE)
            self.reply_to_message = None

        async def reply_text(self, text: str) -> None:
            replies.append(text)

    class DummyBot:
        id = 999
        username = "helper_bot"

        async def send_chat_action(self, chat_id: int, action: str) -> None:
            actions.append(action)

    context = SimpleNamespace(bot=DummyBot())

    def make_update(text: str, user_id: int = 42, chat_id: int = 42) -> SimpleNamespace:
        msg = DummyMessage(text=text, chat_id=chat_id, user_id=user_id)
        return SimpleNamespace(
            effective_message=msg,
            effective_chat=msg.chat,
            effective_user=SimpleNamespace(id=user_id, is_bot=False),
        )

    # Unauthorized user is ignored
    await bot.handle_text_message(make_update("Hi", user_id=777), context)  # type: ignore[arg-type]
    assert replies == []

    # Allowed user gets auto-reply
    await bot.handle_text_message(make_update("Hi"), context)  # type: ignore[arg-type]
    assert replies == ["Auto reply!"]
    assert len(actions) == 1

    # Immediate second message is skipped due to cooldown
    await bot.handle_text_message(make_update("Hello again"), context)  # type: ignore[arg-type]
    assert replies == ["Auto reply!"]

    # After cooldown, pause stops auto-reply and resume re-enables it
    now[0] += 10.0
    await bot.pause_command(make_update("/pause"), context)  # type: ignore[arg-type]
    await bot.handle_text_message(make_update("Are you there?"), context)  # type: ignore[arg-type]
    assert len(replies) == 2  # initial reply + pause confirmation

    await bot.resume_command(make_update("/resume"), context)  # type: ignore[arg-type]
    await bot.handle_text_message(make_update("Now?"), context)  # type: ignore[arg-type]
    assert replies[-1] == "Auto reply!"

    app = bot.build_application()
    registered_commands = {
        cmd
        for handler in app.handlers[0]
        if hasattr(handler, "commands")
        for cmd in handler.commands
    }
    assert "status" not in registered_commands


def test_settings_uses_render_external_url_for_webhook() -> None:
    settings = Settings.from_env(
        {
            "TELEGRAM_BOT_TOKEN": "abc",
            "GEMINI_API_KEY": "key-123",
            "RENDER_EXTERNAL_URL": "https://my-bot.onrender.com/",
            "PORT": "10000",
        },
        load_file=False,
    )
    assert settings.webhook_url == "https://my-bot.onrender.com"
    assert settings.port == 10000


def test_webhook_app_health_and_secret_verification() -> None:
    fake_ptb_app = SimpleNamespace(
        initialize=AsyncMock(),
        start=AsyncMock(),
        stop=AsyncMock(),
        shutdown=AsyncMock(),
        process_update=AsyncMock(),
        bot=SimpleNamespace(set_webhook=AsyncMock()),
    )
    settings = _make_settings(
        webhook_url="https://example.onrender.com",
        webhook_secret="my-secret-123",
    )
    web_app = create_webhook_app(fake_ptb_app, settings, register_webhook=True)  # type: ignore[arg-type]

    with TestClient(web_app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"

        root_resp = client.get("/")
        assert root_resp.status_code == 200

        bad_secret_resp = client.post("/webhook", json={"update_id": 1}, headers={"X-Telegram-Bot-Api-Secret-Token": "wrong"})
        assert bad_secret_resp.status_code == 403

        ok_resp = client.post("/webhook", json={"update_id": 2}, headers={"X-Telegram-Bot-Api-Secret-Token": "my-secret-123"})
        assert ok_resp.status_code == 200
        assert ok_resp.json() == {"ok": True}

    fake_ptb_app.bot.set_webhook.assert_awaited_once()
    fake_ptb_app.process_update.assert_awaited_once()


def test_normalize_webhook_secret_sanitizes_invalid_chars() -> None:
    assert normalize_webhook_secret(None) is None
    assert normalize_webhook_secret("valid_Secret-123") == "valid_Secret-123"

    normalized = normalize_webhook_secret("abc+def/ghi==")
    assert normalized is not None
    assert len(normalized) == 64
    assert normalized.isalnum()
    assert normalized == normalize_webhook_secret("abc+def/ghi==")


def test_create_fallback_providers_orders_groq_then_openai() -> None:
    settings = _make_settings(
        ai_provider="gemini",
        gemini_api_key="g-key",
        gemini_api_keys=("g-key", "g-key-2"),
        groq_api_key="groq-key",
        openrouter_api_key="or-key",
        mistral_api_key="m-key",
        openai_api_key="oa-key",
    )
    named = create_named_fallback_providers(settings)
    assert [(name, provider.model_name) for name, provider in named] == [
        ("gemini", "gemini-3.5-flash-lite"),
        ("groq", "openai/gpt-oss-120b"),
        ("openrouter", "openrouter/free"),
        ("mistral", "mistral-small-latest"),
        ("openai", "gpt-4o-mini"),
    ]


def test_extract_image_prompt_matches_explicit_requests_only() -> None:
    assert extract_image_prompt("generate image of a sunset over Delhi") == "a sunset over Delhi"
    assert extract_image_prompt("draw a cyberpunk rickshaw") == "cyberpunk rickshaw"
    assert extract_image_prompt("image banao ek cute billi") == "ek cute billi"
    assert extract_image_prompt("photo bana do mountain ki") == "mountain ki"
    assert extract_image_prompt("Kya tum image generate kar sakte ho?") is None
    assert extract_image_prompt("How is the weather today?") is None


@pytest.mark.asyncio
async def test_image_generation_service_falls_back_on_failure() -> None:
    class FailingImgProvider:
        name = "broken"

        def generate(self, prompt: str) -> bytes:
            raise RuntimeError("rate limited")

    class WorkingImgProvider:
        name = "backup"

        def generate(self, prompt: str) -> bytes:
            return b"JPEGDATA:" + prompt.encode("utf-8")

    service = ImageGenerationService(
        _make_settings(),
        providers=[FailingImgProvider(), WorkingImgProvider()],
    )
    data = await service.generate_image("cute cat")
    assert data == b"JPEGDATA:cute cat"


@pytest.mark.asyncio
async def test_bot_handles_img_command_and_natural_image_prompt() -> None:
    class FakeImageService:
        async def generate_image(self, prompt: str) -> bytes:
            return b"IMG:" + prompt.encode("utf-8")

    settings = _make_settings()
    ai_service = AIReplyService(settings, provider=FakeProvider())
    bot = TelegramAutoReplyBot(
        settings=settings,
        ai_service=ai_service,
        image_service=FakeImageService(),  # type: ignore[arg-type]
        clock=lambda: 100.0,
    )

    photos: list[tuple[bytes, str]] = []
    texts: list[str] = []
    actions: list[str] = []

    class DummyMessage:
        def __init__(self, text: str) -> None:
            self.text = text
            self.chat = SimpleNamespace(id=12, type=ChatType.PRIVATE)
            self.reply_to_message = None

        async def reply_photo(self, photo, caption: str = "") -> None:
            photos.append((photo.read(), caption))

        async def reply_text(self, text: str) -> None:
            texts.append(text)

    class DummyBot:
        id = 1
        username = "mybot"

        async def send_chat_action(self, chat_id: int, action: str) -> None:
            actions.append(action)

    context = SimpleNamespace(bot=DummyBot(), args=["neon", "city"])
    msg1 = DummyMessage("/img neon city")
    update1 = SimpleNamespace(
        effective_message=msg1,
        effective_chat=msg1.chat,
        effective_user=SimpleNamespace(id=12, is_bot=False),
    )
    await bot.image_command(update1, context)  # type: ignore[arg-type]
    assert photos[-1] == (b"IMG:neon city", "neon city")

    msg2 = DummyMessage("image banao ek cute dog")
    update2 = SimpleNamespace(
        effective_message=msg2,
        effective_chat=msg2.chat,
        effective_user=SimpleNamespace(id=12, is_bot=False),
    )
    await bot.handle_text_message(update2, context)  # type: ignore[arg-type]
    assert photos[-1] == (b"IMG:ek cute dog", "ek cute dog")
    assert texts == []


@pytest.mark.asyncio
async def test_bot_handles_photo_voice_and_start_buttons() -> None:
    class VisionVoiceProvider(FakeProvider):
        def generate_with_image(
            self,
            system_prompt: str,
            prompt: str,
            image_bytes: bytes,
            mime_type: str = "image/jpeg",
        ) -> str:
            return f"Vision({len(image_bytes)}): {prompt}"

    settings = _make_settings()
    provider = VisionVoiceProvider(reply_text="Voice reply ok")
    ai_service = AIReplyService(settings, provider=provider)
    ai_service.transcribe_voice = AsyncMock(return_value="Mera voice test")  # type: ignore[method-assign]
    bot = TelegramAutoReplyBot(settings=settings, ai_service=ai_service, clock=lambda: 100.0)

    replies: list[str] = []
    markups: list[object] = []

    class DummyFile:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        async def download_as_bytearray(self) -> bytearray:
            return bytearray(self._payload)

    class DummyMedia:
        def __init__(self, payload: bytes, mime_type: str = "audio/ogg") -> None:
            self._payload = payload
            self.mime_type = mime_type

        async def get_file(self) -> DummyFile:
            return DummyFile(self._payload)

    class DummyMessage:
        def __init__(self, caption: str | None = None, photo=None, voice=None) -> None:
            self.text = None
            self.caption = caption
            self.photo = photo
            self.voice = voice
            self.audio = None
            self.chat = SimpleNamespace(id=55, type=ChatType.PRIVATE)
            self.reply_to_message = None

        async def reply_text(self, text: str, reply_markup=None) -> None:
            replies.append(text)
            if reply_markup is not None:
                markups.append(reply_markup)

    class DummyBot:
        id = 1
        username = "mybot"

        async def send_chat_action(self, chat_id: int, action: str) -> None:
            return None

    context = SimpleNamespace(bot=DummyBot())

    # /start sends inline keyboard
    start_msg = DummyMessage()
    await bot.start_command(
        SimpleNamespace(
            effective_message=start_msg,
            effective_chat=start_msg.chat,
            effective_user=SimpleNamespace(id=55, is_bot=False),
        ),
        context,  # type: ignore[arg-type]
    )
    assert len(markups) == 1

    # Photo message triggers Vision reply
    photo_msg = DummyMessage(caption="Isme kya hai?", photo=[DummyMedia(b"JPEG123")])
    await bot.handle_photo_message(
        SimpleNamespace(
            effective_message=photo_msg,
            effective_chat=photo_msg.chat,
            effective_user=SimpleNamespace(id=55, is_bot=False),
        ),
        context,  # type: ignore[arg-type]
    )
    assert replies[-1] == "Vision(7): Isme kya hai?"

    # Voice message triggers transcription + text AI reply
    voice_msg = DummyMessage(voice=DummyMedia(b"OGGDATA"))
    await bot.handle_voice_message(
        SimpleNamespace(
            effective_message=voice_msg,
            effective_chat=voice_msg.chat,
            effective_user=SimpleNamespace(id=55, is_bot=False),
        ),
        context,  # type: ignore[arg-type]
    )
    assert replies[-1] == "Voice reply ok"
    assert provider.calls[-1][1][-1].content == "Mera voice test"

    # Inline callback button triggers reply
    cb_msg = DummyMessage()
    query = SimpleNamespace(data="action_img", message=cb_msg, answer=AsyncMock())
    await bot.button_callback(
        SimpleNamespace(
            callback_query=query,
            effective_chat=cb_msg.chat,
            effective_user=SimpleNamespace(id=55, is_bot=False),
        ),
        context,  # type: ignore[arg-type]
    )
    assert "/img" in replies[-1]
