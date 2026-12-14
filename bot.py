"""Telegram bot entry point and message/command handlers."""

from __future__ import annotations

from contextlib import asynccontextmanager
import hashlib
from io import BytesIO
import logging
import re
import secrets
import time
from typing import Callable

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from telegram import Message, Update
from telegram.constants import ChatAction, ChatType
from telegram.ext import Application, ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters
import uvicorn

from ai_service import AIReplyService
from config import Settings
from image_service import ImageGenerationService

TELEGRAM_MAX_MESSAGE_LENGTH = 4096

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def split_message(text: str, max_length: int = TELEGRAM_MAX_MESSAGE_LENGTH) -> list[str]:
    """Split a long reply into Telegram-safe chunks, preferring line/space boundaries."""
    if len(text) <= max_length:
        return [text]

    chunks: list[str] = []
    remaining = text
    while len(remaining) > max_length:
        split_at = remaining.rfind("\n", 0, max_length)
        if split_at <= 0:
            split_at = remaining.rfind(" ", 0, max_length)
        if split_at <= 0:
            split_at = max_length

        chunks.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip()

    if remaining:
        chunks.append(remaining)
    return chunks


def extract_prompt_for_chat(
    message: Message,
    bot_id: int | None,
    bot_username: str | None,
    reply_in_groups: bool,
) -> str | None:
    """Return cleaned prompt text if the bot should auto-reply to this message, else None."""
    text = (message.text or "").strip()
    if not text:
        return None

    chat_type = message.chat.type
    if chat_type == ChatType.PRIVATE:
        return text

    if not reply_in_groups or chat_type not in {ChatType.GROUP, ChatType.SUPERGROUP}:
        return None

    is_reply_to_bot = (
        message.reply_to_message is not None
        and message.reply_to_message.from_user is not None
        and bot_id is not None
        and message.reply_to_message.from_user.id == bot_id
    )

    mention_pattern = None
    is_mentioned = False
    if bot_username:
        mention_pattern = re.compile(rf"@{re.escape(bot_username)}\b", re.IGNORECASE)
        is_mentioned = bool(mention_pattern.search(text))

    if not is_mentioned and not is_reply_to_bot:
        return None

    cleaned = mention_pattern.sub("", text).strip() if mention_pattern else text
    return cleaned or "Hello!"


IMAGE_COMMAND_PATTERNS = (
    re.compile(
        r"^(?:please\s+)?(?:generate|create|make)\s+(?:an?\s+)?(?:image|picture|photo|art|illustration)\s*(?:of|for|:)?\s*(.+)$",
        re.IGNORECASE,
    ),
    re.compile(r"^(?:please\s+)?draw\s+(?:me\s+)?(?:an?\s+)?(.+)$", re.IGNORECASE),
    re.compile(
        r"^(?:ek\s+)?(?:image|photo|picture|pic|tasveer)\s+(?:banao|bana\s*do|generate\s*karo|generate\s*kro|create\s*karo)\s*(?:of|ki|:)?\s*(.+)$",
        re.IGNORECASE,
    ),
)


def extract_image_prompt(text: str) -> str | None:
    """Extract an image generation prompt if the text explicitly requests generating an image."""
    cleaned = text.strip()
    if not cleaned:
        return None
    for pattern in IMAGE_COMMAND_PATTERNS:
        match = pattern.match(cleaned)
        if match:
            prompt = match.group(1).strip(" :.-")
            if prompt:
                return prompt
    return None


class TelegramAutoReplyBot:
    """Coordinates Telegram updates, access/cooldown guards, and AI auto-replies."""

    def __init__(
        self,
        settings: Settings,
        ai_service: AIReplyService,
        image_service: ImageGenerationService | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self.ai_service = ai_service
        self.image_service = image_service or ImageGenerationService(settings)
        self._clock = clock
        self._paused_chats: set[int] = set()
        self._last_user_reply: dict[int, float] = {}

    def is_user_allowed(self, user_id: int | None) -> bool:
        if not self.settings.allowed_user_ids:
            return True
        return user_id is not None and user_id in self.settings.allowed_user_ids

    def is_chat_paused(self, chat_id: int) -> bool:
        return chat_id in self._paused_chats

    def _check_and_update_cooldown(self, user_id: int | None) -> bool:
        cooldown = self.settings.cooldown_seconds
        if cooldown <= 0 or user_id is None:
            return True
        now = self._clock()
        last_time = self._last_user_reply.get(user_id)
        if last_time is not None and (now - last_time) < cooldown:
            return False
        self._last_user_reply[user_id] = now
        return True

    async def start_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_message:
            return
        if not self.is_user_allowed(update.effective_user.id if update.effective_user else None):
            await update.effective_message.reply_text("Sorry, you are not authorized to use this bot.")
            return

        await update.effective_message.reply_text(
            "Namaste! Main aapka AI Auto-Reply Bot hoon.\n"
            "Bas koi bhi message bhejiye aur main turant reply dunga.\n\n"
            "Commands:\n"
            "/img <prompt> - AI se free image banayein\n"
            "/help - Sabhi commands dekhein\n"
            "/reset - Chat memory clear karein\n"
            "/pause - Auto-reply pause karein\n"
            "/resume - Auto-reply wapas chalu karein"
        )

    async def help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_message:
            return
        await update.effective_message.reply_text(
            "Available commands:\n"
            "/start - Welcome message\n"
            "/img <prompt> - Generate an AI image (e.g. /img sunset over mountains)\n"
            "/reset - Clear recent conversation memory for this chat\n"
            "/pause - Pause automatic replies in this chat\n"
            "/resume - Resume automatic replies in this chat\n\n"
            "Tip: Chat mein 'image banao ...' ya 'generate image of ...' likh kar bhi photo banwa sakte hain.\n"
            "Group chats mein mujhe @mention karein ya mere message par reply karein."
        )

    async def reset_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_chat or not update.effective_message:
            return
        if not self.is_user_allowed(update.effective_user.id if update.effective_user else None):
            return
        self.ai_service.clear_history(update.effective_chat.id)
        await update.effective_message.reply_text("Conversation memory cleared for this chat.")

    async def pause_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_chat or not update.effective_message:
            return
        if not self.is_user_allowed(update.effective_user.id if update.effective_user else None):
            return
        self._paused_chats.add(update.effective_chat.id)
        await update.effective_message.reply_text("Auto-reply paused for this chat. Use /resume to turn it back on.")

    async def resume_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_chat or not update.effective_message:
            return
        if not self.is_user_allowed(update.effective_user.id if update.effective_user else None):
            return
        self._paused_chats.discard(update.effective_chat.id)
        await update.effective_message.reply_text("Auto-reply resumed for this chat.")

    async def _send_generated_image(
        self,
        message: Message,
        chat_id: int,
        context: ContextTypes.DEFAULT_TYPE,
        prompt: str,
    ) -> None:
        await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.UPLOAD_PHOTO)
        try:
            image_bytes = await self.image_service.generate_image(prompt)
        except Exception:
            logger.exception("Image generation failed for chat %s", chat_id)
            await message.reply_text("Sorry, abhi image generate nahi ho payi. Thodi der baad dobara try karein.")
            return

        photo_file = BytesIO(image_bytes)
        photo_file.name = "generated.jpg"
        await message.reply_photo(photo=photo_file, caption=prompt[:1000])

    async def image_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        message = update.effective_message
        chat = update.effective_chat
        user = update.effective_user
        if not message or not chat:
            return
        if not self.is_user_allowed(user.id if user else None):
            return
        if not self.settings.enable_image_generation:
            await message.reply_text("Image generation is currently disabled.")
            return

        args = getattr(context, "args", None) or []
        prompt = " ".join(args).strip()
        if not prompt and message.text:
            prompt = re.sub(r"^/img(?:@\w+)?\s*", "", message.text.strip(), flags=re.IGNORECASE).strip()

        if not prompt:
            await message.reply_text("Usage: /img <description>\nExample: /img cute robot in Delhi")
            return

        if not self._check_and_update_cooldown(user.id if user else None):
            return

        await self._send_generated_image(message=message, chat_id=chat.id, context=context, prompt=prompt)

    async def handle_text_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        message = update.effective_message
        chat = update.effective_chat
        user = update.effective_user
        if not message or not chat:
            return
        if user and user.is_bot:
            return
        if not self.is_user_allowed(user.id if user else None):
            return
        if self.is_chat_paused(chat.id):
            return

        bot_id = context.bot.id if context.bot else None
        bot_username = context.bot.username if context.bot else None
        prompt = extract_prompt_for_chat(
            message=message,
            bot_id=bot_id,
            bot_username=bot_username,
            reply_in_groups=self.settings.reply_in_groups,
        )
        if prompt is None:
            return

        if not self._check_and_update_cooldown(user.id if user else None):
            return

        if self.settings.enable_image_generation:
            image_prompt = extract_image_prompt(prompt)
            if image_prompt is not None:
                await self._send_generated_image(
                    message=message,
                    chat_id=chat.id,
                    context=context,
                    prompt=image_prompt,
                )
                return

        await context.bot.send_chat_action(chat_id=chat.id, action=ChatAction.TYPING)
        reply = await self.ai_service.generate_reply(chat_id=chat.id, user_text=prompt)
        for chunk in split_message(reply):
            await message.reply_text(chunk)

    def build_application(self) -> Application:
        """Create and configure the python-telegram-bot Application."""
        app = ApplicationBuilder().token(self.settings.telegram_bot_token).build()
        app.add_handler(CommandHandler("start", self.start_command))
        app.add_handler(CommandHandler("help", self.help_command))
        app.add_handler(CommandHandler("img", self.image_command))
        app.add_handler(CommandHandler("reset", self.reset_command))
        app.add_handler(CommandHandler("pause", self.pause_command))
        app.add_handler(CommandHandler("resume", self.resume_command))
        app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.handle_text_message))
        return app


def normalize_webhook_secret(secret: str | None) -> str | None:
    """Ensure webhook secret matches Telegram's [A-Za-z0-9_-]{1,256} requirement."""
    if not secret:
        return None
    if re.fullmatch(r"[A-Za-z0-9_-]{1,256}", secret):
        return secret
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def create_webhook_app(ptb_app: Application, settings: Settings, register_webhook: bool = True) -> Starlette:
    """Build an ASGI Starlette app with healthcheck and Telegram webhook endpoints."""
    webhook_secret = normalize_webhook_secret(settings.webhook_secret)

    @asynccontextmanager
    async def lifespan(_: Starlette):
        await ptb_app.initialize()
        await ptb_app.start()
        if register_webhook and settings.webhook_url:
            target_url = f"{settings.webhook_url}/webhook"
            await ptb_app.bot.set_webhook(
                url=target_url,
                secret_token=webhook_secret,
                allowed_updates=Update.ALL_TYPES,
            )
            logger.info("Telegram webhook registered at %s", target_url)
        try:
            yield
        finally:
            await ptb_app.stop()
            await ptb_app.shutdown()

    async def health(_: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "mode": "webhook"})

    async def telegram_webhook(request: Request) -> Response:
        if webhook_secret:
            header_secret = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
            if not secrets.compare_digest(header_secret, webhook_secret):
                return JSONResponse({"error": "forbidden"}, status_code=403)

        try:
            payload = await request.json()
        except Exception:
            return JSONResponse({"error": "invalid json"}, status_code=400)

        update = Update.de_json(payload, ptb_app.bot)
        if update is not None:
            await ptb_app.process_update(update)
        return JSONResponse({"ok": True})

    return Starlette(
        routes=[
            Route("/", health, methods=["GET"]),
            Route("/health", health, methods=["GET"]),
            Route("/webhook", telegram_webhook, methods=["POST"]),
        ],
        lifespan=lifespan,
    )


def main() -> None:
    """Load settings and run the Telegram bot (webhook mode in cloud, polling locally)."""
    settings = Settings.from_env()
    ai_service = AIReplyService(settings)
    bot = TelegramAutoReplyBot(settings=settings, ai_service=ai_service)
    app = bot.build_application()

    if settings.webhook_url:
        logger.info(
            "Starting Telegram Auto-Reply Bot in WEBHOOK mode on port %s (provider=%s, model=%s)",
            settings.port,
            ai_service.provider_name,
            ai_service.model_name,
        )
        web_app = create_webhook_app(ptb_app=app, settings=settings)
        uvicorn.run(web_app, host="0.0.0.0", port=settings.port)
    else:
        logger.info(
            "Starting Telegram Auto-Reply Bot in POLLING mode (provider=%s, model=%s, reply_in_groups=%s)",
            ai_service.provider_name,
            ai_service.model_name,
            settings.reply_in_groups,
        )
        app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
