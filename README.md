# Telegram AI Auto-Reply Bot

A Python Telegram automation bot built with `python-telegram-bot` that automatically replies to incoming messages using **Google Gemini** or **OpenAI** (including OpenAI-compatible endpoints).

## Features

- **Automatic AI Replies**: Responds to private DMs automatically with context-aware replies.
- **Smart Group Support**: In group chats (`REPLY_IN_GROUPS=true`), replies when `@mentioned` or when someone replies to the bot's message.
- **Multi-Provider + Multi-Key Rotation**: Supports Google Gemini (`gemini-3.5-flash-lite`), Groq (`openai/gpt-oss-120b`), OpenRouter (`openrouter/free`), Mistral (`mistral-small-latest`), OpenAI (`gpt-4o-mini`), and local **Ollama** (`OLLAMA_BASE_URL`), plus comma-separated backup keys (`GEMINI_API_KEYS`, `GROQ_API_KEYS`, etc.).
- **Unlimited FAQ/Keyword Fallback (`faq_rules.json`)**: If all AI API quotas run out (or when `AUTO_REPLY_MODE=rules_first` / `rules_only`), local keyword rules ensure the bot never stops replying.
- **Free AI Image Generation**: Use `/img <prompt>` or natural requests like `"image banao ..."` / `"generate image of ..."` powered by Pollinations.ai (zero API key required), with optional Cloudflare Workers AI (`FLUX.1-schnell`) and Hugging Face backups.
- **Vision & Voice Support**: Send any **photo** (analyzed via Gemini Vision) or **voice note** (transcribed via Groq `whisper-large-v3-turbo`) and receive an automatic smart reply.
- **Interactive `/start` Menu**: Clickable inline buttons for Generate Image, Help, and Reset Chat.
- **Conversation Memory**: Remembers recent messages per chat (`MAX_HISTORY_MESSAGES`).
- **Built-in Commands**:
  - `/start` — Welcome message
  - `/help` — Command list
  - `/img <prompt>` — Generate an AI image
  - `/reset` — Clear chat memory
  - `/pause` — Pause auto-replies in the current chat
  - `/resume` — Resume auto-replies in the current chat
- **Access & Spam Guards**: Optional `ALLOWED_USER_IDS` allowlist and `COOLDOWN_SECONDS` rate limit.

## Setup

### 1. Create a Telegram Bot Token
1. Open Telegram and message [@BotFather](https://t.me/BotFather).
2. Send `/newbot` and follow the instructions to name your bot.
3. Copy the HTTP API token provided by BotFather.

### 2. Get an AI API Key
- **Gemini (Recommended)**: Get a free or paid API key from [Google AI Studio](https://aistudio.google.com/apikey).
- **OpenAI**: Get an API key from the [OpenAI Platform](https://platform.openai.com/api-keys).

### 3. Install Dependencies
```powershell
cd C:\Users\ishant\.gemini\antigravity\scratch\telegram-autoreply-bot
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 4. Configure `.env`
Copy `.env.example` to `.env` and fill in your keys:
```powershell
Copy-Item .env.example .env
```
Edit `.env`:
```env
TELEGRAM_BOT_TOKEN=123456:ABC-DEF...
AI_PROVIDER=gemini
GEMINI_API_KEY=AIza...
```

### 5. Run Locally (Polling Mode)
```powershell
python bot.py
```

### 6. Deploy Free 24/7 on Render (Cloud Webhook Mode - No Credit Card Needed)
1. Push this folder to a **GitHub** repository (make sure `.env` is NOT committed — `.gitignore` already excludes it).
2. Create a free account at [Render](https://render.com) (sign up with GitHub, no credit card required).
3. Click **New +** -> **Blueprint** (or **Web Service**) and select your GitHub repo (`render.yaml` is already included!).
4. Add your secret environment variables in Render Dashboard:
   - `TELEGRAM_BOT_TOKEN`
   - `GEMINI_API_KEY` (and optionally `OPENAI_API_KEY` as backup)
5. Deploy! Render automatically provides `RENDER_EXTERNAL_URL` and `PORT`, so `bot.py` switches to **Webhook mode** and registers your Telegram webhook at `/webhook`.
6. *(Optional)* Render's free tier sleeps after 15 minutes of inactivity and wakes up automatically when someone messages your bot (~30s first-message delay). To keep it warm with zero delay, add a free monitor on [UptimeRobot](https://uptimerobot.com) pinging `https://<your-app>.onrender.com/health` every 5 minutes.

### 7. Run Tests
```powershell
pytest
```
