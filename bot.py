import os
import json
import random
import logging
import asyncio
from pathlib import Path
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import ApplicationBuilder, MessageHandler, filters, ContextTypes
from openai import AsyncOpenAI, RateLimitError, APIStatusError

load_dotenv()

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
logger = logging.getLogger(__name__)

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
CHAT_HISTORY_FILE = os.getenv("CHAT_HISTORY_FILE", "chat_export.json")

# Список моделей — пробуем по порядку если предыдущая недоступна
FALLBACK_MODELS = [
    "meta-llama/llama-3.3-70b-instruct:free",
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"
    "microsoft/phi-4-reasoning-plus:free",
    "openrouter/owl-alpha",
    "poolside/laguna-xs.2:free",
    "poolside/laguna-m.1:free",
    "liquid/lfm-2.5-1.2b-instruct:free",
    "openai/gpt-oss-120b:free",
    "openai/gpt-oss-20b:free"
]

client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
    max_retries=0,  # отключаем автоповтор — сами управляем fallback
)

chat_history: dict[str, list[str]] = {}


def load_chat_history(filepath: str) -> dict[str, list[str]]:
    path = Path(filepath)
    if not path.exists():
        logger.warning(f"Файл истории чата не найден: {filepath}")
        return {}

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    messages_by_user: dict[str, list[str]] = {}

    for msg in data.get("messages", []):
        if msg.get("type") != "message":
            continue

        author = msg.get("from", "").strip()
        if not author:
            continue

        text = msg.get("text", "")
        if isinstance(text, list):
            text = "".join(
                part if isinstance(part, str) else part.get("text", "")
                for part in text
            )
        text = text.strip()

        if len(text) < 3:
            continue

        if author not in messages_by_user:
            messages_by_user[author] = []
        messages_by_user[author].append(text)

    logger.info(f"Загружена история чата. Участники: {list(messages_by_user.keys())}")
    for user, msgs in messages_by_user.items():
        logger.info(f"  {user}: {len(msgs)} сообщений")

    return messages_by_user


def build_system_prompt(history: dict[str, list[str]]) -> str:
    if not history:
        return (
            "Ты участник группового чата друзей. "
            "Общайся в разговорном стиле, с юмором и иронией."
        )

    prompt = (
        "Ты — полноправный участник группового чата друзей. "
        "Ты вырос в этом чате и впитал манеру общения всех его участников. "
        "Ты говоришь так же, как они: те же словечки, та же пунктуация, тот же юмор, те же темы.\n\n"
        "Вот примеры сообщений из этого чата — изучи стиль:\n\n"
    )

    all_msgs = []
    for msgs in history.values():
        samples = random.sample(msgs, min(40, len(msgs)))
        all_msgs.extend(samples)

    random.shuffle(all_msgs)
    for msg in all_msgs:
        prompt += f"• {msg}\n"

    prompt += (
        "\nПравила общения:\n"
        "- Ты просто участник чата, никогда не говори что ты бот или ИИ\n"
        "- Отвечай коротко, как в живом чате — без длинных монологов\n"
        "- Используй тот же сленг, мемы, сокращения и стиль пунктуации что и в примерах\n"
        "- Можешь материться если это типично для чата\n"
        "- Никогда не объясняй свои действия и не выходи из роли\n"
        "- Отвечай только по-русски\n"
    )

    return prompt


def get_recent_context(context_window: list[dict], limit: int = 10) -> str:
    if not context_window:
        return ""
    recent = context_window[-limit:]
    lines = [f"{m['from']}: {m['text']}" for m in recent]
    return "Последние сообщения в чате:\n" + "\n".join(lines)


async def call_with_fallback(system: str, user: str) -> str:
    """Пробует модели по очереди, пока одна не ответит."""
    last_error = None

    for model in FALLBACK_MODELS:
        try:
            logger.info(f"Пробую модель: {model}")
            response = await client.chat.completions.create(
                model=model,
                max_tokens=300,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            reply = response.choices[0].message.content
            logger.info(f"Ответила модель: {model}")
            return reply

        except RateLimitError as e:
            logger.warning(f"Модель {model} перегружена (429), пробую следующую...")
            last_error = e
            continue

        except APIStatusError as e:
            if e.status_code == 404:
                logger.warning(f"Модель {model} недоступна (404), пробую следующую...")
                last_error = e
                continue
            raise  # другие ошибки не глотаем

    raise last_error or Exception("Все модели недоступны")


async def auto_message(context: ContextTypes.DEFAULT_TYPE):
    """Бот сам пишет сообщение в чат по счётчику."""
    job = context.job
    chat_id = job.chat_id

    recent_messages = job.data.get("recent_messages", [])
    recent_ctx = get_recent_context(recent_messages)
    user_prompt = (
        f"{recent_ctx}\n\n"
        "Напиши что-нибудь от себя — прокомментируй разговор, кинь мем, "
        "пошути или просто встрянь в тему. Коротко, как в чате."
    )

    try:
        reply = await call_with_fallback(build_system_prompt(chat_history), user_prompt)
        await context.bot.send_message(chat_id=chat_id, text=reply)
        logger.info(f"Авто-сообщение в чат {chat_id}: {reply[:80]}...")
    except Exception as e:
        logger.error(f"Ошибка авто-сообщения: {e}")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message = update.message
    if not message or not message.text:
        return

    bot_username = context.bot.username
    text = message.text
    sender_name = message.from_user.first_name or "Кто-то"

    if "recent_messages" not in context.chat_data:
        context.chat_data["recent_messages"] = []

    context.chat_data["recent_messages"].append({
        "from": sender_name,
        "text": text
    })
    context.chat_data["recent_messages"] = context.chat_data["recent_messages"][-30:]

    # Счётчик сообщений для авто-ответа
    if "msg_count" not in context.chat_data:
        context.chat_data["msg_count"] = 0
        context.chat_data["next_auto"] = random.randint(5, 10)

    # Не считаем сообщения от самого бота
    if not (message.from_user and message.from_user.is_bot):
        context.chat_data["msg_count"] += 1

    bot_mentioned = (
        f"@{bot_username}".lower() in text.lower()
        or (message.reply_to_message and message.reply_to_message.from_user.id == context.bot.id)
    )

    # Авто-сообщение по счётчику (только если бота не тегнули)
    if not bot_mentioned and context.chat_data["msg_count"] >= context.chat_data["next_auto"]:
        context.chat_data["msg_count"] = 0
        context.chat_data["next_auto"] = random.randint(5, 10)
        logger.info(f"Авто-сообщение сработало, следующее через {context.chat_data['next_auto']} сообщений")
        # Запускаем с небольшой задержкой чтобы не выглядело мгновенным
        context.application.job_queue.run_once(
            auto_message,
            when=random.randint(3, 10),
            chat_id=message.chat_id,
            data={"recent_messages": context.chat_data["recent_messages"]},
        )
        return

    if not bot_mentioned:
        return

    clean_text = text.replace(f"@{bot_username}", "").strip()
    if not clean_text:
        clean_text = "Привет"

    logger.info(f"Запрос от {sender_name}: {clean_text}")

    recent_ctx = get_recent_context(context.chat_data["recent_messages"])
    user_prompt = f"{recent_ctx}\n\n{sender_name} обращается к тебе: {clean_text}"

    try:
        await context.bot.send_chat_action(chat_id=message.chat_id, action="typing")
        reply = await call_with_fallback(build_system_prompt(chat_history), user_prompt)
        await message.reply_text(reply)
        logger.info(f"Ответ: {reply[:80]}...")

    except Exception as e:
        logger.error(f"Все модели недоступны: {e}")
        await message.reply_text("Все модели сейчас перегружены, попробуй чуть позже.")


async def main():
    if not TELEGRAM_TOKEN:
        raise ValueError("TELEGRAM_TOKEN не задан в .env")
    if not OPENROUTER_API_KEY:
        raise ValueError("OPENROUTER_API_KEY не задан в .env")

    global chat_history
    chat_history = load_chat_history(CHAT_HISTORY_FILE)

    app = ApplicationBuilder().token(TELEGRAM_TOKEN).arbitrary_callback_data(True).build()
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    models_str = " → ".join(FALLBACK_MODELS)
    logger.info(f"Бот запущен. Модели (по приоритету): {models_str}")
    await app.initialize()
    await app.start()
    await app.updater.start_polling(drop_pending_updates=True)

    try:
        await asyncio.Event().wait()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Остановка бота...")
    finally:
        await app.updater.stop()
        await app.stop()
        await app.shutdown()


if __name__ == "__main__":
    asyncio.run(main())