from __future__ import annotations

import asyncio
import html
import logging
import os

from aiogram import Bot, Dispatcher, F
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.filters import CommandStart
from aiogram.types import Message
from dotenv import load_dotenv

from app.inference import URLClassifierService

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN")
MODEL_PATH = os.getenv("MODEL_PATH", "models/url_semantic_cnn.pt")

if not BOT_TOKEN:
    raise RuntimeError("Не найден BOT_TOKEN. Создай .env на основе .env.example")

logging.basicConfig(level=logging.INFO)

LABELS_RU = {
    "benign": "Безопасная",
    "phishing": "Фишинговая",
    "malware": "Вредоносная",
    "defacement": "Взломанная / defacement",
}

service = URLClassifierService(MODEL_PATH)

bot = Bot(
    token=BOT_TOKEN,
    default=DefaultBotProperties(parse_mode=ParseMode.HTML)
)

dp = Dispatcher()


def format_result(url: str, predicted_label: str, confidence: float, probabilities: dict[str, float]) -> str:
    safe_url = html.escape(url)
    label_ru = LABELS_RU.get(predicted_label, predicted_label)

    return (
        "🔎 <b>Результат проверки</b>\n\n"
        f"🔗 <b>Ссылка:</b> <code>{safe_url}</code>\n"
        f"🏷 <b>Тип:</b> <b>{label_ru}</b>\n"
        f"🎯 <b>Уверенность:</b> {confidence:.2f}%\n\n"
        "<b>Вероятности по классам:</b>\n"
        f"• Безопасная: {probabilities.get('benign', 0):.2f}%\n"
        f"• Фишинговая: {probabilities.get('phishing', 0):.2f}%\n"
        f"• Вредоносная: {probabilities.get('malware', 0):.2f}%\n"
        f"• Взломанная / defacement: {probabilities.get('defacement', 0):.2f}%\n\n"
        "⚠️ <i>Модель анализирует только текст URL и не открывает сайт.</i>"
    )


@dp.message(CommandStart())
async def start_handler(message: Message) -> None:
    text = (
        "Привет! Я проверяю ссылку только по её тексту.\n\n"
        "Пришли мне URL или домен, например:\n"
        "<code>paypal-login-check.example</code>\n"
        "<code>github.com/openai</code>\n\n"
        "Я определю, к какому классу относится ссылка."
    )
    await message.answer(text)


@dp.message(F.text)
async def classify_handler(message: Message) -> None:
    raw = message.text.strip()
    result = service.predict(raw)

    answer = format_result(
        url=raw,
        predicted_label=result.label,
        confidence=result.confidence * 100,
        probabilities={label: prob * 100 for label, prob in result.probabilities.items()},
    )

    await message.answer(answer)


async def main() -> None:
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())