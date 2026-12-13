import asyncio
import logging
import os
import threading

from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart
from aiogram.types import BufferedInputFile, Message
from dotenv import load_dotenv
from flask import Flask

from analyzer import analyze, render_debug

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("dirtbot")

BOT_TOKEN = os.getenv("BOT_TOKEN")
if not BOT_TOKEN:
    raise SystemExit("BOT_TOKEN не задан")

DISCLAIMER = "(фото не сохраняются)"

# ---------- Telegram ----------

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()


@dp.message(CommandStart())
async def on_start(message: Message) -> None:
    await message.answer(
        "Пришли фото — посчитаю индекс грязнульности.\n\n" + DISCLAIMER
    )


async def _process_photo(message: Message, data: bytes) -> None:
    try:
        result = analyze(data)
    except ValueError as e:
        await message.reply(f"Не смог обработать фото: {e}")
        return
    except Exception:
        log.exception("analyze() упал с неожиданной ошибкой")
        await message.reply("Ошибка при обработке фото. Попробуй другое.")
        return

    # Безопасное чтение полей с fallback-значениями
    def g(key, default=0.0):
        return result.get(key, default)

    score = g("score")
    skin = g("skin_score")
    outfit = g("outfit_score")
    makeup = g("makeup_score")
    palette = g("palette_score")
    dark = g("dark_score")
    face = g("face_found", False)
    notes = result.get("notes", [])

    text = (
        f"Индекс грязнульности: <b>{score}/100</b>\n\n"
        f"Кожа: {skin * 100:.1f}%\n"
        f"Одежда: {outfit * 100:.1f}%\n"
        f"Макияж: {makeup * 100:.1f}%\n"
        f"Палитра: {palette * 100:.1f}%\n"
        f"Тёмное: {dark * 100:.1f}%\n"
        f"Лицо: {'найдено' if face else 'не найдено'}\n\n"
        + DISCLAIMER
    )
    await message.reply(text, parse_mode="HTML")

    if notes:
        log.info("notes: %s", "; ".join(str(n) for n in notes))

    try:
        debug_png = render_debug(data)
        await message.reply_photo(
            BufferedInputFile(debug_png, filename="mask.png"),
            caption="Красным — кожа, зелёным — лицо, жёлтым — глаза, розовым — рот.",
        )
    except Exception:
        log.exception("render_debug() упал")


@dp.message(F.photo)
async def on_photo(message: Message) -> None:
    try:
        photo = message.photo[-1]
        file = await bot.get_file(photo.file_id)
        buf = await bot.download_file(file.file_path)
        await _process_photo(message, buf.read())
    except Exception:
        log.exception("on_photo упал")
        await message.reply("Не смог скачать фото. Попробуй ещё раз.")


@dp.message(F.document)
async def on_document(message: Message) -> None:
    try:
        doc = message.document
        if not doc.mime_type or not doc.mime_type.startswith("image/"):
            await message.reply("Пришли изображение (jpg/png) или фото.")
            return
        file = await bot.get_file(doc.file_id)
        buf = await bot.download_file(file.file_path)
        await _process_photo(message, buf.read())
    except Exception:
        log.exception("on_document упал")
        await message.reply("Не смог обработать файл. Попробуй ещё раз.")


async def start_bot() -> None:
    log.info("Starting Telegram polling...")
    await dp.start_polling(bot, handle_signals=False)


# ---------- Flask ----------

web_app = Flask(__name__)


@web_app.route("/")
@web_app.route("/health")
@web_app.route("/healthz")
def health():
    return "Bot is running", 200


# ---------- Entrypoint ----------

def _run_bot_thread() -> None:
    try:
        asyncio.run(start_bot())
    except Exception:
        log.exception("Bot thread crashed")


if __name__ == "__main__":
    threading.Thread(target=_run_bot_thread, daemon=True).start()
    port = int(os.environ.get("PORT", 10000))
    log.info("Starting Flask on 0.0.0.0:%d", port)
    web_app.run(host="0.0.0.0", port=port)
