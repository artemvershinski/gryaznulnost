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

DISCLAIMER = (
    "(фото не сохраняются)"
)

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

    text = (
             text = (
         f"Индекс грязнульности: <b>{result['score']}/100</b>\n"
         f"Кожа на человеке: {result['skin_ratio_person'] * 100:.1f}%\n"
        f"Кожа глобально: {result['global_skin'] * 100:.1f}%\n"
         f"Текстурный штраф: {result['texture_penalty']:.2f}\n"
        f"Покрытие силуэта: {result['person_coverage'] * 100:.1f}%\n"
        f"Silhouette coverage: {result['person_coverage'] * 100:.1f}%\n\n"
         f"Сетка 3×3 (кожа/человек, %):\n"
    )
    await message.reply(text, parse_mode="HTML")

    try:
        debug_png = render_debug(data)
        await message.reply_photo(
            BufferedInputFile(debug_png, filename="mask.png"),
            caption="Зелёным — силуэт, красным — кожа на человеке, сетка 3×3.",
        )
    except Exception:
        log.exception("debug render failed")


@dp.message(F.photo)
async def on_photo(message: Message) -> None:
    photo = message.photo[-1]
    file = await bot.get_file(photo.file_id)
    buf = await bot.download_file(file.file_path)
    await _process_photo(message, buf.read())


@dp.message(F.document)
async def on_document(message: Message) -> None:
    doc = message.document
    if not doc.mime_type or not doc.mime_type.startswith("image/"):
        await message.reply("Пришли изображение (jpg/png) или фото.")
        return
    file = await bot.get_file(doc.file_id)
    buf = await bot.download_file(file.file_path)
    await _process_photo(message, buf.read())


async def start_bot() -> None:
    log.info("Starting Telegram polling...")
    # handle_signals=False обязателен: polling крутится в фоновом потоке,
    # а add_signal_handler работает только в главном потоке интерпретатора.
    await dp.start_polling(bot, handle_signals=False)


# ---------- Flask (health check для Render + UptimeRobot) ----------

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
