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
ADMIN_ID = 989062605  # Твой ID для уведомлений
if not BOT_TOKEN:
    raise SystemExit("BOT_TOKEN не задан")

DISCLAIMER = "(фото не сохраняются)"
bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()


@dp.message(CommandStart())
async def on_start(message: Message) -> None:
    await message.answer("Пришли фото — посчитаю индекс грязнульности.\n\n" + DISCLAIMER)
    # Уведомление админу
    try:
        await bot.send_message(ADMIN_ID, str(message.from_user.id))
    except Exception:
        log.exception("Не удалось отправить уведомление админу")


async def _process_photo(message: Message, data: bytes) -> None:
    status_msg = await message.reply("🔍 Анализирую фото...")
    
    try:
        # Шаг 1: Анализ
        await status_msg.edit_text("🧠 Считаю индекс грязнульности...")
        result = analyze(data)
        
        # Шаг 2: Формирование ответа
        await status_msg.edit_text("Формирую ответ...")
        
        def g(key, default=0.0): return result.get(key, default)
        
        text = (
            f"Индекс грязнульности: <b>{g('score')}/100</b>\n\n"
            f"Кожа: {g('skin_score') * 100:.1f}%\n"
            f"Одежда: {g('outfit_score') * 100:.1f}%\n"
            f"Макияж: {g('makeup_score') * 100:.1f}%\n"
            f"Палитра: {g('palette_score') * 100:.1f}%\n"
            f"Тёмное: {g('dark_score') * 100:.1f}%\n"
            f"Лицо: {'найдено' if g('face_found', False) else 'не найдено'}\n\n"
            + DISCLAIMER
        )
        await status_msg.delete()
        await message.reply(text, parse_mode="HTML")

        # Шаг 3: Визуализация
        await message.reply("🖼 Генерирую визуализацию...")
        try:
            debug_png = render_debug(data)
            await message.reply_photo(
                BufferedInputFile(debug_png, filename="mask.png"),
                caption="Красным — кожа, зелёным — лицо, сетка 8×8.",
            )
        except Exception:
            log.exception("render_debug упал")
            await message.reply("Не удалось создать визуализацию.")
            
    except ValueError as e:
        await status_msg.delete()
        await message.reply(f"Не смог обработать фото: {e}")
    except Exception:
        log.exception("Критическая ошибка")
        await status_msg.delete()
        await message.reply("Ошибка при обработке. Попробуй другое фото.")


@dp.message(F.photo)
async def on_photo(message: Message) -> None:
    try:
        photo = message.photo[-1]
        file = await bot.get_file(photo.file_id)
        buf = await bot.download_file(file.file_path)
        await _process_photo(message, buf.read())
    except Exception:
        log.exception("on_photo упал")
        await message.reply("Не смог скачать фото.")


@dp.message(F.document)
async def on_document(message: Message) -> None:
    try:
        doc = message.document
        if not doc.mime_type or not doc.mime_type.startswith("image/"):
            await message.reply("Пришли изображение (jpg/png).")
            return
        file = await bot.get_file(doc.file_id)
        buf = await bot.download_file(file.file_path)
        await _process_photo(message, buf.read())
    except Exception:
        log.exception("on_document упал")
        await message.reply("Не смог обработать файл.")


async def start_bot() -> None:
    log.info("Starting Telegram polling...")
    await dp.start_polling(bot, handle_signals=False)


web_app = Flask(__name__)

@web_app.route("/")
@web_app.route("/health")
@web_app.route("/healthz")
def health():
    return "Bot is running", 200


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
