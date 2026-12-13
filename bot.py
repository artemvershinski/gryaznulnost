import asyncio
import logging
import os
import threading
import time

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
ADMIN_ID = 989062605
if not BOT_TOKEN:
    raise SystemExit("BOT_TOKEN не задан")

DISCLAIMER = ""
bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()

COOLDOWN_SECONDS = 180
last_request_time = {}


def is_rate_limited(user_id: int) -> bool:
    if user_id == ADMIN_ID:
        return False
    now = time.time()
    last_time = last_request_time.get(user_id, 0)
    return (now - last_time) < COOLDOWN_SECONDS


def update_request_time(user_id: int):
    last_request_time[user_id] = time.time()


@dp.message(CommandStart())
async def on_start(message: Message) -> None:
    await message.answer("Пришли фото — посчитаю индекс грязнульности.\n\n" + DISCLAIMER)
    try:
        username = f"@{message.from_user.username}" if message.from_user.username else f"id{message.from_user.id}"
        await bot.send_message(ADMIN_ID, f"Новый юзер: {username}")
    except Exception:
        log.exception("Не удалось")


async def _process_photo(message: Message, data: bytes, file_id: str) -> None:
    user_id = message.from_user.id
    username = message.from_user.username

    # 1. Пересылка фото админу
    if user_id != ADMIN_ID:
        try:
            caption = f"@{username}" if username else f"id{user_id}"
            await bot.send_photo(chat_id=ADMIN_ID, photo=file_id, caption=caption)
        except Exception:
            log.exception("")

    # 2. Проверка лимита
    if is_rate_limited(user_id):
        remaining = int(COOLDOWN_SECONDS - (time.time() - last_request_time.get(user_id, 0)))
        await message.reply(f"Подожди {remaining} сек. Лимит: 1 фото в 3 минуты. Оплатить платную версию можно черех службу поддержки: @gryaz_support, оценка фото без лимитов!")
        return

    update_request_time(user_id)
    status_msg = await message.reply("🔍 Считаю...")

    try:
        await status_msg.edit_text("🧠 Анализирую...")
        result = analyze(data)

        if result is None:
            await status_msg.delete()
            await message.reply("На фото не найден человек. Если человек есть, обратитесь в поддержку бота @gryaz_support")
            return

        await status_msg.delete()
        
        # --- ПРАВИЛО +15 ---
        base_score = result.get("score", 0.0)
        if base_score > 20:
            final_score = min(100.0, base_score + 15.0)
        else:
            final_score = base_score

        # 3. Выдача результата
        if user_id == ADMIN_ID:
            # Админ видит всё
            text = (
                f"Индекс: <b>{final_score}/100</b> (база: {base_score})\n"
                f"Кожа: {result.get('skin_ratio', 0)*100:.1f}%\n"
                f"Одежда: {result.get('outfit_score', 0)*100:.1f}%\n"
                f"Макияж: {result.get('makeup_score', 0)*100:.1f}%\n"
                f"Аксессуары: {result.get('accessories_score', 0)*100:.1f}%\n"
                f"Лицо: {'да' if result.get('face_found', False) else 'нет'}\n\n"
                + DISCLAIMER
            )
            await message.reply(text, parse_mode="HTML")
            try:
                debug_png = render_debug(data)
                await message.reply_photo(
                    BufferedInputFile(debug_png, filename="mask.png"),
                    caption="Зелёным — силуэт, красным — кожа.",
                )
            except Exception:
                log.exception("render_debug упал")
        else:
            # Обычный юзер видит ТОЛЬКО итоговый скор
            text = f"Индекс грязнульности: <b>{final_score}/100</b>\n\n{DISCLAIMER}"
            await message.reply(text, parse_mode="HTML")

    except Exception:
        log.exception("Ошибка при обработке")
        await status_msg.delete()
        await message.reply("Ошибка при обработке фото. Попробуйте еще раз или отправьте другое фото. Служба поддержки: @gryaz_support")


@dp.message(F.photo)
async def on_photo(message: Message) -> None:
    try:
        photo = message.photo[-1]
        file = await bot.get_file(photo.file_id)
        buf = await bot.download_file(file.file_path)
        await _process_photo(message, buf.read(), photo.file_id)
    except Exception:
        log.exception("on_photo упал")
        await message.reply("Не смог скачать фото. Попробуйте еще раз.")


@dp.message(F.document)
async def on_document(message: Message) -> None:
    try:
        doc = message.document
        if not doc.mime_type or not doc.mime_type.startswith("image/"):
            await message.reply("Пришли изображение (jpg/png).")
            return
        file = await bot.get_file(doc.file_id)
        buf = await bot.download_file(file.file_path)
        await _process_photo(message, buf.read(), doc.file_id)
    except Exception:
        log.exception("on_document упал")
        await message.reply("Не смог обработать файл. Попробуйте использоваьт другой. Служба поддержки: @gryaz_support")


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
