"""Telegram-бот: фото товара → белый фон + листинг для eBay UK по кнопке (aiogram 3.x)."""

from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import Awaitable, Callable
from html import escape
from typing import Any
from urllib.parse import quote_plus

from aiogram import BaseMiddleware, Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.filters import Command, CommandStart
from aiogram.filters.callback_data import CallbackData
from aiogram.types import (
    BotCommand,
    BufferedInputFile,
    CallbackQuery,
    ErrorEvent,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    LinkPreviewOptions,
    Message,
    ReplyKeyboardMarkup,
    TelegramObject,
    User,
)
from aiogram.utils.chat_action import ChatActionSender
from pydantic import ValidationError

from config import Settings, get_settings
from services import (
    AIAnalysisError,
    AIAnalyzer,
    ImageProcessingError,
    ImageProcessor,
    ListingResult,
    PriceRange,
    RussianListing,
    SessionStore,
    UserStore,
)

logger = logging.getLogger("ebay_bot")

TELEGRAM_DOWNLOAD_LIMIT = 20 * 1024 * 1024  # Bot API не отдаёт файлы больше 20 МБ
TELEGRAM_MESSAGE_LIMIT = 4096
SAFE_CHUNK = 3500
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".bmp", ".tif", ".tiff"}
ACCESS_REQUEST_COOLDOWN = 6 * 60 * 60  # повторный запрос доступа не чаще раза в 6 часов
MAX_NOTE_LENGTH = 1000

BTN_DESCRIBE = "Описание товара Eng UK"
BTN_DESCRIBE_OLD = "📝 Описание товара"  # старая кнопка, может остаться на клавиатуре до обновления
BTN_NEW_ITEM = "Новый товар"
BTN_USERS = "👥 Пользователи"
BTN_RUSSIAN = "Описание товара на русском"

HELP_TEXT = (
    "👋 <b>Как пользоваться</b>\n\n"
    "1️⃣ Отправьте фото товара: одно или несколько (до {max_photos}), можно альбомом. "
    "На каждое фото я пришлю версию на белом фоне.\n"
    "2️⃣ Детали (размер, состав, дефекты, бренд) напишите в подписи к фото "
    "или отдельным сообщением.\n"
    "3️⃣ Нажмите <b>«{describe}»</b> — заголовок, описание, item specifics и цену для eBay UK "
    "на английском, или <b>«{russian}»</b> — описание на русском и ссылки для поиска товара "
    "в Google. Можно нажать обе кнопки сразу: описания делаются параллельно.\n\n"
    "После описания просто присылайте фото следующего товара. "
    "Кнопка <b>«{new_item}»</b> начинает товар заново без описания."
)

router = Router(name="main")


class AccessCB(CallbackData, prefix="acc"):
    action: str  # allow | deny | revoke
    user_id: int


# --------------------------------------------------------------------------- keyboards
def main_keyboard(is_admin: bool) -> ReplyKeyboardMarkup:
    rows = [
        [KeyboardButton(text=BTN_DESCRIBE), KeyboardButton(text=BTN_RUSSIAN)],
        [KeyboardButton(text=BTN_NEW_ITEM)],
    ]
    if is_admin:
        rows[1].append(KeyboardButton(text=BTN_USERS))
    return ReplyKeyboardMarkup(
        keyboard=rows,
        resize_keyboard=True,
        is_persistent=True,
        input_field_placeholder="Отправьте фото товара…",
    )


def access_request_keyboard(user_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="✅ Разрешить",
                    callback_data=AccessCB(action="allow", user_id=user_id).pack(),
                ),
                InlineKeyboardButton(
                    text="❌ Отклонить",
                    callback_data=AccessCB(action="deny", user_id=user_id).pack(),
                ),
            ]
        ]
    )


def help_text(max_photos: int) -> str:
    return HELP_TEXT.format(
        max_photos=max_photos, describe=BTN_DESCRIBE, russian=BTN_RUSSIAN, new_item=BTN_NEW_ITEM
    )


def _user_label(name: str, username: str | None) -> str:
    return f"{escape(name)} (@{escape(username)})" if username else escape(name)


# --------------------------------------------------------------------------- access
class AccessMiddleware(BaseMiddleware):
    """Пропускает владельцев и пользователей, которым владелец нажал «Разрешить».

    Незнакомому пользователю отвечает, что запрос отправлен, а владельцам присылает
    уведомление с кнопками «Разрешить» / «Отклонить».
    """

    def __init__(self, store: UserStore) -> None:
        self.store = store

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        user: User | None = data.get("event_from_user")
        if user is None:
            return None
        if self.store.is_allowed(user.id):
            return await handler(event, data)

        if isinstance(event, CallbackQuery):
            await event.answer("⛔ Нет доступа", show_alert=True)
        elif isinstance(event, Message) and event.chat.type == "private":
            await self._request_access(event, user, data["bot"])
        return None

    async def _request_access(self, message: Message, user: User, bot: Bot) -> None:
        age = self.store.last_request_age(user.id)
        if age is not None and age < ACCESS_REQUEST_COOLDOWN:
            await message.answer("⏳ Запрос на доступ уже отправлен владельцу. Дождитесь ответа.")
            return
        self.store.register_request(user.id, user.full_name, user.username)
        logger.info("Запрос доступа от %s (%s)", user.id, user.full_name)

        notice = (
            "🔔 <b>Запрос доступа к боту</b>\n\n"
            f"👤 {_user_label(user.full_name, user.username)}\n"
            f"🆔 <code>{user.id}</code>"
        )
        delivered = False
        for admin_id in self.store.admin_ids:
            try:
                await bot.send_message(
                    admin_id, notice, reply_markup=access_request_keyboard(user.id)
                )
                delivered = True
            except TelegramAPIError as exc:
                logger.warning("Не удалось уведомить владельца %s: %s", admin_id, exc)

        if delivered:
            await message.answer(
                "🔐 Это закрытый бот. Я отправил владельцу запрос на доступ — "
                "как только он подтвердит, пришлю уведомление.\n"
                f"Ваш Telegram ID: <code>{user.id}</code>"
            )
        else:
            self.store.cancel_request(user.id)
            await message.answer(
                f"⛔ Доступ запрещён. Ваш Telegram ID: <code>{user.id}</code>\n"
                "Передайте его владельцу бота."
            )


class KeyboardMiddleware(BaseMiddleware):
    """Передаёт в хендлеры готовую клавиатуру `kb` для текущего пользователя."""

    def __init__(self, store: UserStore) -> None:
        self.store = store

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        user: User | None = data.get("event_from_user")
        data["kb"] = main_keyboard(user is not None and self.store.is_admin(user.id))
        return await handler(event, data)


async def _resolve_name(bot: Bot, user_id: int) -> tuple[str, str | None]:
    try:
        chat = await bot.get_chat(user_id)
        name = " ".join(p for p in (chat.first_name, chat.last_name) if p) or f"ID {user_id}"
        return name, chat.username
    except TelegramAPIError:
        return f"ID {user_id}", None


def users_view(store: UserStore) -> tuple[str, InlineKeyboardMarkup | None]:
    users = store.users()
    owners = ", ".join(f"<code>{uid}</code>" for uid in sorted(store.admin_ids))
    if not users:
        return (
            f"👥 <b>Пользователи</b>\n\nВладельцы: {owners}\n\n"
            "Других пользователей пока нет. Когда кто-то напишет боту, "
            "вам придёт запрос с кнопкой «✅ Разрешить».",
            None,
        )
    lines = [
        f"{i}. {_user_label(u.name, u.username)} — <code>{u.user_id}</code>"
        for i, u in enumerate(users, 1)
    ]
    text = (
        f"👥 <b>Пользователи с доступом ({len(users)})</b>\n\n"
        + "\n".join(lines)
        + f"\n\nВладельцы: {owners}\n\nЧтобы закрыть доступ, нажмите кнопку ниже."
    )
    buttons = [
        [
            InlineKeyboardButton(
                text=f"❌ Убрать {u.name[:30]}",
                callback_data=AccessCB(action="revoke", user_id=u.user_id).pack(),
            )
        ]
        for u in users
    ]
    return text, InlineKeyboardMarkup(inline_keyboard=buttons)


# --------------------------------------------------------------------------- formatting
def _split_text(text: str, limit: int) -> list[str]:
    """Режет текст по строкам на куски не длиннее limit символов."""
    chunks: list[str] = []
    current = ""
    for line in text.split("\n"):
        while len(line) > limit:  # аномально длинная строка
            if current:
                chunks.append(current)
                current = ""
            chunks.append(line[:limit])
            line = line[limit:]
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) > limit:
            chunks.append(current)
            current = line
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def _format_price(price: PriceRange, label: str = "Рекомендуемая цена") -> str:
    if price.min is not None and price.max is not None and price.min != price.max:
        value = f"£{price.min:,.0f} – £{price.max:,.0f}"
    elif price.min is not None or price.max is not None:
        value = f"£{(price.min if price.min is not None else price.max):,.0f}"
    else:
        value = "не определена"
    text = f"💷 <b>{label}:</b> {value}"
    if price.note:
        text += f"\n<i>{escape(price.note)}</i>"
    return text


def build_listing_messages(result: ListingResult) -> list[str]:
    """Формирует HTML-сообщение(я) с листингом с учётом лимита Telegram 4096 символов."""
    category = {"clothing": "👗 Одежда", "bag": "👜 Сумка", "accessory": "🧣 Аксессуар"}[
        result.item_category
    ]
    title_part = (
        f"{category}\n\n"
        f"🏷 <b>Title</b> ({len(result.title)}/80):\n<code>{escape(result.title)}</code>"
    )
    desc_part = f"📝 <b>Description:</b>\n<pre>{escape(result.description)}</pre>"

    specifics_lines = [
        f"• <b>{escape(k)}:</b> {escape(v)}" for k, v in result.item_specifics.items()
    ]
    specifics_part = "📋 <b>Item specifics:</b>\n" + (
        "\n".join(specifics_lines) if specifics_lines else "—"
    )
    tail_part = f"{specifics_part}\n\n{_format_price(result.suggested_price_gbp)}"

    combined = f"{title_part}\n\n{desc_part}\n\n{tail_part}"
    if len(combined) <= TELEGRAM_MESSAGE_LIMIT:
        return [combined]

    # Длинный листинг: разбиваем, не ломая HTML-сущности (режем исходный текст, потом экранируем)
    messages = [title_part]
    desc_chunks = _split_text(result.description, SAFE_CHUNK)
    for i, chunk in enumerate(desc_chunks):
        header = "📝 <b>Description:</b>" if i == 0 else f"📝 <b>Description (часть {i + 1}):</b>"
        messages.append(f"{header}\n<pre>{escape(chunk)}</pre>")
    messages.extend(_split_text(tail_part, SAFE_CHUNK))
    return messages


def _google_url(query: str, images: bool = False) -> str:
    url = f"https://www.google.com/search?q={quote_plus(query)}&hl=ru"
    return url + "&udm=2" if images else url


def build_russian_messages(ru: RussianListing) -> list[str]:
    """Русское название, описание, цена и ссылки для поиска в Google (открываются в Chrome)."""
    category = {"clothing": "👗 Одежда", "bag": "👜 Сумка", "accessory": "🧣 Аксессуар"}[
        ru.item_category
    ]
    title_part = f"🇷🇺 {category}\n\n🏷 <b>Название:</b>\n<code>{escape(ru.title)}</code>"
    desc_part = f"📝 <b>Описание:</b>\n<pre>{escape(ru.description)}</pre>"

    queries = ru.search_queries or [ru.title]
    lines = [
        f'• <a href="{escape(_google_url(q))}">{escape(q)}</a>'
        f' · <a href="{escape(_google_url(q, images=True))}">картинки</a>'
        for q in queries
    ]
    search_part = (
        "🔎 <b>Найти в Google</b> (нажмите — откроется в браузере):\n"
        + "\n".join(lines)
        + "\n\n<i>Запросы для копирования:</i>\n"
        + "\n".join(f"<code>{escape(q)}</code>" for q in queries)
        + "\n\n"
        + _format_price(ru.suggested_price_gbp, "Цена на eBay UK")
    )

    combined = f"{title_part}\n\n{desc_part}\n\n{search_part}"
    if len(combined) <= TELEGRAM_MESSAGE_LIMIT:
        return [combined]
    messages = [title_part]
    for chunk in _split_text(ru.description, SAFE_CHUNK):
        messages.append(f"📝 <b>Описание:</b>\n<pre>{escape(chunk)}</pre>")
    messages.append(search_part)
    return messages


def _user_error(exc: BaseException) -> str:
    if isinstance(exc, (ImageProcessingError, AIAnalysisError)):
        return str(exc)
    if isinstance(exc, ValidationError):
        return "нейросеть вернула данные в неожиданном формате. Попробуйте ещё раз."
    return "внутренняя ошибка при обработке. Подробности в логах бота."


def _log_failure(stage: str, exc: BaseException) -> None:
    if isinstance(exc, (ImageProcessingError, AIAnalysisError)):
        logger.warning("%s: %s", stage, exc)
    else:
        logger.error("%s: непредвиденная ошибка", stage, exc_info=exc)


async def _safe_delete(message: Message) -> None:
    try:
        await message.delete()
    except TelegramAPIError:
        pass


# --------------------------------------------------------------------------- photos
async def _download(bot: Bot, file_id: str, file_size: int | None) -> bytes:
    too_big = "Файл больше 20 МБ — Telegram не позволяет боту его скачать."
    if file_size and file_size > TELEGRAM_DOWNLOAD_LIMIT:
        raise ImageProcessingError(too_big)
    try:
        buffer = await bot.download(file_id)
    except TelegramBadRequest as exc:
        if "too big" in str(exc).lower():
            raise ImageProcessingError(too_big) from exc
        raise
    if buffer is None:
        raise ImageProcessingError("Не удалось скачать файл из Telegram.")
    return buffer.getvalue()


async def add_photo(
    message: Message,
    bot: Bot,
    file_id: str,
    file_size: int | None,
    image_processor: ImageProcessor,
    sessions: SessionStore,
    job_semaphore: asyncio.Semaphore,
    kb: ReplyKeyboardMarkup,
) -> None:
    """Добавляет фото к текущему товару: делает белый фон и сохраняет копию для описания."""
    assert message.from_user is not None
    session = sessions.get(message.from_user.id)
    if session.described and not session.busy:
        # Первое фото следующего товара. Заметки, написанные после описания, переходят к нему.
        late_notes = session.late_notes
        session = sessions.reset(message.from_user.id)
        session.notes.extend(late_notes)

    if session.busy:
        await message.answer(
            "⏳ Сейчас составляю описание текущего товара. "
            "Дождитесь его и присылайте фото следующего товара.",
            reply_markup=kb,
        )
        return
    if session.accepted >= sessions.max_photos:
        await message.answer(
            f"⚠️ У товара уже {sessions.max_photos} фото — это максимум. "
            f"Нажмите «{BTN_DESCRIBE}», «{BTN_RUSSIAN}» или «{BTN_NEW_ITEM}».",
            reply_markup=kb,
        )
        return

    session.accepted += 1
    number = session.accepted
    session.touch()
    caption = (message.caption or "").strip()
    if caption:
        session.notes.append(caption[:MAX_NOTE_LENGTH])

    status = await message.answer(f"⏳ Обрабатываю фото {number} на белый фон…")
    stored = False
    try:
        async with ChatActionSender.upload_document(bot=bot, chat_id=message.chat.id):
            raw = await _download(bot, file_id, file_size)

            async def make_white_bg() -> bytes:
                async with job_semaphore:
                    return await asyncio.to_thread(image_processor.to_white_background, raw)

            # Для описания сохраняем ИСХОДНОЕ фото (с фоном): фактура и детали видны лучше
            ai_res, photo_res = await asyncio.gather(
                asyncio.to_thread(image_processor.prepare_for_ai, raw),
                make_white_bg(),
                return_exceptions=True,
            )

        if isinstance(ai_res, bytes):
            session.images.append(ai_res)
            stored = True

        # Файл вообще не картинка — обе задачи упали с одной ошибкой: сообщаем один раз
        if isinstance(ai_res, ImageProcessingError) and isinstance(
            photo_res, ImageProcessingError
        ):
            await message.answer(f"⚠️ {escape(str(photo_res))}")
            return

        if isinstance(photo_res, bytes):
            caption_text = f"Готовое фото для публикации · фото {number}"
            if number == 1:
                caption_text += (
                    "\n\nДобавьте ещё фото этого товара или нажмите кнопку описания."
                )
            await message.answer_document(
                BufferedInputFile(photo_res, filename=f"ebay_photo_{number}.jpg"),
                caption=caption_text,
                reply_markup=kb,
            )
        else:
            _log_failure("Удаление фона", photo_res)
            note = " (для описания оно всё равно учтено)" if stored else ""
            await message.answer(
                f"⚠️ Фото {number}: {escape(_user_error(photo_res))}{note}", reply_markup=kb
            )
    except ImageProcessingError as exc:  # ошибка скачивания
        await message.answer(f"⚠️ {escape(str(exc))}")
    finally:
        if not stored:
            session.accepted = max(0, session.accepted - 1)
        await _safe_delete(status)


# --------------------------------------------------------------------------- handlers: user
@router.message(CommandStart())
@router.message(Command("help"))
async def cmd_start(message: Message, sessions: SessionStore, kb: ReplyKeyboardMarkup) -> None:
    await message.answer(help_text(sessions.max_photos), reply_markup=kb)


async def _describe(
    message: Message,
    bot: Bot,
    analyzer: AIAnalyzer,
    sessions: SessionStore,
    kb: ReplyKeyboardMarkup,
    lang: str,
) -> None:
    """Описание текущего товара: lang="en" — листинг eBay UK, lang="ru" — на русском.

    Фото после описания не удаляются, поэтому можно получить и второе описание.
    Новый товар начинается со следующего фото.
    """
    assert message.from_user is not None
    session = sessions.get(message.from_user.id)
    button = BTN_DESCRIBE if lang == "en" else BTN_RUSSIAN

    if lang in session.running:
        await message.answer("⏳ Уже составляю это описание, подождите…", reply_markup=kb)
        return
    if session.pending:
        await message.answer(
            f"⏳ Ещё обрабатываю фото ({session.pending} шт.). "
            "Нажмите кнопку ещё раз через несколько секунд.",
            reply_markup=kb,
        )
        return
    if not session.images:
        await message.answer(
            "📸 Сначала отправьте фото товара (можно несколько), затем нажмите "
            f"«{BTN_DESCRIBE}» или «{BTN_RUSSIAN}».",
            reply_markup=kb,
        )
        return

    session.running.add(lang)
    images = list(session.images)
    notes = "\n".join(session.notes)
    what = "для eBay UK" if lang == "en" else "на русском"
    status = await message.answer(f"⏳ Составляю описание {what} по {len(images)} фото…")
    try:
        async with ChatActionSender.typing(bot=bot, chat_id=message.chat.id):
            if lang == "en":
                parts = build_listing_messages(await analyzer.analyze(images, notes))
            else:
                parts = build_russian_messages(await analyzer.analyze_ru(images, notes))
    except Exception as exc:  # noqa: BLE001 — пользователю нужен понятный ответ при любой ошибке
        _log_failure(f"Анализ Gemini ({lang})", exc)
        await message.answer(
            f"⚠️ Описание {what}: {escape(_user_error(exc))}\n\n"
            f"Фото товара сохранены — нажмите «{button}» ещё раз.",
            reply_markup=kb,
        )
        return
    finally:
        session.running.discard(lang)
        await _safe_delete(status)

    session.described = True
    session.late_notes.clear()  # заметки учтены в этом описании
    session.touch()
    for i, text in enumerate(parts):
        last = i == len(parts) - 1
        await message.answer(
            text,
            reply_markup=kb if last else None,
            link_preview_options=LinkPreviewOptions(is_disabled=True),
        )


@router.message(F.text.in_({BTN_DESCRIBE, BTN_DESCRIBE_OLD}))
@router.message(Command("describe"))
async def on_describe(
    message: Message, bot: Bot, analyzer: AIAnalyzer, sessions: SessionStore, kb: ReplyKeyboardMarkup
) -> None:
    await _describe(message, bot, analyzer, sessions, kb, lang="en")


@router.message(F.text == BTN_RUSSIAN)
@router.message(Command("russian"))
async def on_describe_ru(
    message: Message, bot: Bot, analyzer: AIAnalyzer, sessions: SessionStore, kb: ReplyKeyboardMarkup
) -> None:
    await _describe(message, bot, analyzer, sessions, kb, lang="ru")


@router.message(F.text == BTN_NEW_ITEM)
@router.message(Command("new"))
async def on_new_item(message: Message, sessions: SessionStore, kb: ReplyKeyboardMarkup) -> None:
    assert message.from_user is not None
    session = sessions.get(message.from_user.id)
    if session.busy:
        await message.answer("⏳ Дождитесь окончания описания текущего товара.", reply_markup=kb)
        return
    dropped = len(session.images)
    sessions.reset(message.from_user.id)
    text = "Начинаем новый товар."
    if dropped:
        text += f" Фото предыдущего ({dropped} шт.) удалены."
    await message.answer(text + " Присылайте фото.", reply_markup=kb)


@router.message(F.photo)
async def on_photo(
    message: Message,
    bot: Bot,
    image_processor: ImageProcessor,
    sessions: SessionStore,
    job_semaphore: asyncio.Semaphore,
    kb: ReplyKeyboardMarkup,
) -> None:
    photo = message.photo[-1]  # самое большое разрешение
    await add_photo(
        message, bot, photo.file_id, photo.file_size, image_processor, sessions, job_semaphore, kb
    )


@router.message(F.document)
async def on_document(
    message: Message,
    bot: Bot,
    image_processor: ImageProcessor,
    sessions: SessionStore,
    job_semaphore: asyncio.Semaphore,
    kb: ReplyKeyboardMarkup,
) -> None:
    doc = message.document
    assert doc is not None
    mime = (doc.mime_type or "").lower()
    name = (doc.file_name or "").lower()
    ext = name[name.rfind(".") :] if "." in name else ""
    if not (mime.startswith("image/") or ext in IMAGE_EXTENSIONS):
        await message.answer(
            "⚠️ Это не изображение. Пришлите фото товара в формате JPG, PNG, WEBP или HEIC.",
            reply_markup=kb,
        )
        return
    await add_photo(
        message, bot, doc.file_id, doc.file_size, image_processor, sessions, job_semaphore, kb
    )


@router.message(F.video | F.animation | F.video_note | F.sticker | F.voice | F.audio)
async def on_unsupported_media(message: Message, kb: ReplyKeyboardMarkup) -> None:
    await message.answer("⚠️ Этот тип файла не поддерживается. Пришлите фото товара 📸", reply_markup=kb)


# --------------------------------------------------------------------------- handlers: admin
@router.message(F.text == BTN_USERS)
@router.message(Command("users"))
async def on_users(message: Message, user_store: UserStore) -> None:
    assert message.from_user is not None
    if not user_store.is_admin(message.from_user.id):
        await message.answer("⛔ Эта функция доступна только владельцу бота.")
        return
    text, markup = users_view(user_store)
    await message.answer(text, reply_markup=markup)


@router.callback_query(AccessCB.filter())
async def on_access_action(
    query: CallbackQuery,
    callback_data: AccessCB,
    bot: Bot,
    user_store: UserStore,
    sessions: SessionStore,
) -> None:
    if not user_store.is_admin(query.from_user.id):
        await query.answer("⛔ Только для владельца бота", show_alert=True)
        return

    target_id = callback_data.user_id
    panel = query.message if isinstance(query.message, Message) else None

    if callback_data.action == "allow":
        if user_store.is_allowed(target_id):
            await query.answer("У пользователя уже есть доступ")
        else:
            name, username = user_store.requested_name(target_id) or await _resolve_name(
                bot, target_id
            )
            await user_store.add(target_id, name, username)
            logger.info("Доступ выдан: %s (%s)", target_id, name)
            await query.answer("✅ Доступ выдан")
            try:
                await bot.send_message(
                    target_id,
                    "✅ Владелец открыл вам доступ к боту!\n\n" + help_text(sessions.max_photos),
                    reply_markup=main_keyboard(user_store.is_admin(target_id)),
                )
            except TelegramAPIError as exc:
                logger.warning("Не удалось уведомить пользователя %s: %s", target_id, exc)
        if panel is not None:
            record = user_store.get(target_id)
            label = _user_label(record.name, record.username) if record else str(target_id)
            await panel.edit_text(f"✅ Доступ выдан: {label}\n🆔 <code>{target_id}</code>")

    elif callback_data.action == "deny":
        await query.answer("Запрос отклонён")
        if panel is not None:
            await panel.edit_text(
                f"❌ Запрос отклонён\n🆔 <code>{target_id}</code>\n\n"
                "Пользователь сможет запросить доступ снова через 6 часов."
            )
        try:
            await bot.send_message(target_id, "❌ Владелец бота отклонил запрос на доступ.")
        except TelegramAPIError:
            pass

    elif callback_data.action == "revoke":
        if user_store.is_admin(target_id):
            await query.answer("Владельца нельзя удалить — он задан в .env", show_alert=True)
            return
        record = await user_store.remove(target_id)
        sessions.reset(target_id)
        logger.info("Доступ закрыт: %s", target_id)
        await query.answer("Доступ закрыт" if record else "Пользователь уже удалён")
        if panel is not None:
            text, markup = users_view(user_store)
            await panel.edit_text(text, reply_markup=markup)
    else:
        await query.answer()


# --------------------------------------------------------------------------- handlers: fallback
@router.message(F.text.startswith("/"))
async def on_unknown_command(
    message: Message, sessions: SessionStore, kb: ReplyKeyboardMarkup
) -> None:
    await message.answer(help_text(sessions.max_photos), reply_markup=kb)


@router.message(F.text)
async def on_note(message: Message, sessions: SessionStore, kb: ReplyKeyboardMarkup) -> None:
    """Обычный текст — заметка к текущему товару (размер, состав, дефекты, бренд)."""
    assert message.from_user is not None and message.text is not None
    session = sessions.get(message.from_user.id)
    if session.busy:
        await message.answer(
            "⏳ Сейчас составляю описание. Заметку отправьте после него.", reply_markup=kb
        )
        return
    note = message.text.strip()[:MAX_NOTE_LENGTH]
    session.notes.append(note)
    session.touch()
    if session.described:
        session.late_notes.append(note)
        text = (
            "📝 Заметка сохранена. Если она к этому товару — нажмите кнопку описания ещё раз. "
            "Если к следующему — присылайте его фото, заметка перейдёт к нему."
        )
    elif session.images:
        text = (
            f"📝 Заметка добавлена к товару ({len(session.images)} фото). "
            "Когда все фото загружены — нажмите кнопку описания."
        )
    else:
        text = "📝 Заметка добавлена к следующему товару. Присылайте фото."
    await message.answer(
        text,
        reply_markup=kb,
    )


@router.message()
async def on_other(message: Message, kb: ReplyKeyboardMarkup) -> None:
    await message.answer("📸 Пришлите фото товара.", reply_markup=kb)


@router.errors()
async def on_error(event: ErrorEvent) -> bool:
    logger.error("Необработанная ошибка: %s", event.exception, exc_info=event.exception)
    try:
        if event.update.message is not None:
            await event.update.message.answer("❌ Произошла непредвиденная ошибка. Попробуйте ещё раз.")
        elif event.update.callback_query is not None:
            await event.update.callback_query.answer("❌ Ошибка, попробуйте ещё раз", show_alert=True)
    except TelegramAPIError:
        pass
    return True


# --------------------------------------------------------------------------- entrypoint
def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stdout,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("aiogram.event").setLevel(logging.INFO)


async def main() -> None:
    try:
        settings: Settings = get_settings()
    except ValidationError as exc:
        print(f"Ошибка конфигурации (.env):\n{exc}", file=sys.stderr)
        sys.exit(1)

    setup_logging(settings.log_level)

    image_processor = ImageProcessor(
        model_name=settings.rembg_model,
        padding=settings.image_padding,
        min_side=settings.output_min_side,
        max_side=settings.output_max_side,
    )
    analyzer = AIAnalyzer(
        api_key=settings.gemini_api_key.get_secret_value(),
        model=settings.gemini_model,
        timeout=settings.gemini_timeout_seconds,
        max_retries=settings.gemini_max_retries,
        fallback_models=settings.gemini_fallback_models,
        media_resolution=settings.gemini_media_resolution,
    )
    user_store = UserStore(settings.users_file, settings.allowed_user_ids)
    sessions = SessionStore(max_photos=settings.max_photos_per_item)

    bot = Bot(
        token=settings.bot_token.get_secret_value(),
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dp = Dispatcher(
        image_processor=image_processor,
        analyzer=analyzer,
        job_semaphore=asyncio.Semaphore(settings.max_concurrent_jobs),
        user_store=user_store,
        sessions=sessions,
    )
    access = AccessMiddleware(user_store)
    dp.message.outer_middleware(access)
    dp.callback_query.outer_middleware(access)
    keyboard_mw = KeyboardMiddleware(user_store)
    dp.message.middleware(keyboard_mw)
    dp.callback_query.middleware(keyboard_mw)
    dp.include_router(router)

    logger.info("Прогрев модели rembg (при первом запуске она скачивается, ~170 МБ)...")
    await asyncio.to_thread(image_processor.warmup)

    await bot.set_my_commands(
        [
            BotCommand(command="start", description="Показать кнопки и инструкцию"),
            BotCommand(command="describe", description="Описание товара Eng UK"),
            BotCommand(command="russian", description="Описание товара на русском"),
            BotCommand(command="new", description="Начать новый товар"),
            BotCommand(command="users", description="Пользователи (для владельца)"),
        ]
    )
    me = await bot.get_me()
    logger.info(
        "Бот @%s запущен. Модели Gemini: %s. Владельцы: %s. Пользователей с доступом: %d",
        me.username,
        " → ".join(analyzer.models),
        ", ".join(map(str, sorted(settings.allowed_user_ids))),
        len(user_store.users()),
    )
    try:
        await bot.delete_webhook(drop_pending_updates=True)
        await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())
    finally:
        await analyzer.close()
        await bot.session.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        logger.info("Бот остановлен")
