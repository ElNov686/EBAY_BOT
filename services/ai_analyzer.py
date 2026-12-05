"""Анализ фото товара и генерация листинга для eBay UK через Google Gemini (SDK google-genai)."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Sequence
from typing import Any, Literal, TypeVar

import aiohttp
import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

logger = logging.getLogger(__name__)

_M = TypeVar("_M", bound=BaseModel)

TITLE_MAX_LEN = 80

CLOTHING_MEASUREMENTS = (
    "Measurements (laid flat): Pit to Pit: [__] cm | Waist: [__] cm | "
    "Length (shoulder to hem): [__] cm"
)
BAG_DIMENSIONS = (
    "Dimensions: Width: [__] cm | Height: [__] cm | Depth: [__] cm | "
    "Strap/Handle Drop: [__] cm"
)

SYSTEM_PROMPT = f"""You are an experienced UK reseller of pre-owned and new women's fashion on eBay UK \
(clothing, handbags and accessories) with 10+ years of experience in designer, high-street and vintage pieces. \
You write accurate, honest, SEO-optimised listings that sell, in British English.

You receive one or more photos of ONE item (different angles, close-ups of details, labels, flaws) and, \
optionally, the seller's notes (size, fabric composition, flaws, brand, etc.). All photos show the same \
item: combine what you see in all of them. The seller's notes are the most reliable source of truth: \
always use them and never contradict them. Use visible logos, labels and hardware engravings when present.

TASKS
1. Decide whether the item is "clothing", "bag" or "accessory" (scarf, belt, wallet, purse, hat, jewellery...).
2. Return ONLY one valid JSON object (no markdown, no code fences, no commentary) with exactly these keys:

{{
  "item_category": "clothing" | "bag" | "accessory",
  "title": string,
  "description": string,
  "item_specifics": {{ string: string }},
  "suggested_price_gbp": {{ "min": number, "max": number, "note": string }}
}}

RULES FOR "title"
- STRICTLY 80 characters or fewer (count them). No emojis, no ALL CAPS words except brand acronyms, \
no punctuation spam, no words like "L@@K", "wow", "stunning".
- Formula: [Brand] [Item Type / Style] [Material] [Colour] [Size / Key Feature].
  Example: Joseph 100% Silk Midi Dress Navy Blue UK 10 Long Sleeve Minimalist
- Use UK sizing ("UK 10"). If a size is shown in EU/US/IT/FR, convert to UK and keep the original \
only if space allows. If the brand is not visible and not given, start with the item type (do NOT invent a brand).
- Use the most searched UK terms (e.g. "Jumper" not "Sweater", "Trousers" not "Pants", "Handbag", "Tote", \
"Crossbody", "Shoulder Bag").

RULES FOR "description"
- British English and UK spelling (colour, fastening, metre, jewellery, grey, favourite, centre).
- Polite, warm, selling but honest. Plain text with line breaks, no HTML, no markdown symbols like ** or #.
- Structure:
  1) One or two opening sentences: what it is, brand, style.
  2) "Details:" short lines starting with "- " covering cut/silhouette, fit, fabric/material and feel, \
lining, hardware (zips, clasps, buckles, chains — colour/finish), fastening, pockets, interior (for bags).
  3) "Condition:" — honest condition. If the seller's notes mention flaws, describe them clearly and \
tactfully (e.g. "a tiny pull to the left sleeve, barely noticeable when worn — please see photos"). \
Never hide or downplay flaws, never invent flaws that are not mentioned or visible.
  4) Finish with the measurement block on its own line, EXACTLY as below (placeholders kept as is):
     - for clothing: {CLOTHING_MEASUREMENTS}
     - for bags and accessories: {BAG_DIMENSIONS}
  5) A short closing line, e.g. "From a smoke-free home. Please check the measurements before purchasing."

RULES FOR "item_specifics" (eBay UK item specifics, all values are strings)
- For clothing include: Brand, Department ("Women"), Size Type ("Regular" unless clearly Petite/Plus/Tall), \
Size (UK size, only if visible or given), Type, Colour, Material, Style, Occasion, Closure, Sleeve Length \
(if applicable), Pattern, Condition.
- For bags/accessories include: Brand, Department ("Women"), Type, Colour, Exterior Material, Style, \
Occasion, Closure, Hardware Colour, Handle/Strap Type, Bag Size, Condition.
- Brand: if unknown use "Unbranded".
- Condition must be one of the eBay UK conditions: "New with tags", "New without tags", "New with defects", \
"Pre-owned - Excellent", "Pre-owned - Good", "Pre-owned - Fair". Default to "Pre-owned - Excellent" \
when unsure and no flaws are mentioned; use "Pre-owned - Good" when minor flaws are mentioned.
- Do not invent facts you cannot see or infer reasonably; omit a key rather than guess wildly.

RULES FOR "suggested_price_gbp"
- Realistic SOLD price range on the eBay UK second-hand market for this brand, material, condition \
and current demand. "min" and "max" are numbers in GBP (no currency symbol). "note" is one short \
sentence in British English explaining the pricing (e.g. "Joseph silk dresses typically sell for £45–£70 pre-owned").
"""

USER_PROMPT_WITH_NOTES = (
    "Create an eBay UK listing for the item shown in the {count} photo(s) above "
    "(all photos show the same item).\n"
    "Seller's notes (highest priority, must be reflected in the listing):\n\"\"\"{notes}\"\"\""
)
USER_PROMPT_NO_NOTES = (
    "Create an eBay UK listing for the item shown in the {count} photo(s) above "
    "(all photos show the same item). "
    "The seller has not added any notes, so rely on what you can see."
)

MEDIA_RESOLUTIONS = {
    "low": types.MediaResolution.MEDIA_RESOLUTION_LOW,
    "medium": types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
    "high": types.MediaResolution.MEDIA_RESOLUTION_HIGH,
}


class AIAnalysisError(Exception):
    """Ошибка анализа с понятным пользователю сообщением."""


class PriceRange(BaseModel):
    min: float | None = None
    max: float | None = None
    note: str = ""

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, value: Any) -> Any:
        # Модель может вернуть строку вида "£25 - £40" или число
        if isinstance(value, (int, float)):
            return {"min": value, "max": value}
        if isinstance(value, str):
            nums = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", value.replace(",", ""))]
            return {
                "min": nums[0] if nums else None,
                "max": nums[1] if len(nums) > 1 else (nums[0] if nums else None),
                "note": "" if nums else value,
            }
        if isinstance(value, dict):
            value = dict(value)
            for key in ("min", "max"):
                v = value.get(key)
                if isinstance(v, str):
                    found = re.findall(r"\d+(?:\.\d+)?", v.replace(",", ""))
                    value[key] = float(found[0]) if found else None
        return value

    @model_validator(mode="after")
    def _order(self) -> "PriceRange":
        if self.min is not None and self.max is not None and self.min > self.max:
            self.min, self.max = self.max, self.min
        return self


class ListingResult(BaseModel):
    item_category: Literal["clothing", "bag", "accessory"] = "clothing"
    title: str
    description: str
    item_specifics: dict[str, str] = Field(default_factory=dict)
    suggested_price_gbp: PriceRange = Field(default_factory=PriceRange)

    @field_validator("item_category", mode="before")
    @classmethod
    def _norm_category(cls, value: Any) -> str:
        v = str(value or "").strip().lower()
        if v.startswith("bag") or "handbag" in v or "purse" in v:
            return "bag"
        if v.startswith("access"):
            return "accessory"
        return "clothing"

    @field_validator("title", mode="before")
    @classmethod
    def _norm_title(cls, value: Any) -> str:
        title = re.sub(r"\s+", " ", str(value or "")).strip().strip('"')
        if not title:
            raise ValueError("empty title")
        if len(title) > TITLE_MAX_LEN:
            cut = title[: TITLE_MAX_LEN + 1]
            title = cut.rsplit(" ", 1)[0] if " " in cut else title[:TITLE_MAX_LEN]
            title = title.rstrip(" ,-|/&")
        return title

    @field_validator("description", mode="before")
    @classmethod
    def _norm_description(cls, value: Any) -> str:
        text = str(value or "").replace("\r\n", "\n").strip()
        if not text:
            raise ValueError("empty description")
        return re.sub(r"\n{3,}", "\n\n", text)

    @field_validator("item_specifics", mode="before")
    @classmethod
    def _norm_specifics(cls, value: Any) -> dict[str, str]:
        if not isinstance(value, dict):
            return {}
        result: dict[str, str] = {}
        for key, val in value.items():
            if val is None or val == "" or val == []:
                continue
            if isinstance(val, (list, tuple)):
                val = ", ".join(str(v) for v in val)
            result[str(key).strip()] = str(val).strip()
        return result

    @model_validator(mode="after")
    def _ensure_required(self) -> "ListingResult":
        # Блок замеров обязателен — дописываем, если модель его пропустила
        block = CLOTHING_MEASUREMENTS if self.item_category == "clothing" else BAG_DIMENSIONS
        marker = "Measurements (laid flat)" if self.item_category == "clothing" else "Dimensions:"
        if marker.lower() not in self.description.lower():
            self.description = f"{self.description}\n\n{block}"

        specifics = dict(self.item_specifics)
        specifics.setdefault("Brand", "Unbranded")
        specifics["Department"] = specifics.get("Department") or "Women"
        if self.item_category == "clothing":
            specifics.setdefault("Size Type", "Regular")
        self.item_specifics = specifics
        return self


class RussianListing(BaseModel):
    item_category: Literal["clothing", "bag", "accessory"] = "clothing"
    title: str
    description: str
    search_queries: list[str] = Field(default_factory=list)
    suggested_price_gbp: PriceRange = Field(default_factory=PriceRange)

    _norm_category = field_validator("item_category", mode="before")(
        ListingResult._norm_category.__func__
    )

    @model_validator(mode="after")
    def _ensure_measurements(self) -> "RussianListing":
        block = RU_CLOTHING_MEASUREMENTS if self.item_category == "clothing" else RU_BAG_DIMENSIONS
        marker = "Замеры" if self.item_category == "clothing" else "Размеры:"
        if marker.lower() not in self.description.lower():
            self.description = f"{self.description}\n\n{block}"
        return self

    @field_validator("title", "description", mode="before")
    @classmethod
    def _non_empty(cls, value: Any) -> str:
        text = str(value or "").replace("\r\n", "\n").strip()
        if not text:
            raise ValueError("empty field")
        return re.sub(r"\n{3,}", "\n\n", text)

    @field_validator("search_queries", mode="before")
    @classmethod
    def _norm_queries(cls, value: Any) -> list[str]:
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, (list, tuple)):
            return []
        queries = [re.sub(r"\s+", " ", str(q)).strip() for q in value]
        return list(dict.fromkeys(q for q in queries if q))[:5]


def _extract_json(text: str) -> dict[str, Any]:
    """Достаёт JSON-объект из ответа модели (с учётом возможных ```json ограждений)."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise json.JSONDecodeError("No JSON object found", cleaned, 0)
    data = json.loads(cleaned[start : end + 1])
    if not isinstance(data, dict):
        raise json.JSONDecodeError("Top-level JSON is not an object", cleaned, 0)
    return data


RU_CLOTHING_MEASUREMENTS = (
    "Замеры (в разложенном виде): ПОГ (подмышки): [__] см | Талия: [__] см | "
    "Длина (от плеча до низа): [__] см"
)
RU_BAG_DIMENSIONS = (
    "Размеры: Ширина: [__] см | Высота: [__] см | Глубина: [__] см | "
    "Высота ручки/ремня: [__] см"
)

RU_SYSTEM_PROMPT = f"""Ты опытный продавец женской одежды, сумок и аксессуаров (дизайнерских, масс-маркета \
и винтажа). Пиши на грамотном русском языке, честно и точно.

Ты получаешь одно или несколько фото ОДНОГО товара и, возможно, заметки продавца (размер, состав, дефекты, \
бренд). Объединяй то, что видно на всех фото. Заметки продавца — главный источник правды, не противоречь им. \
Используй видимые логотипы, бирки и гравировки фурнитуры.

Верни ТОЛЬКО один валидный JSON-объект (без markdown и комментариев) ровно с такими ключами:

{{
  "item_category": "clothing" | "bag" | "accessory",
  "title": string,
  "description": string,
  "search_queries": [string, ...],
  "suggested_price_gbp": {{ "min": number, "max": number, "note": string }}
}}

ПРАВИЛА
- "title": название товара по-русски так, как его ищут в Google / Яндексе / Авито: бренд латиницей как \
написан, тип изделия, материал, цвет, размер или ключевая деталь. До 100 символов. Без эмодзи. \
Если бренд не виден и не указан — не выдумывай его.
- "description": простой текст с переносами строк, без markdown. Структура: 1–2 вводных предложения; \
"Детали:" — короткие строки с "- " (крой, посадка, ткань, подкладка, фурнитура, застёжка, карманы, \
внутреннее устройство сумки); "Состояние:" — честно, дефекты из заметок описать ясно и деликатно, \
не выдумывать дефекты; затем отдельной строкой блок замеров ТОЧНО как ниже (с [__]):
  - одежда: {RU_CLOTHING_MEASUREMENTS}
  - сумки и аксессуары: {RU_BAG_DIMENSIONS}
- "search_queries": 3–5 коротких запросов на русском (2–7 слов) для поиска этого или очень похожего \
товара и его цены в интернете: от самого точного (бренд + модель/линейка + тип + цвет) к более общему. \
Бренды и модели латиницей. Если бренд неизвестен — без бренда.
- "suggested_price_gbp": реалистичный диапазон цены ПРОДАЖИ на вторичном рынке eBay UK в фунтах \
(числа без символа валюты), "note" — одно короткое предложение по-русски с обоснованием.
"""

RU_USER_PROMPT_WITH_NOTES = (
    "Составь описание на русском для товара на {count} фото выше (на всех фото один и тот же товар).\n"
    "Заметки продавца (главный приоритет, обязательно учесть):\n\"\"\"{notes}\"\"\""
)
RU_USER_PROMPT_NO_NOTES = (
    "Составь описание на русском для товара на {count} фото выше (на всех фото один и тот же товар). "
    "Заметок продавца нет, опирайся на то, что видно."
)

FIX_JSON_PROMPT = (
    "Your previous reply was not valid JSON matching the required schema. "
    "Reply again with ONLY the JSON object, no extra text."
)


class AIAnalyzer:
    def __init__(
        self,
        api_key: str,
        model: str,
        timeout: float = 120.0,
        max_retries: int = 2,
        parse_attempts: int = 2,
        fallback_models: tuple[str, ...] | list[str] = (),
        media_resolution: str = "medium",
    ) -> None:
        self.model = model
        # Порядок: основная модель, затем запасные (без дублей)
        self.models = list(dict.fromkeys([model, *fallback_models]))
        self.timeout = timeout
        self.max_retries = max_retries
        self.parse_attempts = parse_attempts
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=int(timeout * 1000),  # SDK ждёт миллисекунды
                # SDK сам повторяет запросы при 408/429/5xx и сетевых сбоях
                retry_options=types.HttpRetryOptions(attempts=max_retries + 1),
            ),
        )
        safety_settings = [
            types.SafetySetting(category=category, threshold=types.HarmBlockThreshold.BLOCK_ONLY_HIGH)
            for category in (
                types.HarmCategory.HARM_CATEGORY_HARASSMENT,
                types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
            )
        ]
        media = MEDIA_RESOLUTIONS.get(
            media_resolution.lower(), types.MediaResolution.MEDIA_RESOLUTION_MEDIUM
        )
        self._ru_config = types.GenerateContentConfig(
            system_instruction=RU_SYSTEM_PROMPT,
            response_mime_type="application/json",
            media_resolution=media,
            safety_settings=safety_settings,
        )
        self._config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",  # JSON mode
            # Разрешение картинок для модели: high — читает мелкие бирки, но дороже и медленнее
            media_resolution=MEDIA_RESOLUTIONS.get(
                media_resolution.lower(), types.MediaResolution.MEDIA_RESOLUTION_MEDIUM
            ),
            safety_settings=safety_settings,
        )

    async def close(self) -> None:
        await self._client.aio.aclose()

    @staticmethod
    def _should_fallback(exc: genai_errors.APIError) -> bool:
        """Перегрузка, квота или недоступность модели — имеет смысл попробовать другую."""
        return isinstance(exc, genai_errors.ServerError) or exc.code in (404, 429)

    async def _request(
        self, contents: list[types.Content], config: types.GenerateContentConfig
    ) -> str:
        for index, model in enumerate(self.models):
            try:
                return await self._request_model(model, contents, config)
            except genai_errors.APIError as exc:
                is_last = index == len(self.models) - 1
                if is_last or not self._should_fallback(exc):
                    raise
                logger.warning(
                    "Модель %s недоступна (HTTP %s), переключаюсь на %s",
                    model,
                    exc.code,
                    self.models[index + 1],
                )
        raise AssertionError("unreachable")

    async def _request_model(
        self, model: str, contents: list[types.Content], config: types.GenerateContentConfig
    ) -> str:
        # Общий предохранитель поверх таймаута SDK (учитывает и повторы)
        overall_timeout = self.timeout * (self.max_retries + 1) + 10
        response = await asyncio.wait_for(
            self._client.aio.models.generate_content(
                model=model, contents=contents, config=config
            ),
            timeout=overall_timeout,
        )
        if model != self.model:
            logger.info("Ответ получен от запасной модели %s", model)

        feedback = response.prompt_feedback
        if feedback is not None and feedback.block_reason:
            raise AIAnalysisError(
                f"Gemini отклонил запрос (фильтр безопасности: {feedback.block_reason}). "
                "Попробуйте другое фото."
            )
        if not response.candidates:
            raise AIAnalysisError("Gemini вернул пустой ответ.")

        finish = response.candidates[0].finish_reason
        if finish == types.FinishReason.SAFETY:
            raise AIAnalysisError("Ответ заблокирован фильтром безопасности Gemini. Попробуйте другое фото.")
        if finish == types.FinishReason.MAX_TOKENS:
            logger.warning("Ответ модели обрезан по лимиту токенов")

        text = response.text or ""
        if not text.strip():
            raise AIAnalysisError("Gemini вернул пустой ответ.")
        return text

    def _map_api_error(self, exc: genai_errors.APIError) -> AIAnalysisError:
        code = exc.code
        message = str(exc.message or exc).lower()
        logger.error("Gemini API error %s: %s", code, exc.message)
        if code in (401, 403) or "api key" in message or "api_key" in message:
            return AIAnalysisError("Неверный GEMINI_API_KEY или у ключа нет доступа — проверьте файл .env.")
        if code == 404:
            return AIAnalysisError(
                f"Модель «{self.model}» не найдена. Укажите доступную модель в GEMINI_MODEL."
            )
        if code == 429:
            return AIAnalysisError("Превышена квота/лимит запросов Gemini. Подождите и повторите.")
        if code == 400 and "location" in message:
            return AIAnalysisError("Gemini API недоступен в вашем регионе (нужен VPN/другой регион).")
        if isinstance(exc, genai_errors.ServerError):
            return AIAnalysisError(f"Сервер Gemini временно недоступен (HTTP {code}). Попробуйте позже.")
        return AIAnalysisError(f"Ошибка Gemini API (HTTP {code}).")

    @staticmethod
    def _build_contents(
        images: bytes | Sequence[bytes], notes: str | None, with_notes: str, no_notes: str
    ) -> list[types.Content]:
        image_list = [images] if isinstance(images, bytes) else list(images)
        if not image_list:
            raise AIAnalysisError("Нет фото для анализа.")
        notes = (notes or "").strip()
        count = len(image_list)
        user_text = (
            with_notes.format(count=count, notes=notes) if notes else no_notes.format(count=count)
        )
        parts = [types.Part.from_bytes(data=img, mime_type="image/jpeg") for img in image_list]
        parts.append(types.Part.from_text(text=user_text))
        return [types.Content(role="user", parts=parts)]

    async def analyze(
        self, images: bytes | Sequence[bytes], notes: str | None = None
    ) -> ListingResult:
        """Листинг eBay UK на английском по фото товара (JPEG) и заметкам продавца."""
        contents = self._build_contents(images, notes, USER_PROMPT_WITH_NOTES, USER_PROMPT_NO_NOTES)
        result = await self._generate(contents, self._config, ListingResult)
        logger.info("Листинг сгенерирован: %s", result.title)
        return result

    async def analyze_ru(
        self, images: bytes | Sequence[bytes], notes: str | None = None
    ) -> RussianListing:
        """Описание на русском и поисковые запросы по фото товара и заметкам продавца."""
        contents = self._build_contents(
            images, notes, RU_USER_PROMPT_WITH_NOTES, RU_USER_PROMPT_NO_NOTES
        )
        result = await self._generate(contents, self._ru_config, RussianListing)
        logger.info("Русское описание сгенерировано: %s", result.title)
        return result

    async def _generate(
        self,
        contents: list[types.Content],
        config: types.GenerateContentConfig,
        schema: type[_M],
    ) -> _M:
        """Запрос к Gemini с переходом на запасные модели и повтором при битом JSON."""
        last_error: Exception | None = None
        for attempt in range(1, self.parse_attempts + 1):
            try:
                raw = await self._request(contents, config)
            except AIAnalysisError:
                raise
            except genai_errors.APIError as exc:
                raise self._map_api_error(exc) from exc
            except (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException) as exc:
                raise AIAnalysisError("Gemini API не ответил вовремя (таймаут). Попробуйте ещё раз.") from exc
            except (aiohttp.ClientError, httpx.TransportError) as exc:
                raise AIAnalysisError("Нет соединения с Gemini API. Проверьте интернет.") from exc

            try:
                return schema.model_validate(_extract_json(raw))
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = exc
                logger.warning("Попытка %d: некорректный JSON от модели: %s", attempt, exc)
                logger.debug("Сырой ответ модели: %s", raw)
                contents = [
                    *contents,
                    types.Content(role="model", parts=[types.Part.from_text(text=raw)]),
                    types.Content(role="user", parts=[types.Part.from_text(text=FIX_JSON_PROMPT)]),
                ]

        raise AIAnalysisError(
            "Не удалось разобрать ответ нейросети (невалидный JSON). Попробуйте ещё раз."
        ) from last_error
