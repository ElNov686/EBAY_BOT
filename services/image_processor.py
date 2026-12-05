"""Удаление фона (rembg) и центрирование товара на белом фоне (Pillow).

Все методы синхронные и CPU-bound — вызывайте их через asyncio.to_thread().
Обработка идёт полностью в памяти (io.BytesIO), без временных файлов.
"""

from __future__ import annotations

import io
import logging
import math
import threading
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger(__name__)

# Поддержка HEIC/HEIF (фото с iPhone, отправленные файлом)
try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # pragma: no cover - необязательная зависимость
    logger.info("pillow-heif не установлен: HEIC-файлы поддерживаться не будут")

WHITE = (255, 255, 255)
MAX_INPUT_SIDE = 4000  # уменьшаем гигантские фото перед rembg ради скорости и памяти
ALPHA_NOISE_THRESHOLD = 15  # полупрозрачный «мусор» от маски ниже этого значения убираем
BBOX_ALPHA_THRESHOLD = 40  # порог для поиска границ товара


class ImageProcessingError(Exception):
    """Ошибка обработки изображения с понятным пользователю сообщением."""


class ImageProcessor:
    def __init__(
        self,
        model_name: str = "isnet-general-use",
        padding: float = 0.08,
        min_side: int = 1600,
        max_side: int = 3000,
    ) -> None:
        self.model_name = model_name
        self.padding = padding
        self.min_side = min_side
        self.max_side = max_side
        self._session: Any = None
        self._session_lock = threading.Lock()

    # ------------------------------------------------------------------ rembg
    def _get_session(self) -> Any:
        """Ленивая потокобезопасная инициализация сессии rembg (модель ONNX)."""
        if self._session is None:
            with self._session_lock:
                if self._session is None:
                    from rembg import new_session  # тяжёлый импорт — только по необходимости

                    logger.info("Загрузка модели rembg '%s'...", self.model_name)
                    self._session = new_session(self.model_name)
                    logger.info("Модель rembg загружена")
        return self._session

    def warmup(self) -> None:
        """Загружает модель заранее (при первом запуске она скачивается в ~/.rembg/models)."""
        self._get_session()

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _load(data: bytes) -> Image.Image:
        if not data:
            raise ImageProcessingError("Получен пустой файл.")
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except Image.DecompressionBombError as exc:
            raise ImageProcessingError("Изображение слишком большое по разрешению.") from exc
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ImageProcessingError(
                "Не удалось распознать изображение. Поддерживаются JPG, PNG, WEBP, HEIC."
            ) from exc
        # Учитываем ориентацию из EXIF (фото с телефона часто «лежат на боку»)
        img = ImageOps.exif_transpose(img) or img
        if getattr(img, "n_frames", 1) > 1:
            img.seek(0)
        return img

    @staticmethod
    def _to_rgb(img: Image.Image) -> Image.Image:
        if img.mode == "RGB":
            return img
        if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, WHITE)
            bg.paste(rgba, mask=rgba.getchannel("A"))
            return bg
        return img.convert("RGB")

    @staticmethod
    def _limit_size(img: Image.Image, max_side: int) -> Image.Image:
        if max(img.size) > max_side:
            img = img.copy()
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return img

    @staticmethod
    def _to_jpeg(img: Image.Image, quality: int) -> bytes:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, subsampling=0, optimize=True)
        return buf.getvalue()

    # ------------------------------------------------------------- public API
    def prepare_for_ai(self, data: bytes, max_side: int = 2048) -> bytes:
        """Исходное фото (с фоном) → нормализованный JPEG для vision-модели.

        Сохраняем читаемость бирок и текстуры, но ограничиваем размер запроса.
        """
        img = self._to_rgb(self._load(data))
        img = self._limit_size(img, max_side)
        return self._to_jpeg(img, quality=90)

    def to_white_background(self, data: bytes) -> bytes:
        """Удаляет фон и центрирует товар на квадратном белом холсте с полями."""
        from rembg import remove

        img = self._to_rgb(self._load(data))
        img = self._limit_size(img, MAX_INPUT_SIDE)

        try:
            cutout = remove(img, session=self._get_session(), post_process_mask=True)
        except Exception as exc:  # onnxruntime может бросать свои исключения
            logger.exception("rembg failed")
            raise ImageProcessingError("Не удалось удалить фон с изображения.") from exc

        if not isinstance(cutout, Image.Image):
            cutout = Image.open(io.BytesIO(cutout))
        cutout = cutout.convert("RGBA")

        # Чистим полупрозрачный шум маски, чтобы на белом не было серой дымки
        alpha = cutout.getchannel("A").point(lambda a: 0 if a < ALPHA_NOISE_THRESHOLD else a)
        cutout.putalpha(alpha)

        bbox = alpha.point(lambda a: 255 if a >= BBOX_ALPHA_THRESHOLD else 0).getbbox()
        if bbox is None:
            raise ImageProcessingError(
                "Не удалось выделить товар на фото. Попробуйте снимок на более контрастном фоне."
            )
        obj = cutout.crop(bbox)
        obj_w, obj_h = obj.size
        if obj_w * obj_h < 0.005 * img.width * img.height:
            raise ImageProcessingError(
                "Товар на фото выделен слишком мелко. Сфотографируйте вещь крупнее."
            )

        # Квадратный холст: товар занимает (1 - 2*padding) от стороны
        side = math.ceil(max(obj_w, obj_h) / (1 - 2 * self.padding))
        target_side = min(max(side, self.min_side), self.max_side)
        if target_side != side:
            scale = target_side / side
            obj = obj.resize(
                (max(1, round(obj_w * scale)), max(1, round(obj_h * scale))),
                Image.Resampling.LANCZOS,
            )
            side = target_side

        canvas = Image.new("RGB", (side, side), WHITE)
        offset = ((side - obj.width) // 2, (side - obj.height) // 2)
        canvas.paste(obj, offset, mask=obj.getchannel("A"))  # альфа-смешивание с белым

        return self._to_jpeg(canvas, quality=95)
