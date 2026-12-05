"""Конфигурация приложения: читается из переменных окружения и файла .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Telegram ---
    bot_token: SecretStr
    # Владельцы бота (администраторы), через запятую: ALLOWED_USER_IDS=123456789,987654321.
    # Им всегда открыт доступ, и им приходят запросы новых пользователей с кнопкой «Разрешить».
    allowed_user_ids: Annotated[frozenset[int], NoDecode]

    # --- Google Gemini ---
    gemini_api_key: SecretStr
    # Любая мультимодальная модель Gemini: gemini-3.8-flash, gemini-3.7-flash, gemini-3-pro ...
    gemini_model: str = "gemini-3.5-flash-lite"
    # Запасные модели через запятую: используются по очереди, если основная перегружена (503/429)
    gemini_fallback_models: Annotated[tuple[str, ...], NoDecode] = ("gemini-3.8-flash", "gemini-3.5-flash")
    # Разрешение фото для модели: low | medium | high (high читает мелкие бирки, но дороже и медленнее)
    gemini_media_resolution: Literal["low", "medium", "high"] = "medium"
    gemini_timeout_seconds: float = Field(default=120.0, gt=0)
    gemini_max_retries: int = Field(default=2, ge=0, le=5)

    # --- Обработка изображений ---
    # Модели rembg: isnet-general-use (точнее по краям), u2net, u2netp (быстрее), birefnet-general
    rembg_model: str = "isnet-general-use"
    image_padding: float = Field(default=0.08, ge=0.0, le=0.3)  # поля 8% с каждой стороны
    output_min_side: int = Field(default=1600, ge=500)  # eBay рекомендует от 1600 px
    output_max_side: int = Field(default=3000, ge=800)
    max_concurrent_jobs: int = Field(default=2, ge=1, le=8)  # параллельные удаления фона (CPU)

    # --- Товары и пользователи ---
    max_photos_per_item: int = Field(default=10, ge=1, le=20)
    # Файл со списком пользователей, которым владелец выдал доступ кнопкой «Разрешить»
    users_file: Path = BASE_DIR / "data" / "users.json"

    log_level: str = "INFO"

    @field_validator("allowed_user_ids", mode="before")
    @classmethod
    def _parse_ids(cls, value: Any) -> frozenset[int]:
        if isinstance(value, (int, str)):
            parts = [p.strip() for p in str(value).replace(";", ",").split(",")]
            try:
                ids = {int(p) for p in parts if p}
            except ValueError as exc:
                raise ValueError(
                    "ALLOWED_USER_IDS должен содержать числовые Telegram ID через запятую"
                ) from exc
        elif isinstance(value, (list, tuple, set, frozenset)):
            ids = {int(v) for v in value}
        else:
            raise ValueError("Некорректный формат ALLOWED_USER_IDS")
        if not ids:
            raise ValueError("ALLOWED_USER_IDS пуст: укажите хотя бы один Telegram ID владельца")
        return frozenset(ids)

    @field_validator("gemini_fallback_models", mode="before")
    @classmethod
    def _parse_models(cls, value: Any) -> tuple[str, ...]:
        if value is None:
            return ()
        items = value.split(",") if isinstance(value, str) else value
        return tuple(m.strip() for m in items if m and m.strip())

    @field_validator("log_level")
    @classmethod
    def _upper(cls, value: str) -> str:
        return value.upper()


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
