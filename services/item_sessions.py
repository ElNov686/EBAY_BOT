"""Текущий товар пользователя: накопленные фото и заметки для кнопок описания.

Хранится в памяти: после перезапуска бота незавершённый товар сбрасывается.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

SESSION_TTL_SECONDS = 24 * 60 * 60  # незавершённый товар забывается через сутки


@dataclass
class ItemSession:
    images: list[bytes] = field(default_factory=list)  # JPEG-копии исходных фото для нейросети
    notes: list[str] = field(default_factory=list)  # подписи к фото и текстовые заметки
    accepted: int = 0  # сколько фото принято (включая те, что ещё обрабатываются)
    running: set[str] = field(default_factory=set)  # какие описания сейчас генерируются: "en", "ru"
    described: bool = False  # описание уже получено: следующее фото начнёт новый товар
    late_notes: list[str] = field(default_factory=list)  # заметки после описания — перейдут к новому товару
    updated_at: float = field(default_factory=time.time)

    @property
    def busy(self) -> bool:
        return bool(self.running)

    @property
    def pending(self) -> int:
        """Фото, которые ещё в обработке."""
        return max(0, self.accepted - len(self.images))

    def touch(self) -> None:
        self.updated_at = time.time()


class SessionStore:
    """Словарь user_id → ItemSession. Все операции синхронные (без await внутри),
    поэтому в asyncio они атомарны и блокировки не нужны."""

    def __init__(self, max_photos: int) -> None:
        self.max_photos = max_photos
        self._sessions: dict[int, ItemSession] = {}

    def get(self, user_id: int) -> ItemSession:
        session = self._sessions.get(user_id)
        if session is None or (
            not session.busy and time.time() - session.updated_at > SESSION_TTL_SECONDS
        ):
            session = ItemSession()
            self._sessions[user_id] = session
        return session

    def reset(self, user_id: int) -> ItemSession:
        session = ItemSession()
        self._sessions[user_id] = session
        return session

