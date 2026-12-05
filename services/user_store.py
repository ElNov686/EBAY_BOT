"""Список пользователей, которым владелец выдал доступ кнопкой «Разрешить».

Хранится в JSON-файле, чтобы доступ сохранялся после перезапуска бота.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class UserRecord:
    user_id: int
    name: str
    username: str | None
    added_at: float

    @property
    def label(self) -> str:
        return f"{self.name} (@{self.username})" if self.username else self.name


class UserStore:
    def __init__(self, path: Path, admin_ids: frozenset[int]) -> None:
        self.path = path
        self.admin_ids = admin_ids
        self._users: dict[int, UserRecord] = {}
        # Запросы доступа (в памяти): user_id → (время запроса, имя, username)
        self._requests: dict[int, tuple[float, str, str | None]] = {}
        self._lock = asyncio.Lock()
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            for item in raw.get("users", []):
                record = UserRecord(**item)
                self._users[record.user_id] = record
            logger.info("Загружено пользователей с доступом: %d", len(self._users))
        except (OSError, ValueError, TypeError) as exc:
            # Не роняем бота из-за битого файла: владельцы всё равно имеют доступ
            logger.error("Не удалось прочитать %s: %s", self.path, exc)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"users": [asdict(u) for u in self._users.values()]}
        # Атомарная запись: сначала во временный файл, потом замена
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".users-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False, indent=2)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def is_admin(self, user_id: int) -> bool:
        return user_id in self.admin_ids

    def is_allowed(self, user_id: int) -> bool:
        return user_id in self.admin_ids or user_id in self._users

    def register_request(self, user_id: int, name: str, username: str | None) -> None:
        self._requests[user_id] = (time.monotonic(), name, username)

    def cancel_request(self, user_id: int) -> None:
        self._requests.pop(user_id, None)

    def last_request_age(self, user_id: int) -> float | None:
        """Сколько секунд прошло с последнего запроса доступа (None — запроса не было)."""
        request = self._requests.get(user_id)
        return None if request is None else time.monotonic() - request[0]

    def requested_name(self, user_id: int) -> tuple[str, str | None] | None:
        request = self._requests.get(user_id)
        return None if request is None else (request[1], request[2])

    def users(self) -> list[UserRecord]:
        return sorted(self._users.values(), key=lambda u: u.added_at)

    def get(self, user_id: int) -> UserRecord | None:
        return self._users.get(user_id)

    async def add(self, user_id: int, name: str, username: str | None) -> UserRecord:
        async with self._lock:
            record = UserRecord(user_id=user_id, name=name, username=username, added_at=time.time())
            self._users[user_id] = record
            self._requests.pop(user_id, None)
            await asyncio.to_thread(self._save)
            return record

    async def remove(self, user_id: int) -> UserRecord | None:
        async with self._lock:
            record = self._users.pop(user_id, None)
            self._requests.pop(user_id, None)
            if record is not None:
                await asyncio.to_thread(self._save)
            return record
