"""Seansın kapanıp kapanmadığını New York saatine göre belirler."""
from __future__ import annotations

from datetime import date, datetime, time, timezone
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")
CLOSE_WITH_MARGIN = time(16, 20)


def is_session_complete(session: date, now: datetime | None = None) -> bool:
    local = (now or datetime.now(timezone.utc)).astimezone(NEW_YORK)
    return session < local.date() or (session == local.date() and local.time() >= CLOSE_WITH_MARGIN)
