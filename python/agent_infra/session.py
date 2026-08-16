"""Time-decayed Agent session activity tracking."""

from __future__ import annotations

import math


class SessionActivityTracker:
    def __init__(self, tau_seconds: float = 300.0) -> None:
        if tau_seconds <= 0:
            raise ValueError("session tau_seconds must be positive")
        self.tau_seconds = float(tau_seconds)
        self._last_access: dict[tuple[str, str], float] = {}

    def touch(self, agent_id: str, session_id: str, now: float) -> None:
        self._last_access[(agent_id, session_id)] = now

    def hotness(self, agent_id: str, session_id: str, now: float) -> float:
        last_access = self._last_access.get((agent_id, session_id))
        if last_access is None:
            return 0.0
        age = max(0.0, now - last_access)
        return math.exp(-age / self.tau_seconds)
