from __future__ import annotations

import math

import pytest

from agent_infra import SessionActivityTracker


def test_session_tracker_requires_positive_tau() -> None:
    with pytest.raises(ValueError, match="tau_seconds must be positive"):
        SessionActivityTracker(tau_seconds=0.0)


def test_hotness_uses_zero_age_when_clock_moves_backwards() -> None:
    tracker = SessionActivityTracker(tau_seconds=10.0)
    tracker.touch("agent-a", "session-a", now=20.0)

    assert tracker.hotness("agent-a", "session-a", now=19.0) == 1.0


def test_touch_updates_last_access_timestamp() -> None:
    tracker = SessionActivityTracker(tau_seconds=10.0)
    tracker.touch("agent-a", "session-a", now=10.0)
    first = tracker.hotness("agent-a", "session-a", now=20.0)
    tracker.touch("agent-a", "session-a", now=25.0)
    refreshed = tracker.hotness("agent-a", "session-a", now=30.0)

    assert first == pytest.approx(math.exp(-1.0))
    assert refreshed == pytest.approx(math.exp(-0.5))
