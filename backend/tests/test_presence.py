import time
import uuid

import pytest

from app import presence


@pytest.fixture(autouse=True)
def _clear_memory_store():
    with presence._memory_lock:
        presence._memory_seen.clear()
        presence._memory_unique.clear()
        presence._memory_total = 0
    yield
    with presence._memory_lock:
        presence._memory_seen.clear()
        presence._memory_unique.clear()
        presence._memory_total = 0


def _new_id() -> str:
    return uuid.uuid4().hex










def test_memory_store_prunes_stale_entries():
    now = time.time()
    with presence._memory_lock:
        presence._memory_seen["stale-visitor"] = (
            now - presence.ACTIVE_WINDOW_SECONDS - 10
        )
        presence._memory_seen["fresh-visitor"] = now
    assert presence._memory_counts(now).active_visitors == 1
    with presence._memory_lock:
        assert "stale-visitor" not in presence._memory_seen
        assert "fresh-visitor" in presence._memory_seen






def test_memory_totals_count_visits_and_uniques():
    now = time.time()
    counts = presence._memory_heartbeat("visitor-a", True, now)
    assert counts.total_visitors == 1
    assert counts.unique_visitors == 1
    counts = presence._memory_heartbeat("visitor-a", False, now)
    assert counts.total_visitors == 1
    assert counts.unique_visitors == 1
    counts = presence._memory_heartbeat("visitor-b", True, now)
    assert counts.total_visitors == 2
    assert counts.unique_visitors == 2


