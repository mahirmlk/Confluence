from app import main
from app.middleware import rate_limit


def test_application_rate_limit_store_is_bounded_and_evicts_oldest(monkeypatch):
    main._rate_limit_store.clear()
    monkeypatch.setattr(main.time, "time", lambda: 1_000.0)

    for index in range(main._RATE_LIMIT_STORE_MAX_KEYS + 1):
        assert main._check_rate_limit(f"client-{index}")

    assert len(main._rate_limit_store) == main._RATE_LIMIT_STORE_MAX_KEYS
    assert "client-0" not in main._rate_limit_store
    assert "client-1" in main._rate_limit_store
    assert f"client-{main._RATE_LIMIT_STORE_MAX_KEYS}" in main._rate_limit_store


def test_llm_fallback_rate_limit_store_is_bounded_and_evicts_oldest(monkeypatch):
    rate_limit._memory_store.clear()
    monkeypatch.setattr(rate_limit.time, "time", lambda: 2_000.0)

    for index in range(rate_limit._MEMORY_STORE_MAX_USERS + 1):
        rate_limit._check_memory_rate_limit(f"user-{index}", limit=20, window=60)

    assert len(rate_limit._memory_store) == rate_limit._MEMORY_STORE_MAX_USERS
    assert "user-0" not in rate_limit._memory_store
    assert "user-1" in rate_limit._memory_store
    assert f"user-{rate_limit._MEMORY_STORE_MAX_USERS}" in rate_limit._memory_store


def test_rate_limit_fallback_expires_old_hits(monkeypatch):
    rate_limit._memory_store.clear()
    now = [10.0]
    monkeypatch.setattr(rate_limit.time, "time", lambda: now[0])

    rate_limit._check_memory_rate_limit("same-user", limit=2, window=60)
    now[0] = 71.0
    rate_limit._check_memory_rate_limit("same-user", limit=2, window=60)

    assert rate_limit._memory_store["same-user"] == [71.0]
