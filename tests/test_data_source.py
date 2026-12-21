"""Tests for loading the freshest event dataset (data branch vs bundled)."""

import pandas as pd
import pytest

from src.processing import events as events_module
from src.processing.events import get_empty_events_df, load_freshest_events, save_events


def _df(event_id, last_updated):
    df = get_empty_events_df()
    row = {col: None for col in df.columns}
    row.update(
        event_id=event_id,
        provider="usgs",
        origin_time=pd.Timestamp("2026-01-01", tz="UTC"),
        last_updated=pd.Timestamp(last_updated, tz="UTC"),
    )
    return pd.concat([df, pd.DataFrame([row])], ignore_index=True)


@pytest.fixture
def local_path(tmp_path):
    path = str(tmp_path / "events.parquet")
    save_events(_df("local", "2026-01-02"), path)
    return path


def test_remote_fresher_wins(local_path, monkeypatch):
    monkeypatch.setattr(
        events_module,
        "load_events_from_url",
        lambda url, timeout=15.0: _df("remote", "2026-01-03"),
    )
    result = load_freshest_events(local_path=local_path, url="https://example.test/e.parquet")
    assert result["event_id"].tolist() == ["remote"]


def test_local_fresher_wins(local_path, monkeypatch):
    # During migration the bundled copy on main may be fresher than the
    # data branch; the dashboard must not go stale in that window.
    monkeypatch.setattr(
        events_module,
        "load_events_from_url",
        lambda url, timeout=15.0: _df("remote", "2026-01-01"),
    )
    result = load_freshest_events(local_path=local_path, url="https://example.test/e.parquet")
    assert result["event_id"].tolist() == ["local"]


def test_remote_failure_falls_back_to_local(local_path, monkeypatch):
    def _boom(url, timeout=15.0):
        raise ConnectionError("no network")

    monkeypatch.setattr(events_module, "load_events_from_url", _boom)
    result = load_freshest_events(local_path=local_path, url="https://example.test/e.parquet")
    assert result["event_id"].tolist() == ["local"]


def test_empty_url_disables_remote(local_path, monkeypatch):
    def _boom(url, timeout=15.0):  # pragma: no cover - must not be called
        raise AssertionError("remote loading should be disabled")

    monkeypatch.setattr(events_module, "load_events_from_url", _boom)
    result = load_freshest_events(local_path=local_path, url="")
    assert result["event_id"].tolist() == ["local"]


def test_env_var_can_disable_remote(local_path, monkeypatch):
    monkeypatch.setenv("SEISMIC_CANARY_EVENTS_URL", "")
    result = load_freshest_events(local_path=local_path)
    assert result["event_id"].tolist() == ["local"]


def test_remote_wins_when_local_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(
        events_module,
        "load_events_from_url",
        lambda url, timeout=15.0: _df("remote", "2026-01-03"),
    )
    result = load_freshest_events(
        local_path=str(tmp_path / "missing.parquet"),
        url="https://example.test/e.parquet",
    )
    assert result["event_id"].tolist() == ["remote"]


def test_load_events_from_url_parses_parquet(monkeypatch, tmp_path):
    import io

    buffer = io.BytesIO()
    _df("remote", "2026-01-03").to_parquet(buffer, index=False)

    class _Response:
        content = buffer.getvalue()

        def raise_for_status(self):
            pass

    monkeypatch.setattr(
        events_module.requests, "get", lambda url, timeout=None: _Response()
    )
    result = events_module.load_events_from_url("https://example.test/e.parquet")
    assert result["event_id"].tolist() == ["remote"]
    assert str(result["last_updated"].dtype) == "datetime64[ns, UTC]"
