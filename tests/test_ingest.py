"""Ingest control flow with a fake fastf1 module: no network, no F1 account."""
import sys
import types

import pandas as pd
import pytest

from f1strategy import config
from f1strategy.data import ingest as ing


class RateLimitExceededError(Exception):
    """Same class name as fastf1.req.RateLimitExceededError, which ingest matches by name."""


def _schedule(n):
    return pd.DataFrame({"RoundNumber": [0, *range(1, n + 1)], "EventName": ["Test", *[f"GP{i}" for i in range(1, n + 1)]]})


def _laps(year, round_):
    return pd.DataFrame({c: [0] for c in config.LAP_COLUMNS}).assign(Year=year, Round=round_)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(config, "LAPS_PATH", tmp_path / "laps.parquet")
    fake = types.ModuleType("fastf1")
    fake.get_event_schedule = lambda year, include_testing=False: _schedule(4)
    monkeypatch.setitem(sys.modules, "fastf1", fake)
    return tmp_path


def test_saves_every_race_and_builds_table(env, monkeypatch):
    monkeypatch.setattr(ing, "download_race", _laps)
    df = ing.ingest([2023, 2024])
    assert sorted(p.name for p in config.RAW_DIR.glob("*.parquet"))[:2] == ["2023_01.parquet", "2023_02.parquet"]
    assert len(df) == 8 and config.LAPS_PATH.exists()


def test_stops_fast_with_sign_in_hint_when_no_data_and_nothing_saved(env, monkeypatch):
    calls = []

    def unavailable(year, round_):
        calls.append(round_)
        raise ing.RaceDataUnavailable("no lap data")

    monkeypatch.setattr(ing, "download_race", unavailable)
    with pytest.raises(ing.IngestBlocked, match="fastf1 auth f1tv --authenticate"):
        ing.ingest([2019, 2020])
    assert len(calls) == ing.MAX_UNAVAILABLE_BEFORE_ANY_SAVED  # did not try all 8 races


def test_unavailable_races_are_skipped_once_data_flows(env, monkeypatch):
    def some_missing(year, round_):
        if round_ in (2, 3, 4):
            raise ing.RaceDataUnavailable("not published")
        return _laps(year, round_)

    monkeypatch.setattr(ing, "download_race", some_missing)
    df = ing.ingest([2024])
    assert len(df) == 1  # round 1 saved; rounds 2-4 skipped without aborting


def test_rate_limit_keeps_saved_races_and_resumes(env, monkeypatch):
    def limited(year, round_):
        if round_ == 3:
            raise RateLimitExceededError("any API: 500 calls/h")
        return _laps(year, round_)

    monkeypatch.setattr(ing, "download_race", limited)
    df = ing.ingest([2024])
    assert len(df) == 2  # rounds 1-2 saved before the limit
    seen = []

    def rest(year, round_):
        seen.append(round_)
        return _laps(year, round_)

    monkeypatch.setattr(ing, "download_race", rest)
    assert len(ing.ingest([2024])) == 4
    assert seen == [3, 4]  # resumed where it stopped


def test_rate_limit_before_anything_saved_is_blocked(env, monkeypatch):
    def limited(year, round_):
        raise RateLimitExceededError("any API: 500 calls/h")

    monkeypatch.setattr(ing, "download_race", limited)
    with pytest.raises(ing.IngestBlocked, match="rate limit"):
        ing.ingest([2024])


def test_download_race_turns_missing_laps_into_unavailable(env, monkeypatch, tmp_path):
    class Session:
        event = {"EventName": "GP", "Location": "X"}

        def load(self, **kw):
            pass

        @property
        def laps(self):
            return self._laps  # never set: what FastF1 does when load() fetched nothing

    fake = sys.modules["fastf1"]
    fake.Cache = types.SimpleNamespace(enable_cache=lambda path: None)
    fake.get_session = lambda year, round_, kind: Session()
    monkeypatch.setattr(config, "FASTF1_CACHE", tmp_path / "cache")
    with pytest.raises(ing.RaceDataUnavailable, match="2024 round 1"):
        ing.download_race(2024, 1)


def test_cli_turns_blocked_ingest_into_a_clean_exit(env, monkeypatch):
    from f1strategy.__main__ import main

    def blocked(years, force=False):
        raise ing.IngestBlocked(ing.AUTH_HINT)

    monkeypatch.setattr(ing, "ingest", blocked)
    with pytest.raises(SystemExit, match="Ingest stopped: Formula 1's timing API"):
        main(["ingest", "--years", "2024", "2024"])
