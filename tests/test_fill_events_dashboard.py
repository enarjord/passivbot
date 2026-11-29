import sys

import pytest


@pytest.mark.parametrize(
    ("host_args", "expected_host"),
    [([], "127.0.0.1"), (["--host", "0.0.0.0"], "0.0.0.0")],
)
def test_fill_events_dashboard_passes_bind_address_to_server(monkeypatch, host_args, expected_host):
    from tools import fill_events_dash

    accounts = {"example": {}}
    monkeypatch.setattr(
        sys, "argv", ["fill-events-dash", "--users", "example", "--port", "8051", *host_args]
    )
    monkeypatch.setattr(fill_events_dash, "_build_managers", lambda *args: accounts)
    monkeypatch.setattr(fill_events_dash, "configure_logging", lambda *args: None)
    calls = []
    monkeypatch.setattr(
        fill_events_dash, "serve_dash", lambda accounts, **kwargs: calls.append((accounts, kwargs))
    )

    fill_events_dash.main()

    assert calls == [(accounts, {"default_days": 30, "port": 8051, "host": expected_host})]


def test_cache_browsing_stays_offline_and_refresh_builds_bitget_uta_fetcher(monkeypatch, tmp_path):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from fill_events_manager import BitgetFetcher
    from tools import fill_events_dash as dashboard

    calls = []

    class BitgetBot:
        exchange = "bitget"
        user = "fixture"

        def __init__(self):
            self.cca = SimpleNamespace(options={})

        async def _detect_account_mode(self):
            calls.append("detect")
            self.cca.options["uta"] = True

        async def close(self):
            calls.append("close")

    original_manager = dashboard.FillEventsManager

    def manager(**kwargs):
        instance = original_manager(**kwargs)
        fetcher = kwargs["fetcher"]
        assert isinstance(fetcher, BitgetFetcher)
        calls.append(f"build-uta={fetcher.is_uta}")
        instance.refresh_range = AsyncMock()
        return instance

    monkeypatch.setattr(dashboard, "load_prepared_config", lambda *a, **kw: {"live": {"account": {}}})
    monkeypatch.setattr(dashboard, "_instantiate_bot", lambda config: BitgetBot())
    monkeypatch.setattr(dashboard, "_extract_symbol_pool", lambda *args: [])
    monkeypatch.setattr(dashboard, "fee_policy_kwargs_from_config", lambda config: {})
    monkeypatch.setattr(dashboard, "FillEventsManager", manager)

    accounts = dashboard._build_managers(["fixture"], "fixture.json", str(tmp_path), None)
    data = accounts["bitget:fixture"]
    saved_manager = data["manager"]
    asyncio.run(saved_manager.ensure_loaded())
    assert calls == ["build-uta=False"]

    assert asyncio.run(dashboard._refresh_single(data, 1, 100)) == 0
    assert calls == ["build-uta=False", "detect", "build-uta=True", "close"]
    assert data["manager"] is not saved_manager
    data["manager"].refresh_range.assert_awaited_once_with(1, 100)


def test_server_preserves_startup_exit_status(monkeypatch):
    from tools import fill_events_dash as dashboard

    def fail(*args, **kwargs):
        raise SystemExit(7)

    monkeypatch.setattr(dashboard.Dash, "run_server", fail)
    with pytest.raises(SystemExit) as exc:
        dashboard.serve_dash({})
    assert exc.value.code == 7


@pytest.mark.parametrize("already_closing", [False, True])
def test_server_stop_cancels_inflight_refresh_and_waits_for_client_close(
    monkeypatch, already_closing
):
    import asyncio
    import threading
    from types import SimpleNamespace

    from tools import fill_events_dash as dashboard

    started = threading.Event()
    closed = threading.Event()
    active = {}

    async def prepare(_bot):
        if already_closing:
            raise RuntimeError("fixture refresh failure")
        started.set()
        await asyncio.Future()

    async def close():
        if already_closing:
            started.set()
            while not dashboard._STOPPING:
                await asyncio.sleep(0.001)
        await asyncio.sleep(0.01)
        closed.set()

    def run_server(*args, **kwargs):
        assert dashboard._start_background_refresh(accounts, ["fixture"], 1, 100)
        assert started.wait(2)
        active.update(
            future=dashboard._REFRESH_FUTURE,
            loop=dashboard._EVENT_LOOP,
            thread=dashboard._LOOP_THREAD,
        )
        raise KeyboardInterrupt

    accounts = {"fixture": {"config_path": "fixture", "user": "fixture"}}
    monkeypatch.setattr(dashboard, "_ensure_loaded", lambda accounts: None)
    monkeypatch.setattr(dashboard, "load_prepared_config", lambda *a, **kw: {"live": {"account": {}}})
    monkeypatch.setattr(dashboard, "_instantiate_bot", lambda config: SimpleNamespace(close=close))
    monkeypatch.setattr(dashboard, "_prepare_cli_fetcher_bot", prepare)
    monkeypatch.setattr(dashboard.Dash, "run_server", run_server)

    dashboard.serve_dash(accounts)

    assert closed.is_set()
    assert active["future"].cancelled()
    assert active["loop"].is_closed()
    assert not active["thread"].is_alive()
    assert not dashboard._get_refresh_state()["is_running"]
    assert not dashboard._start_background_refresh(accounts, ["fixture"], 1, 100)
