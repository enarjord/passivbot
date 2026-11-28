"""A pending signal interrupts the native backtest loop; no network I/O."""

import signal
import time

import numpy as np
import pytest

from test_hsl_backtest_config import payload

pytestmark = pytest.mark.skipif(
    not hasattr(signal, "setitimer"), reason="requires POSIX interval timers"
)


@pytest.fixture(autouse=True)
def real_extension():
    import passivbot_rust

    assert not getattr(passivbot_rust, "__is_stub__", False)


def long_payload(minutes):
    args = list(payload("coin"))
    marks = 100.0 + np.sin(np.arange(minutes) / 500.0)
    args[0] = np.array([[[p * 1.001, p * 0.999, p, 1000.0]] for p in marks])
    args[1] = np.full(minutes, 50000.0)
    args[-1]["last_valid_indices"] = [minutes - 1]
    return args


def test_signal_interrupts_native_backtest_promptly():
    import passivbot_rust

    args = long_payload(400_000)
    started = time.monotonic()
    passivbot_rust.run_backtest(*long_payload(20_000))
    # Fixed per-call cost plus 20k bars; the long run is 20 times as many bars.
    short_run = time.monotonic() - started

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGALRM, interrupt)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.02)
        started = time.monotonic()
        with pytest.raises(KeyboardInterrupt):
            passivbot_rust.run_backtest(*args)
        interrupted = time.monotonic() - started
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    # Without polling, the handler would run only after all 400k bars.
    assert interrupted < max(0.5, 5 * short_run)
