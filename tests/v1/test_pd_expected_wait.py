# SPDX-License-Identifier: Apache-2.0
"""Waits for announced PD transfers (the concurrent proxy).

CPU-only: drives :class:`ExpectedWaiter` with explicit clock readings and
arrival positions. The scenario behind it is a decode request that reaches
the decoder before its transfer: the request must stay waiting until the
producer's chunks arrive, and fall back to a local recompute when they do
not.

Run:  pytest tests/v1/test_pd_expected_wait.py -v
"""

# First Party
from lmcache_ascend.v1.mp_pd.expected_wait import (
    FAILED,
    READY,
    WAITING,
    ExpectedWaiter,
)

# A request whose own cover ends at 6400 tokens and whose transfer must
# reach 6784 (the announced end without the last prompt token).
BASE = 6400
LOAD_END = 6784


def waiter(**kw):
    w = ExpectedWaiter(**kw)
    w.register("r", now=100.0, load_end=LOAD_END, base=BASE)
    return w


class TestWaiting:
    def test_nothing_arrived_keeps_waiting(self):
        assert waiter().observe("r", 0, 100.5) == WAITING

    def test_partial_arrival_keeps_waiting(self):
        w = waiter()
        assert w.observe("r", 6656, 100.5) == WAITING
        assert w.get("r").reached == 6656

    def test_arrival_never_moves_backwards(self):
        w = waiter()
        w.observe("r", 6656, 100.5)
        w.observe("r", 0, 100.6)
        assert w.get("r").reached == 6656
        assert w.get("r").transfer_started is True

    def test_arrival_at_the_announced_end_is_ready(self):
        assert waiter().observe("r", LOAD_END, 100.5) == READY

    def test_arrival_beyond_the_announced_end_is_ready(self):
        # The producer may ship the last prompt token's chunk whole.
        assert waiter().observe("r", 6785, 100.5) == READY


class TestTimeouts:
    def test_start_timeout_counts_from_the_request(self):
        w = ExpectedWaiter(start_timeout=30.0, stall_timeout=10.0)
        w.register("r", 100.0, LOAD_END, BASE)
        assert w.observe("r", 0, 129.9) == WAITING
        assert w.observe("r", 0, 130.0) == FAILED

    def test_stall_timeout_counts_from_the_last_progress(self):
        w = ExpectedWaiter(start_timeout=30.0, stall_timeout=10.0)
        w.register("r", 100.0, LOAD_END, BASE)
        assert w.observe("r", 6656, 150.0) == WAITING
        # Far beyond the start timeout, but the transfer is progressing.
        assert w.observe("r", 6656, 159.9) == WAITING
        assert w.observe("r", 6656, 160.0) == FAILED

    def test_a_ready_request_is_never_failed(self):
        w = ExpectedWaiter(start_timeout=30.0, stall_timeout=10.0)
        w.register("r", 100.0, LOAD_END, BASE)
        assert w.observe("r", LOAD_END, 500.0) == READY


class TestRegistry:
    def test_a_repeated_registration_keeps_the_first_start(self):
        w = ExpectedWaiter()
        w.register("r", 100.0, LOAD_END, BASE)
        w.register("r", 900.0, LOAD_END, BASE)
        assert w.get("r").started == 100.0

    def test_membership_and_ids(self):
        w = waiter()
        assert "r" in w
        assert w.request_ids() == ["r"]
        w.pop("r")
        assert "r" not in w
        assert w.pop("r") is None

    def test_an_unknown_request_is_not_held(self):
        assert waiter().observe("other", 0, 100.5) == FAILED
