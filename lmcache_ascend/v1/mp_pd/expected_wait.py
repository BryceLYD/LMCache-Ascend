# SPDX-License-Identifier: Apache-2.0
"""Waits for PD transfers that the proxy announced before they started.

With the sequential proxy a decode request reaches the decoder only after
the producer's synchronous send, so every chunk is already in the receive
buffer at the first lookup. A concurrent proxy sends both legs at once and
marks the decode request (``kv_transfer_params.pd_expected``). The decoder
then reserves the request's blocks before anything has arrived, so that its
L1 retrieve starts while the producer is still computing, and keeps the
request waiting until the announced transfer has arrived.

:class:`ExpectedWaiter` keeps that per-request progress for the scheduler
and decides, from what has arrived so far, whether to keep waiting, to
load, or to give up and recompute. It holds no vLLM or connector state, so
the policy is unit-testable on CPU.
"""

# Standard
from dataclasses import dataclass, field
from typing import Optional

WAITING = "waiting"
READY = "ready"
FAILED = "failed"


@dataclass
class ExpectedWait:
    """Progress of one request's announced transfer."""

    started: float  # when the request reached the decoder
    load_end: int  # token position the transfer must reach
    base: int  # first token position that must come over PD
    reached: int = 0  # union end of the arrived chunks, counted from base
    last_progress: float = 0.0
    transfer_started: bool = False
    first_arrival: Optional[float] = None  # when the first chunk was seen


@dataclass
class ExpectedWaiter:
    """Per-request waits, bounded by two timeouts.

    ``start_timeout`` bounds the wait for the first chunk: the producer has
    to finish its prefill first. ``stall_timeout`` bounds a pause after
    chunks started arriving.
    """

    start_timeout: float = 30.0
    stall_timeout: float = 10.0
    _waits: dict[str, ExpectedWait] = field(default_factory=dict)

    def register(
        self, request_id: str, now: float, load_end: int, base: int
    ) -> None:
        """Start waiting for a request.

        A repeated call keeps the first start time, so a request that vLLM
        looks up again is not given a new budget.
        """
        if request_id in self._waits:
            return
        self._waits[request_id] = ExpectedWait(
            started=now, load_end=load_end, base=base, last_progress=now
        )

    def __contains__(self, request_id: str) -> bool:
        return request_id in self._waits

    def request_ids(self) -> list[str]:
        """Every request being waited for."""
        return list(self._waits)

    def get(self, request_id: str) -> Optional[ExpectedWait]:
        """A request's progress, or None when it is not waited for."""
        return self._waits.get(request_id)

    def pop(self, request_id: str) -> Optional[ExpectedWait]:
        """Stop waiting for a request and return its progress."""
        return self._waits.pop(request_id, None)

    def observe(self, request_id: str, reached: int, now: float) -> str:
        """Record how far the arrived chunks reach and decide.

        ``reached`` is the union end of the chunks that arrived for the
        request. Returns ``READY`` once it reaches the announced end,
        ``FAILED`` once a timeout ran out, else ``WAITING``. A request
        that is not waited for is reported as ``FAILED``: nothing holds it.
        """
        wait = self._waits.get(request_id)
        if wait is None:
            return FAILED
        if reached > wait.reached:
            wait.reached = reached
            wait.last_progress = now
        if wait.reached > wait.base:
            wait.transfer_started = True
            if wait.first_arrival is None:
                wait.first_arrival = now
        if wait.reached >= wait.load_end:
            return READY
        if (
            not wait.transfer_started
            and now - wait.started >= self.start_timeout
        ):
            return FAILED
        if (
            wait.transfer_started
            and now - wait.last_progress >= self.stall_timeout
        ):
            return FAILED
        return WAITING


def wait_record(wait: ExpectedWait, state: str, now: float) -> dict:
    """Fields of the trace record for an announced wait that has ended.

    ``state`` is what :meth:`ExpectedWaiter.observe` returned for its
    last observation and ``now`` the clock reading of that call.
    ``wait_ms`` is how long the request waited and ``first_ms`` how long
    until its first chunk was seen (None when none was). ``pd`` counts
    the tokens that arrived over the announced range and ``need`` the
    tokens that range holds.
    """
    arrived = min(wait.reached, wait.load_end) - wait.base
    first = wait.first_arrival
    return {
        "phase": "arrived" if state == READY else "timeout",
        "wait_ms": (now - wait.started) * 1000.0,
        "first_ms": None if first is None else (first - wait.started) * 1000.0,
        "pd": max(0, arrived),
        "need": wait.load_end - wait.base,
    }
