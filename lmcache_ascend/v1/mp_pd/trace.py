# SPDX-License-Identifier: Apache-2.0
"""Latency tracing for the MP+PD critical path.

Enable it with ``pd_trace`` in ``kv_connector_extra_config``. When it is
off every method below is a no-op, so tracing changes no behavior. When it
is on, each process writes ``PDTRACE`` records, one per request for the
request's own timeline and one per step for work a step did.

The records go to the engine log, or to the file named by
``pd_trace_file`` (append mode, one line per record, flushed as written),
so that an INFO-level engine log stays clean. Every process of an engine
appends to that file and marks its start with a ``kind=start`` record. The
file is not truncated, so remove it before a run whose records should
stand alone. A record looks like::

    PDTRACE side=D role=sched kind=request req=chatcmpl-abc lookup_ms=1.2 ...
    PDTRACE side=P role=worker rank=0 kind=pd_send req=chatcmpl-abc ...

Each process only subtracts timestamps taken inside itself. Records from
different processes or nodes are therefore never combined by time: the
scheduler process reports what it waits for, each worker reports what it
executes, and the proxy reports its two HTTP legs. P and D give one request
different engine ids, so records are summarized per stage rather than
joined across nodes.

Records and where their times are measured:

``request`` (side=P, scheduler)
    L1 lookup, time to allocation, the wait for an L1 retrieve, queueing,
    compute through to the response, and the producer's total.
``request`` (side=D, scheduler)
    L1 lookup, time to allocation, the wait for KV to be loaded, queueing,
    the first decode step, and TTFT inside the decoder engine.
``l1_retrieve_submit`` / ``l1_retrieve_done`` (worker, P and D)
    Submitting an L1 retrieve, and how long until the server finished it.
``l1_store_submit`` (worker, P and D)
    Submitting an L1 store.
``pd_send`` (P worker)
    Gathering chunks out of the KV pool, the allocation handshake, the
    network write, and the whole send.
``pd_load`` (D worker)
    Landing arrived chunks into the KV pool.
``exp_wait`` (D scheduler, a concurrent proxy only)
    A request's wait for a PD transfer that was announced before it
    started: ``phase=begin`` when the wait begins, then ``phase=arrived``
    or ``phase=timeout`` when it ends, with ``wait_ms`` (the whole wait),
    ``first_ms`` (until the first chunk was seen), ``pd`` and ``need``
    (tokens). A begin without an end is a request that stopped waiting
    another way, such as being aborted.
``first_chunk`` / ``done`` (proxy)
    The prefill leg, the delay to the decoder's first chunk, the total.
    With ``--concurrent`` the decoder's delay counts from the moment
    both legs were sent, and only the ``done`` record has the prefill
    leg.

``examples/disagg_prefill/pd_trace_summary.py`` aggregates the records.
"""

# Standard
import os
import time
from typing import Any, Callable, Iterable, Optional

TRACE_PREFIX = "PDTRACE"


class RequestTracer:
    """Timestamps and values kept for each request in one process.

    The tracer is also the process's record writer: :meth:`emit` writes
    one ``PDTRACE`` record to ``path`` when one is given (opened in
    append mode, so every process of an engine can share one file), and
    to the engine log through ``log`` otherwise.
    """

    __slots__ = ("enabled", "_marks", "_values", "_sink", "_fallback")

    def __init__(
        self,
        enabled: bool,
        path: str = "",
        log: Optional[Callable[[str], None]] = None,
        warn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.enabled = enabled
        # request_id -> mark name -> perf_counter reading
        self._marks: dict[str, dict[str, float]] = {}
        self._values: dict[str, dict[str, Any]] = {}
        self._fallback = _log_sink(log)
        self._sink = self._fallback
        if enabled and path:
            try:
                self._sink = _file_sink(path)
            except OSError as exc:
                _log_sink(warn)(
                    f"PDTRACE file {path!r} cannot be opened ({exc}); "
                    "records go to the engine log"
                )

    def emit(self, **fields: Any) -> None:
        """Write one record; a no-op while tracing is disabled.

        A record that cannot be written to the file is sent to the
        engine log instead, and so is every later record of the process:
        tracing must never break the engine.
        """
        if not self.enabled:
            return
        line = trace_line(**fields)
        try:
            self._sink(line)
        except Exception:  # noqa: BLE001 - fall back to the log
            self._sink = self._fallback
            self._fallback(line)

    def mark(self, request_id: str, name: str) -> None:
        """Record the time of ``name``; the first record of a name wins."""
        if not self.enabled:
            return
        marks = self._marks.get(request_id)
        if marks is None:
            marks = self._marks[request_id] = {}
        marks.setdefault(name, time.perf_counter())

    def at(self, request_id: str, name: str) -> Optional[float]:
        """The time recorded for ``name``, or None."""
        return self._marks.get(request_id, {}).get(name)

    def has(self, request_id: str, name: str) -> bool:
        """Whether ``name`` was recorded for the request."""
        return name in self._marks.get(request_id, {})

    def ms(
        self, request_id: str, start: str, end: Optional[str] = None
    ) -> Optional[float]:
        """Milliseconds from mark ``start`` to mark ``end``.

        ``end`` omitted means "until now". None when ``start`` is missing
        or ``end`` was never recorded.
        """
        if not self.enabled:
            return None
        began = self.at(request_id, start)
        if began is None:
            return None
        finished = (
            time.perf_counter() if end is None else self.at(request_id, end)
        )
        if finished is None:
            return None
        return (finished - began) * 1000.0

    def set(self, request_id: str, name: str, value: Any) -> None:
        """Overwrite a named value."""
        if not self.enabled:
            return
        self._values.setdefault(request_id, {})[name] = value

    def set_once(self, request_id: str, name: str, value: Any) -> bool:
        """Set a named value only when absent; True when it was set."""
        if not self.enabled:
            return False
        values = self._values.setdefault(request_id, {})
        if name in values:
            return False
        values[name] = value
        return True

    def get(
        self, request_id: str, name: str, default: Any = None
    ) -> Any:
        """A named value, or ``default``."""
        return self._values.get(request_id, {}).get(name, default)

    def request_ids(self) -> list[str]:
        """Every request that has a mark or a value."""
        return list(self._marks) + [
            req_id for req_id in self._values if req_id not in self._marks
        ]

    def drop(self, request_id: str) -> None:
        """Forget a request (its record has been emitted or it ended)."""
        self._marks.pop(request_id, None)
        self._values.pop(request_id, None)


def _log_sink(log: Optional[Callable[[str], None]]) -> Callable[[str], None]:
    """A sink handing each record to ``log`` (a no-op without one)."""
    if log is None:
        return lambda line: None
    return log


def _file_sink(path: str) -> Callable[[str], None]:
    """A sink appending line-buffered records to ``path``.

    Raises OSError when the file cannot be opened. The ``kind=start``
    record tells runs (and processes) apart in a file that is only
    appended to.
    """
    handle = open(path, "a", encoding="utf-8", buffering=1)
    handle.write(
        trace_line(kind="start", pid=os.getpid(), time=time.time()) + "\n"
    )

    def write(line: str) -> None:
        handle.write(line + "\n")

    return write


def _format_value(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def trace_line(**fields: Any) -> str:
    """Format one record: ``PDTRACE key=value ...``.

    None is written as ``-``, floats with three decimals, booleans as 1
    or 0. Values may not contain spaces (records are split on them).
    """
    parts = [TRACE_PREFIX]
    for key, value in fields.items():
        parts.append(f"{key}={_format_value(value)}")
    return " ".join(parts)


def _parse_value(raw: str) -> Any:
    if raw == "-":
        return None
    for cast in (int, float):
        try:
            return cast(raw)
        except ValueError:
            continue
    return raw


def parse_trace_line(line: str) -> Optional[dict[str, Any]]:
    """Parse the ``PDTRACE`` record in ``line``; None when there is none."""
    tag = TRACE_PREFIX + " "
    start = line.find(tag)
    if start < 0:
        return None
    record: dict[str, Any] = {}
    for item in line[start + len(tag):].split():
        key, sep, raw = item.partition("=")
        if sep and key:
            record[key] = _parse_value(raw)
    return record


def _percentile(sorted_values: list[float], fraction: float) -> float:
    """Nearest-rank percentile of an already sorted, non-empty list."""
    rank = max(1, round(fraction * len(sorted_values)))
    return sorted_values[min(rank, len(sorted_values)) - 1]


def summarize(
    records: Iterable[dict[str, Any]], by_rank: bool = False
) -> list[tuple[tuple[str, ...], str, dict[str, float]]]:
    """Statistics of every ``*_ms`` field, grouped by record kind.

    Returns one row per (group, metric): the group key, the metric name
    and ``count``/``mean``/``p50``/``p90``/``max`` in milliseconds.
    """
    buckets: dict[tuple[str, ...], dict[str, list[float]]] = {}
    for record in records:
        group: tuple[str, ...] = (
            str(record.get("side")),
            str(record.get("role")),
            str(record.get("kind")),
        )
        if by_rank:
            group += (str(record.get("rank")),)
        metrics = buckets.setdefault(group, {})
        for key, value in record.items():
            is_time = key == "ms" or key.endswith("_ms")
            if is_time and isinstance(value, (int, float)):
                metrics.setdefault(key, []).append(float(value))
    rows: list[tuple[tuple[str, ...], str, dict[str, float]]] = []
    for group in sorted(buckets):
        for metric in sorted(buckets[group]):
            values = sorted(buckets[group][metric])
            rows.append(
                (
                    group,
                    metric,
                    {
                        "count": len(values),
                        "mean": sum(values) / len(values),
                        "p50": _percentile(values, 0.50),
                        "p90": _percentile(values, 0.90),
                        "max": values[-1],
                    },
                )
            )
    return rows


def format_summary(
    rows: Iterable[tuple[tuple[str, ...], str, dict[str, float]]]
) -> str:
    """Render :func:`summarize` rows as an aligned table (ms)."""
    header = (
        f"{'side':<5} {'role':<7} {'kind':<20} {'metric':<20} "
        f"{'n':>6} {'mean':>10} {'p50':>10} {'p90':>10} {'max':>10}"
    )
    lines = [header]
    for group, metric, stats in rows:
        name = " ".join(group[3:]) if len(group) > 3 else ""
        lines.append(
            f"{group[0]:<5} {group[1]:<7} {group[2]:<20} "
            f"{(metric + ' ' + name).rstrip():<20} {stats['count']:>6} "
            f"{stats['mean']:>10.3f} {stats['p50']:>10.3f} "
            f"{stats['p90']:>10.3f} {stats['max']:>10.3f}"
        )
    return "\n".join(lines)
