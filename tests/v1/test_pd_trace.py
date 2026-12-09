# SPDX-License-Identifier: Apache-2.0
"""Latency tracing of the MP+PD critical path (``pd_trace``).

CPU-only: exercises the per-request tracer, the record format, the parser
and the aggregation that ``pd_trace_summary.py`` relies on, with a
controlled clock so the numbers are exact.

Run:  pytest tests/v1/test_pd_trace.py -v
"""

# Standard
import importlib.util
from pathlib import Path

# Third Party
import pytest

# First Party
import lmcache_ascend.v1.mp_pd.trace as trace_module
from lmcache_ascend.v1.mp_pd.trace import (
    RequestTracer,
    format_summary,
    parse_trace_line,
    summarize,
    trace_line,
)


class FakeClock:
    """A ``perf_counter`` that only moves when told to."""

    def __init__(self):
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    fake = FakeClock()
    monkeypatch.setattr(trace_module.time, "perf_counter", fake)
    return fake


class TestRequestTracer:
    def test_disabled_tracer_keeps_nothing(self, clock):
        tracer = RequestTracer(False)
        tracer.mark("r", "seen")
        tracer.set("r", "ext", 5)
        assert tracer.has("r", "seen") is False
        assert tracer.at("r", "seen") is None
        assert tracer.ms("r", "seen") is None
        assert tracer.set_once("r", "k", 1) is False
        assert tracer.get("r", "ext") is None
        assert tracer.request_ids() == []

    def test_marks_measure_time_inside_one_process(self, clock):
        tracer = RequestTracer(True)
        tracer.mark("r", "seen")
        clock.advance(0.025)
        tracer.mark("r", "alloc")
        clock.advance(0.075)
        assert tracer.ms("r", "seen", "alloc") == pytest.approx(25.0)
        assert tracer.ms("r", "seen") == pytest.approx(100.0)

    def test_first_mark_wins(self, clock):
        tracer = RequestTracer(True)
        tracer.mark("r", "seen")
        first = tracer.at("r", "seen")
        clock.advance(1.0)
        tracer.mark("r", "seen")
        assert tracer.at("r", "seen") == first

    def test_missing_marks_give_no_duration(self, clock):
        tracer = RequestTracer(True)
        assert tracer.ms("r", "seen") is None
        tracer.mark("r", "seen")
        assert tracer.ms("r", "seen", "alloc") is None

    def test_values(self):
        tracer = RequestTracer(True)
        assert tracer.set_once("r", "sched_step", 3) is True
        assert tracer.set_once("r", "sched_step", 9) is False
        assert tracer.get("r", "sched_step") == 3
        tracer.set("r", "ext", 12)
        assert tracer.get("r", "ext") == 12
        assert tracer.get("r", "missing", "x") == "x"

    def test_request_ids_and_drop(self):
        tracer = RequestTracer(True)
        tracer.mark("a", "seen")
        tracer.set("b", "ext", 1)
        assert sorted(tracer.request_ids()) == ["a", "b"]
        tracer.drop("a")
        assert tracer.request_ids() == ["b"]
        tracer.drop("never-seen")


class TestRecordFormat:
    def test_values_are_written_without_spaces(self):
        line = trace_line(
            side="D",
            kind="request",
            req="chatcmpl-abc",
            lookup_ms=1.23456,
            tokens=26,
            stream=True,
            missing=None,
        )
        assert line == (
            "PDTRACE side=D kind=request req=chatcmpl-abc lookup_ms=1.235 "
            "tokens=26 stream=1 missing=-"
        )

    def test_parse_round_trip(self):
        record = parse_trace_line(
            "INFO 12-03 18:57:01 " + trace_line(side="P", n=3, x_ms=2.5, y=None)
        )
        assert record == {"side": "P", "n": 3, "x_ms": 2.5, "y": None}

    def test_lines_without_a_record_are_ignored(self):
        assert parse_trace_line("Engine 000: Avg prompt throughput") is None


class TestSummarize:
    def test_groups_and_statistics(self):
        records = [
            {"side": "D", "role": "sched", "kind": "request", "req": "a",
             "lookup_ms": 1.0, "ttft_ms": 10.0, "ext": 5},
            {"side": "D", "role": "sched", "kind": "request", "req": "b",
             "lookup_ms": 3.0, "ttft_ms": 30.0, "ext": 7},
            {"side": "D", "role": "sched", "kind": "request", "req": "c",
             "lookup_ms": 2.0, "ttft_ms": 20.0, "ext": 9},
            {"side": "P", "role": "worker", "kind": "pd_send", "req": "a",
             "ms": 4.0},
        ]
        rows = summarize(records)
        assert [(row[0], row[1]) for row in rows] == [
            (("D", "sched", "request"), "lookup_ms"),
            (("D", "sched", "request"), "ttft_ms"),
            (("P", "worker", "pd_send"), "ms"),
        ]
        stats = rows[0][2]
        assert stats["count"] == 3
        assert stats["mean"] == pytest.approx(2.0)
        assert stats["p50"] == pytest.approx(2.0)
        assert stats["p90"] == pytest.approx(3.0)
        assert stats["max"] == pytest.approx(3.0)

    def test_non_time_fields_are_not_statistics(self):
        rows = summarize(
            [{"side": "D", "role": "sched", "kind": "request", "ext": 5}]
        )
        assert rows == []

    def test_wait_records_summarize_only_their_two_times(self):
        base = {"side": "D", "role": "sched", "kind": "exp_wait"}
        records = [
            dict(base, req="a", phase="begin", need=384),
            dict(base, req="a", phase="arrived", wait_ms=312.0,
                 first_ms=280.0, pd=384, need=384),
            dict(base, req="b", phase="timeout", wait_ms=30000.0,
                 first_ms=None, pd=0, need=384),
        ]
        rows = summarize(records)
        assert [(row[0], row[1]) for row in rows] == [
            (("D", "sched", "exp_wait"), "first_ms"),
            (("D", "sched", "exp_wait"), "wait_ms"),
        ]
        # Only the arrived wait has a first-chunk time.
        assert rows[0][2]["count"] == 1
        assert rows[1][2]["count"] == 2

    def test_by_rank_keeps_ranks_apart(self):
        records = [
            {"side": "P", "role": "worker", "rank": 0, "kind": "pd_send",
             "ms": 1.0},
            {"side": "P", "role": "worker", "rank": 1, "kind": "pd_send",
             "ms": 3.0},
        ]
        assert len(summarize(records)) == 1
        assert len(summarize(records, by_rank=True)) == 2

    def test_table_has_a_header_and_one_line_per_metric(self):
        table = format_summary(
            summarize(
                [{"side": "P", "role": "worker", "rank": 2, "kind": "pd_send",
                  "ms": 1.0}]
            )
        )
        lines = table.splitlines()
        assert lines[0].split() == [
            "side", "role", "kind", "metric", "n", "mean", "p50", "p90", "max",
        ]
        assert len(lines) == 2
        assert "pd_send" in lines[1] and "ms" in lines[1]


class TestSummaryScript:
    def test_main_prints_the_table_for_a_log_file(self, tmp_path, capsys):
        script = (
            Path(__file__).resolve().parents[2]
            / "examples"
            / "disagg_prefill"
            / "pd_trace_summary.py"
        )
        spec = importlib.util.spec_from_file_location("pd_trace_summary", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        log = tmp_path / "d.log"
        log.write_text(
            "noise\n"
            + trace_line(
                side="D", role="sched", kind="request", req="a", ttft_ms=20.0
            )
            + "\n",
            encoding="utf-8",
        )
        assert module.main([str(log)]) == 0
        out = capsys.readouterr().out
        assert "ttft_ms" in out and "20.000" in out


class TestRecordSink:
    def test_records_go_to_a_file_when_a_path_is_given(self, tmp_path):
        path = tmp_path / "p.trace"
        logged = []
        tracer = RequestTracer(True, str(path), logged.append)
        tracer.emit(side="P", kind="pd_send", ms=1.5)
        assert logged == []
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines[0].startswith("PDTRACE kind=start pid=")
        assert lines[1] == "PDTRACE side=P kind=pd_send ms=1.500"

    def test_records_go_to_the_log_without_a_path(self):
        logged = []
        tracer = RequestTracer(True, "", logged.append)
        tracer.emit(side="D", kind="request")
        assert logged == ["PDTRACE side=D kind=request"]

    def test_unopenable_file_falls_back_to_the_log(self, tmp_path):
        logged, warned = [], []
        tracer = RequestTracer(
            True,
            str(tmp_path / "missing-dir" / "x.trace"),
            logged.append,
            warned.append,
        )
        tracer.emit(side="D", kind="request")
        assert logged == ["PDTRACE side=D kind=request"]
        assert len(warned) == 1 and "cannot be opened" in warned[0]

    def test_disabled_tracer_writes_nothing_and_opens_no_file(self, tmp_path):
        path = tmp_path / "p.trace"
        logged = []
        tracer = RequestTracer(False, str(path), logged.append)
        tracer.emit(side="P", kind="pd_send")
        assert logged == [] and not path.exists()

    def test_a_failing_file_falls_back_to_the_log(self, tmp_path):
        logged = []
        tracer = RequestTracer(True, str(tmp_path / "p.trace"), logged.append)

        def broken(line: str) -> None:
            raise OSError("disk full")

        tracer._sink = broken
        tracer.emit(side="P", kind="pd_send")
        tracer.emit(side="P", kind="pd_load")
        assert logged == [
            "PDTRACE side=P kind=pd_send",
            "PDTRACE side=P kind=pd_load",
        ]
