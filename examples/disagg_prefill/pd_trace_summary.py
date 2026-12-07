#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarize the ``PDTRACE`` latency records of an MP+PD run.

Reads one or more log files (standard input when none is given), keeps the
``PDTRACE`` records written with ``pd_trace`` enabled, and prints the
count, mean, p50, p90 and max of every ``*_ms`` field, grouped by side
(P / D / proxy), role and record kind. Times are milliseconds.

Example::

    python pd_trace_summary.py p.trace d.trace proxy.trace
    cat d.log | python pd_trace_summary.py --by-rank

``p.trace`` and ``d.trace`` are files named by ``pd_trace_file`` on the
two engines and ``proxy.trace`` the proxy's ``--trace-file``; a plain
engine log works as well when the records were left in it.

Each TP worker writes its own ``pd_send`` / ``pd_load`` records for the
same request; they are aggregated together unless ``--by-rank`` is given.
"""

# Standard
import argparse
import sys
from typing import Optional, Sequence

# First Party
from lmcache_ascend.v1.mp_pd.trace import (
    format_summary,
    parse_trace_line,
    summarize,
)


def read_lines(paths: Sequence[str]) -> list[str]:
    """Lines of every file in ``paths``, or of stdin when it is empty."""
    if not paths:
        return sys.stdin.readlines()
    lines: list[str] = []
    for path in paths:
        with open(path, encoding="utf-8", errors="replace") as handle:
            lines.extend(handle)
    return lines


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "logs", nargs="*", help="log files to read (stdin when omitted)"
    )
    parser.add_argument(
        "--by-rank",
        action="store_true",
        help="keep the TP ranks apart instead of aggregating them",
    )
    args = parser.parse_args(argv)
    records = [
        record
        for record in map(parse_trace_line, read_lines(args.logs))
        if record is not None
    ]
    table = format_summary(summarize(records, by_rank=args.by_rank))
    if table:
        print(table)
    else:
        print("No PDTRACE records found (is pd_trace enabled?)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
