"""Per-connection usage: dc_connection_stats() counts only the calling connection's requests."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import duckdb
import pytest
from conftest import Stub, connect

QUESTIONS = json.dumps({"p": {"type": "noul", "instructions": "p"}})
COUNTED = (
    "requests",
    "items",
    "cache_hits",
    "retries",
    "errors",
    "input_tokens",
    "output_tokens",
)


def usage(con: duckdb.DuckDBPyConnection, system: str = "system_one") -> dict[str, Any]:
    cursor = con.execute("SELECT * FROM dc_connection_stats() WHERE system = ?", [system])
    names = [column[0] for column in cursor.description or []]
    row = cursor.fetchone()
    assert row is not None
    return dict(zip(names, row))


def process_usage(con: duckdb.DuckDBPyConnection, system: str = "system_one") -> dict[str, Any]:
    cursor = con.execute("SELECT * FROM dc_stats() WHERE system = ?", [system])
    names = [column[0] for column in cursor.description or []]
    row = cursor.fetchone()
    assert row is not None
    return dict(zip(names, row))


def counted(stats: dict[str, Any]) -> tuple[int, ...]:
    return tuple(stats[name] for name in COUNTED)


def stream(con: duckdb.DuckDBPyConnection, count: int, evidence: str = "{'i':i}") -> int:
    con.execute("SET dc_system_one_batch_size=100")
    con.execute("SET dc_system_one_max_request_bytes=1048576")
    rows = con.execute(
        f"SELECT * FROM system_one_stream((SELECT i, {evidence}, '{QUESTIONS}'::JSON FROM range({count}) t(i)))"
    ).fetchall()
    return len(rows)


def test_same_columns_as_dc_stats_and_zero_before_any_call(db: duckdb.DuckDBPyConnection, stub: Stub) -> None:
    process = db.execute("SELECT * FROM dc_stats()")
    connection = db.execute("SELECT * FROM dc_connection_stats() ORDER BY system")
    assert [c[0] for c in connection.description or []] == [c[0] for c in process.description or []]
    rows = connection.fetchall()
    assert [row[0] for row in rows] == ["system_one", "system_two"]
    assert all(value == 0 for row in rows for value in row[1:])
    assert not stub.calls


def test_many_queries_add_up_to_one_total(db: duckdb.DuckDBPyConnection, stub: Stub) -> None:
    db.execute("SELECT system_one_noul({'i':i},'usage') FROM range(3) t(i)").fetchall()
    db.execute('SELECT system_one_choice(\'x\',\'route?\',\'{"a":"alpha","b":"beta"}\'::JSON)').fetchall()
    assert stream(db, 250) == 250
    stats = usage(db)
    # 1 batched scalar request + 1 choice request + 3 stream requests (100, 100, 50).
    assert counted(stats) == (5, 254, 0, 0, 0, 50, 25)
    assert stats["request_bytes"] > 0 and stats["response_bytes"] > 0
    assert stats["total_latency_ms"] >= stats["max_latency_ms"] > 0
    assert len(stub.calls) == 5
    assert counted(usage(db, "system_two")) == (0,) * len(COUNTED)


def test_connections_count_separately_while_running_at_once(db: duckdb.DuckDBPyConnection, stub: Stub) -> None:
    other = connect(stub)
    try:
        stub.delay = 0.05
        process_before = process_usage(db)
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(stream, db, 300)
            second = pool.submit(stream, other, 500)
            assert (first.result(), second.result()) == (300, 500)
        assert counted(usage(db)) == (3, 300, 0, 0, 0, 30, 15)
        assert counted(usage(other)) == (5, 500, 0, 0, 0, 50, 25)
        process_after = process_usage(db)
        assert tuple(process_after[n] - process_before[n] for n in COUNTED) == (8, 800, 0, 0, 0, 80, 40)
        assert stub.peak >= 2
    finally:
        other.close()


def test_cursor_is_its_own_connection(db: duckdb.DuckDBPyConnection, stub: Stub) -> None:
    db.execute("SELECT system_one_noul('x','p')").fetchall()
    cursor = db.cursor()
    try:
        assert counted(usage(cursor)) == (0,) * len(COUNTED)
    finally:
        cursor.close()
    assert usage(db)["requests"] == 1


def test_coalesced_duplicates_count_as_cache_hits(db: duckdb.DuckDBPyConnection, stub: Stub) -> None:
    assert stream(db, 100, "{'i':i%7}") == 100
    stats = usage(db)
    assert stats["cache_hits"] == 93
    assert stats["items"] == 7 and stats["requests"] == len(stub.calls) == 1


def test_retries_count_on_the_connection(db: duckdb.DuckDBPyConnection, stub: Stub) -> None:
    db.execute("SET dc_system_one_retry_base_ms=1")
    db.execute("SET dc_system_one_retry_max_delay_ms=1")
    stub.status_sequence = [429, 503, 200]
    stub.retry_after = "0"
    db.execute("SELECT system_one_noul('x','p')").fetchall()
    assert counted(usage(db)) == (1, 1, 0, 2, 0, 10, 5)


def test_failed_request_counts_an_error_and_no_tokens(db: duckdb.DuckDBPyConnection, stub: Stub) -> None:
    stub.status = 400
    with pytest.raises(duckdb.Error, match="400"):
        db.execute("SELECT system_one_noul('x','p')").fetchall()
    assert counted(usage(db)) == (1, 1, 0, 0, 1, 0, 0)


STREAM_80 = f"SELECT * FROM system_one_stream((SELECT i, {{'i':i}}, '{QUESTIONS}'::JSON FROM range(80) t(i)))"
SCALAR_80 = "SELECT system_one_noul({'i':i},'p') FROM range(80) t(i)"


@pytest.mark.parametrize("sql", [STREAM_80, SCALAR_80], ids=["stream", "scalar"])
def test_requests_in_flight_when_another_fails_still_count(db: duckdb.DuckDBPyConnection, stub: Stub, sql: str) -> None:
    """The provider has already done the work of every request that was sent, so each reply is read and counted."""
    db.execute("SET dc_system_one_batch_size=10")
    db.execute("SET dc_system_one_concurrency=4")
    # Four of the eight requests are sent; the first to arrive fails well before the other three reply.
    stub.status_sequence = [400]
    stub.delay_sequence = [0.2]
    stub.delay = 0.6
    with pytest.raises(duckdb.Error, match="HTTP status 400"):
        db.execute(sql).fetchall()
    # The queued four are never sent.
    assert len(stub.calls) == 4
    assert counted(usage(db)) == (4, 40, 0, 0, 1, 30, 15)


def test_requests_in_flight_when_a_later_row_is_rejected_still_count(db: duckdb.DuckDBPyConnection, stub: Stub) -> None:
    """The last row is refused before it is sent, while the stream's earlier request is still waiting for its reply."""
    db.execute("SET dc_system_one_batch_size=10")
    stub.delay = 0.4
    evidence = "CASE WHEN i < 10 THEN 'row ' || i ELSE repeat('x', 2000000) END"
    with pytest.raises(duckdb.Error, match="byte budget"):
        stream_of = f"SELECT i, {evidence}, '{QUESTIONS}'::JSON FROM range(11) t(i)"
        db.execute(f"SELECT * FROM system_one_stream(({stream_of}))").fetchall()
    assert len(stub.calls) == 1
    assert counted(usage(db)) == (1, 10, 0, 0, 0, 10, 5)


@pytest.mark.parametrize("sql", [STREAM_80, SCALAR_80], ids=["stream", "scalar"])
@pytest.mark.parametrize("retry_after", [None, "0"], ids=["backoff", "zero-delay"])
def test_a_failure_stops_retries_of_other_requests(
    db: duckdb.DuckDBPyConnection, stub: Stub, sql: str, retry_after: str | None
) -> None:
    """The 400 arrives first; the three 503s that follow must not be retried, even with no delay to wait out."""
    db.execute("SET dc_system_one_batch_size=10")
    db.execute("SET dc_system_one_concurrency=4")
    stub.status_sequence = [400, 503, 503, 503]
    stub.delay_sequence = [0.2, 0.4, 0.4, 0.4]
    stub.retry_after = retry_after
    with pytest.raises(duckdb.Error, match="HTTP status 400"):
        db.execute(sql).fetchall()
    assert len(stub.calls) == 4
    stats = usage(db)
    # A retry counts only once it is sent.
    assert (stats["requests"], stats["retries"], stats["errors"]) == (4, 0, 1)
    assert (stats["input_tokens"], stats["output_tokens"]) == (0, 0)


@pytest.mark.parametrize("sql", [STREAM_80, SCALAR_80], ids=["stream", "scalar"])
def test_cancelling_the_query_does_not_wait_for_replies(db: duckdb.DuckDBPyConnection, stub: Stub, sql: str) -> None:
    db.execute("SET dc_system_one_batch_size=10")
    stub.delay = 5
    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(lambda: db.execute(sql).fetchall())
        deadline = time.monotonic() + 10
        while not stub.calls and time.monotonic() < deadline:
            time.sleep(0.01)
        assert stub.calls
        interrupted = time.monotonic()
        db.interrupt()
        with pytest.raises(duckdb.Error):
            task.result(timeout=10)
        assert time.monotonic() - interrupted < 3


def test_system_two_usage_is_kept_apart(db: duckdb.DuckDBPyConnection, stub: Stub) -> None:
    assert db.execute("SELECT (system_two_generate('evidence', 'instruction')).value").fetchone() == (
        "instruction | evidence",
    )
    assert counted(usage(db, "system_two")) == (1, 1, 0, 0, 0, 12, 7)
    assert counted(usage(db)) == (0,) * len(COUNTED)
