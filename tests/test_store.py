"""Unit tests for the manager's in-memory sqlite metrics store."""

from __future__ import annotations

from datetime import datetime, timezone

from oumigo.service.manager.control.store import MetricStore
from oumigo.protocol.messages import MetricPoint


# "Now" for tests whose points are dated 2026-07-19: the store prunes anything older than
# its retention, so without a pinned clock these fixtures expire as the calendar moves on.
NOW = datetime(2026, 7, 19, 0, 1, 0, tzinfo=timezone.utc)


def _pt(ts: str, metric: str, value: float) -> MetricPoint:
    return MetricPoint(timestamp=ts, metric=metric, value=value)


def test_ingest_and_latest_per_node() -> None:
    store = MetricStore()
    store.ingest("nodeA", [_pt("2026-07-19 00:00:05", "worker:cpu_util_pct", 10.0)], now=NOW)
    store.ingest("nodeA", [_pt("2026-07-19 00:00:10", "worker:cpu_util_pct", 20.0)], now=NOW)
    store.ingest("nodeB", [_pt("2026-07-19 00:00:05", "worker:cpu_util_pct", 5.0)], now=NOW)

    latest = store.latest_per_node()
    assert [r["node_id"] for r in latest] == ["nodeA", "nodeB"]  # ordered by node_id
    # nodeA's newest slot wins.
    assert latest[0]["timestamp"] == "2026-07-19 00:00:10"
    assert latest[0]["metrics"]["worker:cpu_util_pct"] == 20.0
    assert latest[1]["timestamp"] == "2026-07-19 00:00:05"


def test_ingest_is_idempotent_upsert() -> None:
    store = MetricStore()
    key = ("2026-07-19 00:00:05", "worker:cpu_util_pct")
    store.ingest("nodeA", [_pt(*key, 10.0)], now=NOW)
    store.ingest("nodeA", [_pt(*key, 42.0)], now=NOW)  # same (node, metric, ts) -> overwrite
    assert store.count() == 1
    assert store.latest_per_node()[0]["metrics"]["worker:cpu_util_pct"] == 42.0


def test_retention_prunes_older_than_two_hours_by_default() -> None:
    store = MetricStore()
    now = datetime(2026, 7, 20, 0, 0, 0, tzinfo=timezone.utc)
    # One point 3 h old (should be pruned), one 1 h old (should stay).
    store.ingest("nodeA", [_pt("2026-07-19 21:00:00", "worker:cpu_util_pct", 1.0)], now=now)
    store.ingest("nodeA", [_pt("2026-07-19 23:00:00", "worker:cpu_util_pct", 2.0)], now=now)
    assert store.count() == 1
    latest = store.latest_per_node()
    assert latest[0]["timestamp"] == "2026-07-19 23:00:00"


def test_retention_is_settable() -> None:
    store = MetricStore(retention_s=24 * 3600)
    now = datetime(2026, 7, 20, 0, 0, 0, tzinfo=timezone.utc)
    store.ingest("nodeA", [_pt("2026-07-18 23:00:00", "worker:cpu_util_pct", 1.0)], now=now)
    store.ingest("nodeA", [_pt("2026-07-19 21:00:00", "worker:cpu_util_pct", 2.0)], now=now)
    assert store.count() == 1  # 25 h old is gone, 3 h old stays


def test_default_keep_stores_what_the_console_reads_and_drops_the_rest() -> None:
    store = MetricStore()
    ts = "2026-07-19 00:00:05"
    kept = ["worker:cpu_util_pct", "worker:start_timestamp", "gpu:#0_util_pct",
            "gpu:#1_vram_used_bytes", "vllm:start_timestamp", "vllm:prompt_tokens_total",
            "vllm:generation_tokens_total"]
    dropped = ["vllm:e2e_request_latency_seconds_median", "vllm:request_queue_time_seconds_mean",
               "vllm:num_requests_running", "vllm:prompt_tokens_total_extra"]
    written = store.ingest("nodeA", [_pt(ts, m, 1.0) for m in kept + dropped], now=NOW)
    assert written == len(kept)  # dropped points are not counted
    assert sorted(store.latest_per_node()[0]["metrics"]) == sorted(kept)


def test_keep_list_takes_names_and_prefixes() -> None:
    store = MetricStore(keep=["vllm:num_requests_per_minute", "gpu:#0_*"])
    ts = "2026-07-19 00:00:05"
    store.ingest("nodeA", [_pt(ts, m, 1.0) for m in (
        "vllm:num_requests_per_minute", "vllm:num_requests_per_minute_x",
        "gpu:#0_util_pct", "gpu:#1_util_pct", "worker:cpu_util_pct")], now=NOW)
    assert sorted(store.latest_per_node()[0]["metrics"]) == [
        "gpu:#0_util_pct", "vllm:num_requests_per_minute"]


def test_keep_star_stores_every_metric() -> None:
    store = MetricStore(keep=["*"])
    store.ingest("nodeA", [_pt("2026-07-19 00:00:05", "anything:at_all", 1.0)], now=NOW)
    assert store.count() == 1


def test_a_batch_of_only_dropped_metrics_still_prunes() -> None:
    store = MetricStore()
    now = datetime(2026, 7, 20, 0, 0, 0, tzinfo=timezone.utc)
    store.ingest("nodeA", [_pt("2026-07-19 21:30:00", "worker:cpu_util_pct", 1.0)],
                 now=datetime(2026, 7, 19, 22, 0, 0, tzinfo=timezone.utc))
    assert store.count() == 1
    assert store.ingest("nodeA", [_pt("2026-07-19 23:59:55", "vllm:other", 1.0)], now=now) == 0
    assert store.count() == 0


def test_latest_per_node_returns_all_metrics_of_the_slot() -> None:
    store = MetricStore()
    ts = "2026-07-19 00:00:05"
    store.ingest(
        "nodeA",
        [
            _pt(ts, "worker:cpu_util_pct", 42.0),
            _pt(ts, "worker:mem_used_bytes", 1000.0),
            _pt(ts, "worker:mem_used_pct", 3.0),
        ],
        now=NOW,
    )
    metrics = store.latest_per_node()[0]["metrics"]
    assert set(metrics) == {"worker:cpu_util_pct", "worker:mem_used_bytes", "worker:mem_used_pct"}


def test_empty_store_has_no_nodes() -> None:
    assert MetricStore().latest_per_node() == []
