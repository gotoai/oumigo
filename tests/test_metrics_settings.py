"""The manager config's `metrics` block: the store's retention and kept metrics."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from oumigo.service.manager.control.store import DEFAULT_KEEP, RETENTION_S, MetricStore
from oumigo.service.manager.settings import get_metrics

EXAMPLES = Path(__file__).resolve().parent.parent / "config_examples"


def test_defaults_without_a_metrics_block() -> None:
    assert get_metrics({}) == (RETENTION_S, list(DEFAULT_KEEP))
    assert get_metrics({"metrics": None}) == (RETENTION_S, list(DEFAULT_KEEP))
    assert RETENTION_S == 2 * 3600


def test_retention_hours_and_keep_are_read() -> None:
    retention_s, keep = get_metrics(
        {"metrics": {"retention_hours": 0.5, "keep": ["gpu:*", "vllm:start_timestamp"]}})
    assert retention_s == 1800
    assert keep == ["gpu:*", "vllm:start_timestamp"]
    store = MetricStore(retention_s, keep)
    assert store.keeps("gpu:#0_util_pct") and store.keeps("vllm:start_timestamp")
    assert not store.keeps("worker:cpu_util_pct")


def test_each_key_defaults_on_its_own() -> None:
    assert get_metrics({"metrics": {"retention_hours": 6}}) == (6 * 3600, list(DEFAULT_KEEP))
    assert get_metrics({"metrics": {"keep": ["*"]}}) == (RETENTION_S, ["*"])


@pytest.mark.parametrize("hours", [0, -1, "2", True])
def test_bad_retention_is_refused(hours: object) -> None:
    with pytest.raises(ValueError, match="metrics.retention_hours"):
        get_metrics({"metrics": {"retention_hours": hours}})


@pytest.mark.parametrize("keep", [[], "worker:*", ["gpu:*_pct"], [""], [7]])
def test_bad_keep_is_refused(keep: object) -> None:
    with pytest.raises(ValueError, match="metrics.keep"):
        get_metrics({"metrics": {"keep": keep}})


@pytest.mark.parametrize("name", ["manager_CUSTOM_vps.yaml", "manager_LAN.yaml"])
def test_config_examples_show_the_defaults(name: str) -> None:
    config = yaml.safe_load((EXAMPLES / name).read_text(encoding="utf-8"))
    assert get_metrics(config) == (RETENTION_S, list(DEFAULT_KEEP))
