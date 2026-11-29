"""Minimal manager-config loading (seed of the future ManagerSettings).

Reads the single manager config file (``manager.yaml`` by convention) as a plain
dict. This is a stepping stone: it will be replaced by a validated pydantic
``ManagerSettings`` (with pydantic-settings for env / .env). For now it exposes
only the few fields the manager currently uses.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from oumigo.config.catalog import FleetCatalog, Profile

DEFAULT_PROVIDER = "LAN"
DEFAULT_DATA_PLANE_HOST = "0.0.0.0"  # noqa: S104 - bind all interfaces so LAN clients reach the router
DEFAULT_DATA_PLANE_PORT = 7012
DEFAULT_VLLM_PORT = 7001

DEFAULT_DASHBOARD_HOST = "127.0.0.1"  # the web console binds loopback only (SSH tunnel)
DEFAULT_DASHBOARD_PORT = 7080  # 7070 is commonly taken (AnyDesk); reporting plane uses 7080

DEFAULT_TRUSTED_PROXIES = ["127.0.0.1"]  # whose X-Forwarded-For is believed (nginx on the host)
DEFAULT_TUNNEL_POOL_SPARE = 1  # tunnel connections kept beyond a worker's capacity


def load_manager_yaml(config_file: Path | None) -> dict:
    """Load the manager config file, or ``{}`` if absent."""
    if config_file is None:
        return {}
    path = Path(config_file)
    if not path.is_file():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def get_provider_name(config: dict) -> str:
    """The configured provider name, defaulting to LAN."""
    return str(config.get("provider", DEFAULT_PROVIDER))


def get_data_plane(config: dict) -> tuple[str, int]:
    """The data-plane (router) bind host/port from the `data_plane` block."""
    dp = config.get("data_plane") or {}
    return (
        str(dp.get("host", DEFAULT_DATA_PLANE_HOST)),
        int(dp.get("port", DEFAULT_DATA_PLANE_PORT)),
    )


def get_client_auth(config: dict) -> bool:
    """Whether the router requires a client API key (`data_plane.client_auth`).

    Default: on under provider CUSTOM, off under LAN. CUSTOM cannot turn it off — the
    manager can't see whether a proxy exposes the router (see `posture.check_posture`).
    """
    dp = config.get("data_plane") or {}
    value = dp.get("client_auth")
    if value is None:
        return get_provider_name(config).upper() == "CUSTOM"
    return bool(value)


def get_control_tls(config: dict) -> tuple[str, str] | None:
    """Built-in TLS for the control plane: (cert_file, key_file), or None (plain HTTP).

    Optional — the normal deployment terminates TLS in nginx and binds the control
    plane to loopback. Both files must be given together.
    """
    cp = config.get("control_plane") or {}
    cert, key = cp.get("tls_cert_file"), cp.get("tls_key_file")
    if not cert and not key:
        return None
    if not (cert and key):
        raise ValueError("control_plane.tls_cert_file and tls_key_file must be set together")
    return str(Path(cert).expanduser()), str(Path(key).expanduser())


def get_trusted_proxies(config: dict) -> list[str]:
    """Proxy addresses whose X-Forwarded-For the control plane believes (default: loopback)."""
    cp = config.get("control_plane") or {}
    proxies = cp.get("trusted_proxies")
    if proxies is None:
        return list(DEFAULT_TRUSTED_PROXIES)
    return [str(p) for p in proxies]


def get_tunnel(config: dict) -> tuple[bool, int]:
    """(enabled, pool_spare) from the `tunnel` block. On by default under every provider —
    each worker opts in with `WK_TRANSPORT=tunnel`; `enabled: false` refuses them."""
    tb = config.get("tunnel") or {}
    return bool(tb.get("enabled", True)), max(0, int(tb.get("pool_spare", DEFAULT_TUNNEL_POOL_SPARE)))


def get_metrics(config: dict) -> tuple[float, list[str]]:
    """(retention in seconds, metrics to keep) for the manager's metrics store, from the
    `metrics` block: `retention_hours` and `keep`.

    The store is in the manager's memory, so both bound it: points older than the
    retention are deleted, and a reported metric that `keep` doesn't name is dropped.
    A `keep` entry is a metric name, or a prefix ending in `*` (`gpu:*`). Defaults:
    2 hours, and the metrics the web console and the `metrics` command read.
    """
    from oumigo.service.manager.control.store import DEFAULT_KEEP, RETENTION_S

    block = config.get("metrics") or {}
    hours = block.get("retention_hours")
    retention_s = float(RETENTION_S)
    if hours is not None:
        if isinstance(hours, bool) or not isinstance(hours, (int, float)) or hours <= 0:
            raise ValueError(
                f"metrics.retention_hours must be a positive number of hours, got {hours!r}")
        retention_s = float(hours) * 3600
    keep = block.get("keep")
    if keep is None:
        return retention_s, list(DEFAULT_KEEP)
    if not isinstance(keep, list) or not keep:
        raise ValueError("metrics.keep must be a non-empty list of metric names")
    for entry in keep:
        if not isinstance(entry, str) or not entry or "*" in entry[:-1]:
            raise ValueError(
                f"metrics.keep entry {entry!r}: give a metric name, or a prefix ending "
                "in * (for example gpu:*)")
    return retention_s, list(keep)


def get_worker_allowlist(config: dict) -> list[str] | None:
    """Worker source-IP allowlist (addresses / CIDR ranges), or None when switched off."""
    wl = config.get("worker_allowlist") or {}
    if not wl.get("enabled", False):
        return None
    return [str(a) for a in (wl.get("addresses") or [])]


def get_auth_state_dir(config: dict) -> Path | None:
    """Where the manager keeps its auth state (join tokens, signing secret, revocations).
    None means the default state directory."""
    auth = config.get("auth") or {}
    path = auth.get("state_dir")
    return Path(path).expanduser() if path else None


def get_agent_defaults(config: dict, profile: Profile | None = None) -> dict[str, float | None]:
    """Client-side agent defaults, served to clients: the profile's `agent:` if it has
    one, else the manager's `agent:` block. `profile` defaults to the fleet's default.

    These bind the *inference client* (`oumigo.api.agent`), not the manager or the
    workers — but they are fleet policy ("how long may one turn take against this
    model?"), so the fleet declares them and the router hands them out at
    `GET /agent-defaults`. A client that passes its own values explicitly ignores
    these; an unreachable manager just means no timeout, as before.

    Both are seconds; absent or `null` means no limit.
    """
    if profile is None:
        profile = get_catalog(config).default_profile
    if profile is not None and profile.agent is not None:
        return profile.agent.model_dump()
    return get_fleet_agent_defaults(config)


def get_fleet_agent_defaults(config: dict) -> dict[str, float | None]:
    """The manager's own `agent:` block: the fallback for profiles without `agent:`."""
    block = config.get("agent") or {}
    return {
        "turn_timeout": _opt_seconds(block.get("turn_timeout"), "agent.turn_timeout"),
        "stall_timeout": _opt_seconds(block.get("stall_timeout"), "agent.stall_timeout"),
    }


def _opt_seconds(value: object, field: str) -> float | None:
    if value is None:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be a number of seconds, got {value!r}") from None
    if seconds <= 0:
        raise ValueError(f"{field} must be positive, got {seconds}")
    return seconds


def get_dashboard(config: dict) -> tuple[bool, str, int]:
    """The web console's enabled flag + bind host/port from `dashboard`.

    Bundled with the manager and on by default; `dashboard.enabled: false` is an
    escape hatch (e.g. a port conflict). Host/port default to 127.0.0.1:7080. The
    console binds loopback only, on any provider: it is reached through an SSH tunnel.
    Raises ValueError for another bind address.
    """
    from oumigo.service.manager.posture import is_loopback

    db = config.get("dashboard") or {}
    enabled = bool(db.get("enabled", True))
    host = str(db.get("host", DEFAULT_DASHBOARD_HOST))
    if enabled and not is_loopback(host):
        raise ValueError(
            f"dashboard.host is {host!r}: the web console binds loopback only. Set it to "
            "127.0.0.1 and reach the console through an SSH tunnel "
            "(ssh -L 7080:127.0.0.1:7080 <manager host>), or set dashboard.enabled: false")
    return enabled, host, int(db.get("port", DEFAULT_DASHBOARD_PORT))


def get_catalog(config: dict) -> FleetCatalog:
    """The profiles this fleet allows and its default (the required `catalog:` block).

    Raises `CatalogError` (a ValueError) for a missing or invalid `catalog:` block or
    profile.
    """
    return FleetCatalog.from_config(config)


def get_vllm_port(config: dict) -> int:
    """The backend port workers prefer (`worker.vllm_port`); each picks a free one."""
    worker = config.get("worker") or {}
    return int(worker.get("vllm_port", DEFAULT_VLLM_PORT))
