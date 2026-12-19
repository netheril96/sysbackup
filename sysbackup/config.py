"""Strict TOML configuration loader for sysbackup."""

from __future__ import annotations

import posixpath
import tomllib
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import TypeIs
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sysbackup.domain import BackupConfig, ConfigError, RetentionPolicy

_TOP_LEVEL_TABLES = frozenset({"paths", "retention", "verify", "rsync"})
_PATHS_KEYS = frozenset({"source_root", "dest_root"})
_RETENTION_KEYS = frozenset({"daily", "weekly", "monthly", "timezone"})
_VERIFY_KEYS = frozenset({"weekday"})
_RSYNC_KEYS = frozenset({"excludes"})

_UTF8_BOM = b"\xef\xbb\xbf"


def _is_object_dict(value: object) -> TypeIs[dict[object, object]]:
    return isinstance(value, dict)


def _is_object_list(value: object) -> TypeIs[list[object]]:
    return isinstance(value, list)


def _require_table(
    doc: Mapping[str, object],
    table_name: str,
    expected_keys: frozenset[str],
) -> dict[str, object]:
    raw_table = doc[table_name]
    if not _is_object_dict(raw_table):
        raise ConfigError(f"[{table_name}] must be a TOML table")

    table: dict[str, object] = {}
    for key, value in raw_table.items():
        if not isinstance(key, str):
            raise ConfigError(f"[{table_name}] contains non-string key: {key!r}")
        table[key] = value

    missing = sorted(expected_keys - table.keys())
    if missing:
        raise ConfigError(f"[{table_name}] is missing required keys: {', '.join(missing)}")

    unknown = sorted(table.keys() - expected_keys)
    if unknown:
        raise ConfigError(f"[{table_name}] contains unknown keys: {', '.join(unknown)}")

    return table


def _require_str(table: Mapping[str, object], key: str, table_name: str) -> str:
    value = table[key]
    if not isinstance(value, str):
        raise ConfigError(f"[{table_name}].{key} must be a string, got {type(value).__name__}")
    return value


def _require_strict_int(table: Mapping[str, object], key: str, table_name: str) -> int:
    value = table[key]
    if isinstance(value, bool) or not isinstance(value, int) or type(value) is not int:
        raise ConfigError(
            f"[{table_name}].{key} must be an integer (not bool), got {value!r}"
        )
    return value


def _require_str_list(table: Mapping[str, object], key: str, table_name: str) -> tuple[str, ...]:
    value = table[key]
    if not _is_object_list(value):
        raise ConfigError(
            f"[{table_name}].{key} must be an array of strings, got {type(value).__name__}"
        )
    items: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str):
            raise ConfigError(
                f"[{table_name}].{key}[{idx}] must be a string, got {type(item).__name__}"
            )
        items.append(item)
    return tuple(items)


def _validate_raw_root_path(raw: str, *, label: str) -> Path:
    if "\x00" in raw or "\n" in raw or "\r" in raw:
        raise ConfigError(f"{label} contains forbidden NUL or newline characters: {raw!r}")
    if not raw.startswith("/"):
        raise ConfigError(f"{label} must be an absolute path, got {raw!r}")
    if raw.startswith("//"):
        raise ConfigError(f"{label} must not start with '//': {raw!r}")
    if ".." in PurePosixPath(raw).parts:
        raise ConfigError(f"{label} must not contain '..' traversal segments: {raw!r}")
    if posixpath.normpath(raw) != raw:
        raise ConfigError(f"{label} must be normalized: {raw!r}")
    return Path(raw)


def _parse_timezone(raw: str) -> ZoneInfo:
    if not raw or raw != raw.strip():
        raise ConfigError(f"[retention].timezone must be a non-empty IANA name, got {raw!r}")
    try:
        return ZoneInfo(raw)
    except (ZoneInfoNotFoundError, ValueError, KeyError, OSError) as exc:
        raise ConfigError(f"Invalid IANA timezone {raw!r}: {exc}") from exc


def parse_config_bytes(raw: bytes) -> BackupConfig:
    """Strictly parse UTF-8 TOML configuration bytes into a validated BackupConfig."""
    if raw.startswith(_UTF8_BOM):
        raise ConfigError("Config must not start with a UTF-8 BOM")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ConfigError(f"Config must be valid UTF-8: {exc}") from exc

    try:
        doc: dict[str, object] = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML syntax: {exc}") from exc

    missing_tables = sorted(_TOP_LEVEL_TABLES - doc.keys())
    if missing_tables:
        raise ConfigError(f"Missing required config tables: {', '.join(missing_tables)}")

    unknown_tables = sorted(doc.keys() - _TOP_LEVEL_TABLES)
    if unknown_tables:
        raise ConfigError(f"Unknown config tables: {', '.join(unknown_tables)}")

    paths_tbl = _require_table(doc, "paths", _PATHS_KEYS)
    retention_tbl = _require_table(doc, "retention", _RETENTION_KEYS)
    verify_tbl = _require_table(doc, "verify", _VERIFY_KEYS)
    rsync_tbl = _require_table(doc, "rsync", _RSYNC_KEYS)

    source_root = _validate_raw_root_path(
        _require_str(paths_tbl, "source_root", "paths"),
        label="[paths].source_root",
    )
    dest_root = _validate_raw_root_path(
        _require_str(paths_tbl, "dest_root", "paths"),
        label="[paths].dest_root",
    )

    retention = RetentionPolicy(
        daily=_require_strict_int(retention_tbl, "daily", "retention"),
        weekly=_require_strict_int(retention_tbl, "weekly", "retention"),
        monthly=_require_strict_int(retention_tbl, "monthly", "retention"),
    )
    tz = _parse_timezone(_require_str(retention_tbl, "timezone", "retention"))
    verify_weekday = _require_strict_int(verify_tbl, "weekday", "verify")
    excludes = _require_str_list(rsync_tbl, "excludes", "rsync")

    return BackupConfig(
        source_root=source_root,
        dest_root=dest_root,
        timezone=tz,
        retention=retention,
        verify_weekday=verify_weekday,
        excludes=excludes,
    )


def load_config(path: Path) -> BackupConfig:
    """Load and validate a TOML configuration file from disk."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"Failed to read config file {path}: {exc}") from exc
    return parse_config_bytes(raw)
