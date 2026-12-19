"""Atomic schema-versioned persistence for weekly dpkg --verify state."""

from __future__ import annotations

import contextlib
import json
import os
import re
import stat
import tempfile
from datetime import date
from pathlib import Path
from typing import TypeIs

from sysbackup.domain import (
    STATE_DIRNAME,
    VERIFY_STATE_FILENAME,
    VERIFY_STATE_SCHEMA_VERSION,
    StateError,
    VerifyState,
    validate_modified_usr_path,
)

_UTF8_BOM = b"\xef\xbb\xbf"
_EXPECTED_KEYS = frozenset(
    {
        "schema_version",
        "last_verify_date",
        "modified_usr_files",
        "dpkg_verify_output",
    }
)
_ISO_DATE_RE = re.compile(r"^([0-9]{4})-([0-9]{2})-([0-9]{2})$", re.ASCII)


def _is_object_dict(value: object) -> TypeIs[dict[object, object]]:
    return isinstance(value, dict)


def _is_object_list(value: object) -> TypeIs[list[object]]:
    return isinstance(value, list)


def _fsync_dir(dir_path: Path) -> None:
    fd = os.open(dir_path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def parse_verify_state_bytes(raw: bytes) -> VerifyState:
    """Strictly parse UTF-8 JSON bytes into a validated VerifyState."""
    if raw.startswith(_UTF8_BOM):
        raise StateError("Verify state must not start with a UTF-8 BOM")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise StateError(f"Verify state is not valid UTF-8: {exc}") from exc

    try:
        parsed: object = json.loads(text)
    except json.JSONDecodeError as exc:
        raise StateError(f"Invalid verify state JSON: {exc}") from exc

    if not _is_object_dict(parsed):
        raise StateError("Verify state JSON root must be an object")

    doc: dict[str, object] = {}
    for key, val in parsed.items():
        if not isinstance(key, str):
            raise StateError(f"Verify state contains non-string key: {key!r}")
        doc[key] = val

    missing = sorted(_EXPECTED_KEYS - doc.keys())
    if missing:
        raise StateError(f"Verify state missing required keys: {', '.join(missing)}")

    unknown = sorted(doc.keys() - _EXPECTED_KEYS)
    if unknown:
        raise StateError(f"Verify state contains unknown keys: {', '.join(unknown)}")

    schema_version = doc["schema_version"]
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or type(schema_version) is not int
        or schema_version != VERIFY_STATE_SCHEMA_VERSION
    ):
        raise StateError(f"Unsupported verify state schema_version: {schema_version!r}")

    raw_date = doc["last_verify_date"]
    if not isinstance(raw_date, str) or _ISO_DATE_RE.fullmatch(raw_date) is None:
        raise StateError(f"Invalid verify state last_verify_date: {raw_date!r}")
    try:
        last_verify_date = date.fromisoformat(raw_date)
    except ValueError as exc:
        raise StateError(f"Invalid verify state calendar date {raw_date!r}: {exc}") from exc

    raw_files = doc["modified_usr_files"]
    if not _is_object_list(raw_files):
        raise StateError("Verify state modified_usr_files must be a JSON list")
    validated_files: list[str] = []
    for idx, item in enumerate(raw_files):
        if not isinstance(item, str):
            raise StateError(
                f"Verify state modified_usr_files[{idx}] must be a string, "
                f"got {type(item).__name__}"
            )
        validated_files.append(validate_modified_usr_path(item, error_cls=StateError))

    dpkg_output = doc["dpkg_verify_output"]
    if not isinstance(dpkg_output, str):
        raise StateError(
            f"Verify state dpkg_verify_output must be a string, got {type(dpkg_output).__name__}"
        )

    return VerifyState(
        schema_version=schema_version,
        last_verify_date=last_verify_date,
        modified_usr_files=tuple(validated_files),
        dpkg_verify_output=dpkg_output,
    )


def serialize_verify_state(state: VerifyState) -> bytes:
    """Serialize VerifyState to deterministic UTF-8 JSON bytes."""
    payload: dict[str, object] = {
        "schema_version": state.schema_version,
        "last_verify_date": state.last_verify_date.isoformat(),
        "modified_usr_files": list(state.modified_usr_files),
        "dpkg_verify_output": state.dpkg_verify_output,
    }
    return (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )


def _lstat_optional(path: Path) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise StateError(f"Failed to stat {path}: {exc}") from exc


def load_verify_state(dest_root: Path) -> VerifyState | None:
    """Load persisted verify state from dest_root/.state/verify_state.json, or None if absent."""
    state_dir = dest_root / STATE_DIRNAME
    dir_st = _lstat_optional(state_dir)
    if dir_st is None:
        return None
    if stat.S_ISLNK(dir_st.st_mode) or not stat.S_ISDIR(dir_st.st_mode):
        raise StateError(f"State directory is not a real directory: {state_dir}")

    state_file = state_dir / VERIFY_STATE_FILENAME
    file_st = _lstat_optional(state_file)
    if file_st is None:
        return None
    if stat.S_ISLNK(file_st.st_mode) or not stat.S_ISREG(file_st.st_mode):
        raise StateError(f"Verify state file is not a regular file: {state_file}")

    try:
        fd = os.open(state_file, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise StateError(f"Failed to open verify state {state_file}: {exc}") from exc
    try:
        with os.fdopen(fd, "rb") as f:
            raw = f.read()
    except OSError as exc:
        raise StateError(f"Failed to read verify state {state_file}: {exc}") from exc

    return parse_verify_state_bytes(raw)


def save_verify_state(dest_root: Path, state: VerifyState) -> Path:
    """Atomically write VerifyState to dest_root/.state/verify_state.json."""
    state_dir = dest_root / STATE_DIRNAME
    dir_st = _lstat_optional(state_dir)
    if dir_st is None:
        try:
            os.mkdir(state_dir, 0o700)
            os.chmod(state_dir, 0o700)
            _fsync_dir(dest_root)
        except OSError as exc:
            raise StateError(f"Failed to create state directory {state_dir}: {exc}") from exc
    elif stat.S_ISLNK(dir_st.st_mode) or not stat.S_ISDIR(dir_st.st_mode):
        raise StateError(f"State directory is not a real directory: {state_dir}")

    state_file = state_dir / VERIFY_STATE_FILENAME
    file_st = _lstat_optional(state_file)
    if file_st is not None and (stat.S_ISLNK(file_st.st_mode) or not stat.S_ISREG(file_st.st_mode)):
        raise StateError(f"Verify state target is not a regular file: {state_file}")

    data = serialize_verify_state(state)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=state_dir,
            prefix=".verify_state-",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            os.fchmod(tmp_file.fileno(), 0o600)
            tmp_file.write(data)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, state_file)
        tmp_path = None
        _fsync_dir(state_dir)
    except OSError as exc:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise StateError(f"Failed to save verify state to {state_file}: {exc}") from exc

    return state_file
