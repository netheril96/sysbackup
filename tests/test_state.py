"""Unit tests for sysbackup.state atomic verify state store."""

from __future__ import annotations

import json
import os
import stat
from datetime import date
from pathlib import Path

import pytest

from sysbackup.domain import STATE_DIRNAME, VERIFY_STATE_FILENAME, StateError, VerifyState
from sysbackup.state import (
    load_verify_state,
    parse_verify_state_bytes,
    save_verify_state,
    serialize_verify_state,
)


def _make_state(
    *,
    last_verify_date: date = date(2026, 12, 19),
    modified_usr_files: tuple[str, ...] = ("/usr/share/foo/bar.conf",),
    dpkg_verify_output: str = "?M5??????   /usr/share/foo/bar.conf\n",
) -> VerifyState:
    return VerifyState(
        schema_version=1,
        last_verify_date=last_verify_date,
        modified_usr_files=modified_usr_files,
        dpkg_verify_output=dpkg_verify_output,
    )


def _valid_payload(**overrides: object) -> bytes:
    payload: dict[str, object] = {
        "schema_version": 1,
        "last_verify_date": "2026-12-19",
        "modified_usr_files": ["/usr/share/foo/bar.conf"],
        "dpkg_verify_output": "?M5??????   /usr/share/foo/bar.conf\n",
    }
    payload.update(overrides)
    return json.dumps(payload).encode("utf-8")


class TestPureSerialization:
    def test_round_trip_empty_and_unicode_with_spaces(self) -> None:
        empty = _make_state(modified_usr_files=(), dpkg_verify_output="")
        raw_empty = serialize_verify_state(empty)
        assert raw_empty.endswith(b"\n")
        assert parse_verify_state_bytes(raw_empty) == empty

        populated = _make_state(
            modified_usr_files=(
                "/usr/share/my app/café.conf",
                "/usr/lib/foo/bar.so",
            ),
            dpkg_verify_output="?M5??????   /usr/share/my app/café.conf\n",
        )
        raw_pop = serialize_verify_state(populated)
        assert parse_verify_state_bytes(raw_pop) == populated

    @pytest.mark.parametrize(
        "raw",
        [
            b"",
            b"{not json",
            b"\xff\xfe{}",
            b"\xef\xbb\xbf" + _valid_payload(),
            b"[]",
            b"null",
            b"123",
        ],
    )
    def test_invalid_bytes_json_bom_and_root_type_rejected(self, raw: bytes) -> None:
        with pytest.raises(StateError):
            parse_verify_state_bytes(raw)

    @pytest.mark.parametrize(
        "missing_key",
        ["schema_version", "last_verify_date", "modified_usr_files", "dpkg_verify_output"],
    )
    def test_missing_keys_rejected(self, missing_key: str) -> None:
        data = json.loads(_valid_payload())
        del data[missing_key]
        with pytest.raises(StateError, match="missing required keys"):
            parse_verify_state_bytes(json.dumps(data).encode("utf-8"))

    def test_unknown_keys_rejected(self) -> None:
        with pytest.raises(StateError, match="unknown keys"):
            parse_verify_state_bytes(_valid_payload(extra="unexpected"))

    @pytest.mark.parametrize("bad_version", [0, 2, -1, True, False, "1", None, 1.0])
    def test_unsupported_or_wrong_typed_schema_version_rejected(
        self, bad_version: object
    ) -> None:
        with pytest.raises(StateError, match="schema_version"):
            parse_verify_state_bytes(_valid_payload(schema_version=bad_version))

    @pytest.mark.parametrize(
        "bad_date",
        [
            "",
            "2026-02-29",
            "2026-13-01",
            "2026-12-19T00:00:00",
            "2026-12-19\n",
            "٢٠٢٦-12-19",
            12345,
            None,
        ],
    )
    def test_invalid_last_verify_date_rejected(self, bad_date: object) -> None:
        with pytest.raises(StateError, match=r"last_verify_date|calendar date"):
            parse_verify_state_bytes(_valid_payload(last_verify_date=bad_date))

    @pytest.mark.parametrize(
        "bad_files",
        [
            "/usr/share/foo",
            {},
            [123],
            ["/etc/passwd"],
            ["/usr/local/bin/x"],
            ["/usr/share/../etc/passwd"],
            ["/usr/share/foo/"],
            ["/usr/share/foo\x00bar"],
        ],
    )
    def test_invalid_modified_usr_files_rejected(self, bad_files: object) -> None:
        with pytest.raises(StateError):
            parse_verify_state_bytes(_valid_payload(modified_usr_files=bad_files))

    @pytest.mark.parametrize("bad_output", [123, None, ["line1"], {}])
    def test_non_str_dpkg_verify_output_rejected(self, bad_output: object) -> None:
        with pytest.raises(StateError, match="dpkg_verify_output"):
            parse_verify_state_bytes(_valid_payload(dpkg_verify_output=bad_output))


class TestFilesystemStore:
    def test_missing_state_dir_or_file_returns_none(self, tmp_path: Path) -> None:
        assert load_verify_state(tmp_path) is None

        state_dir = tmp_path / STATE_DIRNAME
        state_dir.mkdir(mode=0o700)
        assert load_verify_state(tmp_path) is None

    def test_save_permissions_round_trip_and_overwrite_no_temp_files(
        self, tmp_path: Path
    ) -> None:
        first = _make_state(
            last_verify_date=date(2026, 12, 19),
            modified_usr_files=("/usr/share/my app/cfg",),
        )
        saved_path = save_verify_state(tmp_path, first)
        state_dir = tmp_path / STATE_DIRNAME
        assert saved_path == state_dir / VERIFY_STATE_FILENAME

        assert stat.S_IMODE(os.lstat(state_dir).st_mode) == 0o700
        assert stat.S_IMODE(os.lstat(saved_path).st_mode) == 0o600
        assert [p.name for p in state_dir.iterdir()] == [VERIFY_STATE_FILENAME]
        assert load_verify_state(tmp_path) == first

        second = _make_state(
            last_verify_date=date(2026, 12, 26),
            modified_usr_files=(),
            dpkg_verify_output="",
        )
        save_verify_state(tmp_path, second)
        assert [p.name for p in state_dir.iterdir()] == [VERIFY_STATE_FILENAME]
        assert load_verify_state(tmp_path) == second

    def test_tampered_symlinks_and_wrong_file_types_fail_closed(self, tmp_path: Path) -> None:
        state = _make_state()

        # 1. .state is a symlink
        d1 = tmp_path / "d1"
        d1.mkdir()
        real_dir = tmp_path / "real_dir"
        real_dir.mkdir()
        (d1 / STATE_DIRNAME).symlink_to(real_dir)
        with pytest.raises(StateError, match="not a real directory"):
            load_verify_state(d1)
        with pytest.raises(StateError, match="not a real directory"):
            save_verify_state(d1, state)

        # 2. .state is a regular file
        d2 = tmp_path / "d2"
        d2.mkdir()
        (d2 / STATE_DIRNAME).write_text("not a dir", encoding="utf-8")
        with pytest.raises(StateError, match="not a real directory"):
            load_verify_state(d2)
        with pytest.raises(StateError, match="not a real directory"):
            save_verify_state(d2, state)

        # 3. verify_state.json is a symlink
        d3 = tmp_path / "d3"
        (d3 / STATE_DIRNAME).mkdir(parents=True)
        real_file = tmp_path / "target.json"
        real_file.write_bytes(_valid_payload())
        (d3 / STATE_DIRNAME / VERIFY_STATE_FILENAME).symlink_to(real_file)
        with pytest.raises(StateError, match="not a regular file"):
            load_verify_state(d3)
        with pytest.raises(StateError, match="not a regular file"):
            save_verify_state(d3, state)

        # 4. verify_state.json is a directory
        d4 = tmp_path / "d4"
        (d4 / STATE_DIRNAME / VERIFY_STATE_FILENAME).mkdir(parents=True)
        with pytest.raises(StateError, match="not a regular file"):
            load_verify_state(d4)
        with pytest.raises(StateError, match="not a regular file"):
            save_verify_state(d4, state)

    def test_corrupt_persisted_file_fails_closed(self, tmp_path: Path) -> None:
        state_dir = tmp_path / STATE_DIRNAME
        state_dir.mkdir(mode=0o700)
        (state_dir / VERIFY_STATE_FILENAME).write_bytes(b"{corrupt")
        with pytest.raises(StateError, match="Invalid verify state JSON"):
            load_verify_state(tmp_path)

    def test_unwritable_state_dir_and_replace_failure_clean_up_temp_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        initial = _make_state(last_verify_date=date(2026, 12, 19))
        save_verify_state(tmp_path, initial)
        state_dir = tmp_path / STATE_DIRNAME

        # Simulate os.replace failure after temp file creation: verifies temp cleanup & preservation
        def failing_replace(src: Path, dst: Path) -> None:
            raise OSError("simulated replace failure")

        monkeypatch.setattr(os, "replace", failing_replace)
        updated = _make_state(last_verify_date=date(2026, 12, 26))
        with pytest.raises(StateError, match="Failed to save verify state"):
            save_verify_state(tmp_path, updated)
        assert [p.name for p in state_dir.iterdir()] == [VERIFY_STATE_FILENAME]
        assert load_verify_state(tmp_path) == initial
        monkeypatch.undo()

        # Unwritable .state directory (when running non-root)
        if os.geteuid() != 0:
            os.chmod(state_dir, 0o500)
            try:
                with pytest.raises(StateError, match="Failed to save verify state"):
                    save_verify_state(tmp_path, updated)
                assert [p.name for p in state_dir.iterdir()] == [VERIFY_STATE_FILENAME]
            finally:
                os.chmod(state_dir, 0o700)
