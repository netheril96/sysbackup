"""Unit tests for sysbackup.config TOML parsing and validation."""

from __future__ import annotations

from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from sysbackup.config import load_config, parse_config_bytes
from sysbackup.domain import ConfigError, RetentionPolicy

REPO_ROOT = Path(__file__).resolve().parent.parent

VALID_TOML = """
[paths]
source_root = "/"
dest_root = "/ext/Backup/debian-root"

[retention]
daily = 7
weekly = 4
monthly = 6
timezone = "Asia/Shanghai"

[verify]
weekday = 6

[rsync]
excludes = ["/var/cache/***", "/var/tmp/***"]
"""


def _render_toml(
    *,
    source_root: str = "/",
    dest_root: str = "/ext/Backup/debian-root",
    daily: str = "7",
    weekly: str = "4",
    monthly: str = "6",
    timezone: str = '"Asia/Shanghai"',
    weekday: str = "6",
    excludes: str = '["/var/cache/***"]',
) -> bytes:
    text = (
        f"[paths]\n"
        f'source_root = "{source_root}"\n'
        f'dest_root = "{dest_root}"\n\n'
        f"[retention]\n"
        f"daily = {daily}\n"
        f"weekly = {weekly}\n"
        f"monthly = {monthly}\n"
        f"timezone = {timezone}\n\n"
        f"[verify]\n"
        f"weekday = {weekday}\n\n"
        f"[rsync]\n"
        f"excludes = {excludes}\n"
    )
    return text.encode("utf-8")


class TestLoadAndValidConfigs:
    def test_load_default_repo_config_toml(self) -> None:
        cfg = load_config(REPO_ROOT / "config.toml")
        assert cfg.source_root == Path("/")
        assert cfg.dest_root == Path("/ext/Backup/debian-root")
        assert cfg.retention == RetentionPolicy(daily=7, weekly=4, monthly=6)
        assert cfg.timezone == ZoneInfo("Asia/Shanghai")
        assert cfg.verify_weekday == 6
        assert cfg.excludes == (
            "/var/cache/***",
            "/var/log/***",
            "/var/tmp/***",
            "/var/lib/apt/***",
            "/var/lib/dpkg/***",
            "/var/lib/swcatalog/***",
            "/var/lib/containers/***",
            "/var/lib/systemd/coredump/***",
            "/lost+found",
            "**/__pycache__/***",
        )

    def test_crlf_line_endings_and_paths_with_spaces_accepted(self) -> None:
        crlf_toml = (
            b"[paths]\r\n"
            b'source_root = "/tmp/my source"\r\n'
            b'dest_root = "/tmp/my dest"\r\n\r\n'
            b"[retention]\r\n"
            b"daily = 1\r\n"
            b"weekly = 1\r\n"
            b"monthly = 1\r\n"
            b'timezone = "UTC"\r\n\r\n'
            b"[verify]\r\n"
            b"weekday = 0\r\n\r\n"
            b"[rsync]\r\n"
            b'excludes = ["/tmp/my dir/***", "/var/lib/foo..bar"]\r\n'
        )

        cfg = parse_config_bytes(crlf_toml)
        assert cfg.source_root == Path("/tmp/my source")
        assert cfg.dest_root == Path("/tmp/my dest")
        assert cfg.timezone == ZoneInfo("UTC")
        assert cfg.verify_weekday == 0
        assert cfg.excludes == ("/tmp/my dir/***", "/var/lib/foo..bar")

    def test_dest_root_lexically_inside_source_root_is_allowed_by_parser(self) -> None:
        cfg = parse_config_bytes(_render_toml(source_root="/src", dest_root="/src/backups"))
        assert cfg.source_root == Path("/src")
        assert cfg.dest_root == Path("/src/backups")

    def test_sibling_prefix_source_and_dest_accepted(self) -> None:
        cfg = parse_config_bytes(_render_toml(source_root="/var/lib2", dest_root="/var/lib"))
        assert cfg.source_root == Path("/var/lib2")
        assert cfg.dest_root == Path("/var/lib")

    def test_load_config_from_disk_and_missing_or_directory_errors(
        self, tmp_path: Path
    ) -> None:
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_bytes(VALID_TOML.encode("utf-8"))
        loaded = load_config(cfg_file)
        assert loaded.dest_root == Path("/ext/Backup/debian-root")

        with pytest.raises(ConfigError, match="Failed to read config file"):
            load_config(tmp_path / "missing.toml")

        with pytest.raises(ConfigError, match="Failed to read config file"):
            load_config(tmp_path)


class TestEncodingAndSyntaxErrors:
    def test_utf8_bom_rejected(self) -> None:
        raw = b"\xef\xbb\xbf" + VALID_TOML.encode("utf-8")
        with pytest.raises(ConfigError, match="BOM"):
            parse_config_bytes(raw)

    def test_invalid_utf8_rejected(self) -> None:
        with pytest.raises(ConfigError, match="UTF-8"):
            parse_config_bytes(b"\xff\xfe[paths]\n")

    def test_invalid_toml_syntax_rejected(self) -> None:
        with pytest.raises(ConfigError, match="Invalid TOML"):
            parse_config_bytes(b"[paths\nsource_root = '/'")

    def test_empty_config_rejected(self) -> None:
        with pytest.raises(ConfigError, match="Missing required config tables"):
            parse_config_bytes(b"")


class TestTableAndKeyAllowlists:
    def test_unknown_top_level_table_rejected(self) -> None:
        raw = (VALID_TOML + '\n[extra]\nfoo = "bar"\n').encode("utf-8")
        with pytest.raises(ConfigError, match="Unknown config tables: extra"):
            parse_config_bytes(raw)

    @pytest.mark.parametrize("missing_section", ["paths", "retention", "verify", "rsync"])
    def test_missing_top_level_table_rejected(self, missing_section: str) -> None:
        sections = {
            "paths": '[paths]\nsource_root = "/"\ndest_root = "/ext/Backup/debian-root"\n',
            "retention": '[retention]\ndaily = 7\nweekly = 4\nmonthly = 6\ntimezone = "UTC"\n',
            "verify": "[verify]\nweekday = 6\n",
            "rsync": '[rsync]\nexcludes = ["/tmp/***"]\n',
        }
        del sections[missing_section]
        raw = "\n".join(sections.values()).encode("utf-8")
        with pytest.raises(ConfigError, match=f"Missing required config tables: {missing_section}"):
            parse_config_bytes(raw)

    def test_non_table_section_rejected(self) -> None:
        raw = (
            'verify = "sunday"\n'
            + VALID_TOML.replace("[verify]\nweekday = 6\n", "")
        ).encode("utf-8")
        with pytest.raises(ConfigError, match=r"\[verify\] must be a TOML table"):
            parse_config_bytes(raw)

    @pytest.mark.parametrize(
        ("section", "extra_line"),
        [
            ("paths", 'extra = "x"'),
            ("retention", "yearly = 2"),
            ("verify", "hour = 5"),
            ("rsync", 'includes = ["/etc"]'),
        ],
    )
    def test_unknown_nested_key_rejected(self, section: str, extra_line: str) -> None:
        raw = VALID_TOML.replace(f"[{section}]\n", f"[{section}]\n{extra_line}\n").encode("utf-8")
        with pytest.raises(ConfigError, match=rf"\[{section}\] contains unknown keys"):
            parse_config_bytes(raw)

    @pytest.mark.parametrize(
        ("section", "line_to_remove"),
        [
            ("paths", 'dest_root = "/ext/Backup/debian-root"\n'),
            ("retention", 'timezone = "Asia/Shanghai"\n'),
            ("retention", "monthly = 6\n"),
            ("verify", "weekday = 6\n"),
            ("rsync", 'excludes = ["/var/cache/***", "/var/tmp/***"]\n'),
        ],
    )
    def test_missing_nested_key_rejected(self, section: str, line_to_remove: str) -> None:
        assert line_to_remove in VALID_TOML
        raw = VALID_TOML.replace(line_to_remove, "").encode("utf-8")
        with pytest.raises(ConfigError, match=rf"\[{section}\] is missing required keys"):
            parse_config_bytes(raw)


class TestFieldTypesAndDomainInvariants:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"daily": "true"},
            {"weekly": "false"},
            {"monthly": "true"},
            {"weekday": "false"},
            {"weekday": "true"},
            {"daily": "7.0"},
            {"weekday": '"6"'},
        ],
    )
    def test_bool_and_non_int_rejected_for_int_fields(
        self, kwargs: dict[str, str]
    ) -> None:
        with pytest.raises(ConfigError, match="must be an integer"):
            parse_config_bytes(_render_toml(**kwargs))

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"daily": "0"},
            {"weekly": "-1"},
            {"monthly": "0"},
            {"weekday": "-1"},
            {"weekday": "7"},
        ],
    )
    def test_out_of_range_ints_rejected(self, kwargs: dict[str, str]) -> None:
        with pytest.raises(ConfigError):
            parse_config_bytes(_render_toml(**kwargs))

    def test_wrong_types_for_strings_and_excludes(self) -> None:
        with pytest.raises(ConfigError, match=r"\[paths\]\.source_root must be a string"):
            parse_config_bytes(
                VALID_TOML.replace('source_root = "/"', "source_root = 123").encode()
            )
        with pytest.raises(ConfigError, match=r"\[rsync\]\.excludes must be an array"):
            parse_config_bytes(
                _render_toml(excludes='"/var/cache/***"')
            )
        with pytest.raises(ConfigError, match=r"\[rsync\]\.excludes\[1\] must be a string"):
            parse_config_bytes(
                _render_toml(excludes='["/var/cache/***", 42]')
            )

    @pytest.mark.parametrize(
        "bad_tz",
        [
            '""',
            '" UTC"',
            '"Invalid/Zone"',
            '"../UTC"',
            '"Asia/Shang hai"',
            '"/etc/localtime"',
            f'"{"A" * 300}"',
        ],
    )
    def test_invalid_timezone_rejected(self, bad_tz: str) -> None:
        with pytest.raises(ConfigError, match="timezone"):
            parse_config_bytes(_render_toml(timezone=bad_tz))

    @pytest.mark.parametrize(
        "bad_path",
        [
            "",
            "relative/path",
            "/var/../etc",
            "/var/./backups",
            "/var//backups",
            "//var/backups",
            "/var/backups/",
        ],
    )
    def test_invalid_source_and_dest_paths_rejected(self, bad_path: str) -> None:
        with pytest.raises(ConfigError):
            parse_config_bytes(_render_toml(source_root=bad_path, dest_root="/ext/dest"))
        with pytest.raises(ConfigError):
            parse_config_bytes(_render_toml(source_root="/src", dest_root=bad_path))

    def test_nul_and_newline_in_paths_rejected(self) -> None:
        raw_nl = VALID_TOML.replace(
            'dest_root = "/ext/Backup/debian-root"',
            'dest_root = "/ext/a\\nb"',
        )
        with pytest.raises(ConfigError, match="NUL or newline"):
            parse_config_bytes(raw_nl.encode("utf-8"))

        raw_cr_src = VALID_TOML.replace('source_root = "/"', 'source_root = "/src\\rbad"')
        with pytest.raises(ConfigError, match="NUL or newline"):
            parse_config_bytes(raw_cr_src.encode("utf-8"))

        raw_cr_dest = VALID_TOML.replace(
            'dest_root = "/ext/Backup/debian-root"',
            'dest_root = "/ext/a\\rb"',
        )
        with pytest.raises(ConfigError, match="NUL or newline"):
            parse_config_bytes(raw_cr_dest.encode("utf-8"))

        raw_nul = VALID_TOML.replace(
            'source_root = "/"', 'source_root = "/src\\u0000bad"'
        )
        with pytest.raises(ConfigError, match="NUL or newline"):
            parse_config_bytes(raw_nul.encode("utf-8"))

    @pytest.mark.parametrize(
        ("source_root", "dest_root"),
        [
            ("/ext/backup", "/ext/backup"),
            ("/var/lib/app", "/var/lib"),
            ("/var/lib/app", "/"),
        ],
    )
    def test_dest_root_equal_or_ancestor_of_source_root_rejected(
        self, source_root: str, dest_root: str
    ) -> None:
        with pytest.raises(ConfigError, match="equal or be an ancestor"):
            parse_config_bytes(_render_toml(source_root=source_root, dest_root=dest_root))

    def test_empty_excludes_rejected(self) -> None:
        with pytest.raises(ConfigError, match="at least one"):
            parse_config_bytes(_render_toml(excludes="[]"))

    @pytest.mark.parametrize(
        "bad_exclude",
        [
            '""',
            '" /tmp/***"',
            '"\\t/tmp/***"',
            '"/tmp/*** "',
            '"/tmp/a\\nb"',
            '"/tmp/a\\rb"',
            '"/tmp/a\\u0000b"',
            '"/etc/../shadow"',
            '"../foo"',
        ],
    )
    def test_malformed_excludes_rejected(self, bad_exclude: str) -> None:
        with pytest.raises(ConfigError, match="exclude pattern"):
            parse_config_bytes(_render_toml(excludes=f"[{bad_exclude}]"))
