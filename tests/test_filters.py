"""Unit tests for sysbackup.filters pure rsync merge-filter compiler."""

from __future__ import annotations

import pytest

from sysbackup.domain import ConfigError
from sysbackup.filters import (
    build_rsync_filters,
    escape_rsync_literal,
    render_rsync_filter_file,
)


class TestEscapeRsyncLiteral:
    def test_escapes_backslash_first_then_glob_metacharacters(self) -> None:
        raw = r"/usr/share/dir[1]/a*b?c\d]"
        escaped = escape_rsync_literal(raw)
        assert escaped == r"/usr/share/dir\[1\]/a\*b\?c\\d\]"

    def test_preserves_plain_spaces_unicode_and_plus_minus(self) -> None:
        raw = "/usr/share/-weird/+café file.conf"
        assert escape_rsync_literal(raw) == raw


class TestBuildRsyncFilters:
    def test_baseline_empty_modified_usr_files(self) -> None:
        rules = build_rsync_filters(
            excludes=("/var/cache/***", "/var/tmp/***"),
            modified_usr_files=(),
        )
        assert rules == (
            "- /var/backups/system-state/***",
            "+ /usr/",
            "+ /usr/local/***",
            "- /usr/***",
            "- /var/cache/***",
            "- /var/tmp/***",
        )

    def test_single_direct_child_under_usr_emits_no_extra_ancestor(self) -> None:
        rules = build_rsync_filters(
            excludes=("/var/cache/***",),
            modified_usr_files=("/usr/foo",),
        )
        assert rules == (
            "- /var/backups/system-state/***",
            "+ /usr/",
            "+ /usr/local/***",
            "+ /usr/foo",
            "- /usr/***",
            "- /var/cache/***",
        )

    def test_nested_paths_deduplicate_and_sort_ancestors_and_files(self) -> None:
        rules = build_rsync_filters(
            excludes=("/var/log/***",),
            modified_usr_files=(
                "/usr/share/a/b/file1",
                "/usr/share/a/file2",
                "/usr/share/a/b/file1",
                "/usr/local2/custom.conf",
            ),
        )
        assert rules == (
            "- /var/backups/system-state/***",
            "+ /usr/",
            "+ /usr/local/***",
            "+ /usr/local2/",
            "+ /usr/share/",
            "+ /usr/share/a/",
            "+ /usr/share/a/b/",
            "+ /usr/local2/custom.conf",
            "+ /usr/share/a/b/file1",
            "+ /usr/share/a/file2",
            "- /usr/***",
            "- /var/log/***",
        )

    def test_escapes_metacharacters_and_special_filenames_in_ancestors_and_files(self) -> None:
        rules = build_rsync_filters(
            excludes=("/tmp/***",),
            modified_usr_files=(
                r"/usr/share/dir[1]/a*b?c\d]",
                "/usr/share/-weird/+file name café.conf",
            ),
        )
        assert rules == (
            "- /var/backups/system-state/***",
            "+ /usr/",
            "+ /usr/local/***",
            "+ /usr/share/",
            "+ /usr/share/-weird/",
            r"+ /usr/share/dir\[1\]/",
            "+ /usr/share/-weird/+file name café.conf",
            r"+ /usr/share/dir\[1\]/a\*b\?c\\d\]",
            "- /usr/***",
            "- /tmp/***",
        )

    @pytest.mark.parametrize(
        "bad_path",
        [
            "",
            "/usr/",
            "/usr",
            "/usr/local",
            "/usr/local/",
            "/usr/local/bin/foo",
            "/etc/foo",
            "usr/share/foo",
            "/usr/share/../etc/passwd",
            "/usr/share/foo/",
            "/usr//share/foo",
            "/usr/share/./foo",
            "/usr/share/foo\x00bar",
            "/usr/share/foo\nbar",
            "/usr/share/foo\rbar",
        ],
    )
    def test_invalid_modified_usr_file_rejected(self, bad_path: str) -> None:
        with pytest.raises(ConfigError, match="modified /usr path"):
            build_rsync_filters(excludes=("/tmp/***",), modified_usr_files=(bad_path,))

    def test_empty_excludes_rejected(self) -> None:
        with pytest.raises(ConfigError, match="at least one"):
            build_rsync_filters(excludes=(), modified_usr_files=())

    @pytest.mark.parametrize(
        "bad_exclude",
        [
            "",
            " ",
            " /tmp/***",
            "\t/tmp/***",
            "/tmp/*** ",
            "/tmp/a\nb",
            "/tmp/a\rb",
            "/tmp/a\x00b",
            "/etc/../shadow",
            "../foo",
        ],
    )
    def test_invalid_exclude_pattern_rejected(self, bad_exclude: str) -> None:
        with pytest.raises(ConfigError, match="exclude pattern"):
            build_rsync_filters(excludes=(bad_exclude,), modified_usr_files=())


class TestRenderRsyncFilterFile:
    def test_renders_lf_terminated_text_without_crlf(self) -> None:
        rules = build_rsync_filters(excludes=("/tmp/***",), modified_usr_files=())
        rendered = render_rsync_filter_file(rules)
        assert "\r" not in rendered
        assert rendered.endswith("\n")
        assert not rendered.endswith("\n\n")
        assert rendered.splitlines() == list(rules)
        assert render_rsync_filter_file(()) == ""
