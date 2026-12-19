"""Pure rsync merge-filter compiler for Approach A Debian root backups."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import PurePosixPath

from sysbackup.domain import (
    MANIFEST_REL_DIR,
    ConfigError,
    validate_exclude_pattern,
    validate_modified_usr_path,
)


def escape_rsync_literal(path: str) -> str:
    """Escape rsync wildcard metacharacters in a literal path.

    Escapes backslashes first, then ``*``, ``?``, ``[``, and ``]``.
    """
    return (
        path.replace("\\", "\\\\")
        .replace("*", "\\*")
        .replace("?", "\\?")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )


def build_rsync_filters(
    excludes: Sequence[str],
    modified_usr_files: Sequence[str],
) -> tuple[str, ...]:
    """Compile deterministic rsync merge-filter rules with zero disk I/O."""
    if not excludes:
        raise ConfigError("excludes must contain at least one pattern")
    for pattern in excludes:
        validate_exclude_pattern(pattern)

    validated_files: set[str] = set()
    for raw_path in modified_usr_files:
        validated_files.add(validate_modified_usr_path(raw_path, error_cls=ConfigError))

    ancestors: set[str] = set()
    for file_path in validated_files:
        for parent in PurePosixPath(file_path).parents:
            parent_str = parent.as_posix()
            if parent_str.startswith("/usr/"):
                ancestors.add(parent_str + "/")

    rules: list[str] = [
        f"- /{MANIFEST_REL_DIR.as_posix()}/***",
        "+ /usr/",
        "+ /usr/local/***",
    ]
    rules.extend(f"+ {escape_rsync_literal(d)}" for d in sorted(ancestors))
    rules.extend(f"+ {escape_rsync_literal(f)}" for f in sorted(validated_files))
    rules.append("- /usr/***")
    rules.extend(f"- {pattern}" for pattern in excludes)
    return tuple(rules)


def render_rsync_filter_file(rules: Sequence[str]) -> str:
    """Render compiled rsync filter rules as an LF-terminated merge-filter string."""
    if not rules:
        return ""
    return "\n".join(rules) + "\n"
