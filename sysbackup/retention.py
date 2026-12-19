"""Pure GFS (Grandfather-Father-Son) snapshot retention planner."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from sysbackup.domain import PrunePlan, RetentionPolicy, SnapshotId


def plan_gfs_prune(
    snapshots: Sequence[SnapshotId],
    now: datetime,
    tz: ZoneInfo,
    policy: RetentionPolicy,
    protected_id: SnapshotId,
) -> PrunePlan:
    """Compute which snapshots to keep and prune under a GFS retention policy.

    Pure function (zero I/O, zero logging). Converts eligible snapshots
    (``timestamp <= now``) into ``tz`` and retains the newest snapshot in each of:
    - the most recent ``policy.daily`` distinct calendar dates,
    - the most recent ``policy.weekly`` distinct ISO weeks, and
    - the most recent ``policy.monthly`` distinct calendar months.

    ``protected_id`` and any snapshots with ``timestamp > now`` (``future_protected``)
    are always retained.
    """
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")

    unique_snapshots = sorted(set(snapshots), reverse=True)
    if protected_id not in unique_snapshots:
        raise ValueError(f"protected_id {protected_id.name!r} must be present in snapshots")

    now_utc = now.astimezone(UTC)
    future_protected = [snap for snap in unique_snapshots if snap.timestamp > now_utc]
    eligible = [snap for snap in unique_snapshots if snap.timestamp <= now_utc]

    seen_days: set[tuple[int, int, int]] = set()
    seen_weeks: set[tuple[int, int]] = set()
    seen_months: set[tuple[int, int]] = set()
    kept_set: set[SnapshotId] = {protected_id, *future_protected}

    for snap in eligible:
        local_dt = snap.timestamp.astimezone(tz)
        day_key = (local_dt.year, local_dt.month, local_dt.day)
        iso = local_dt.isocalendar()
        week_key = (iso.year, iso.week)
        month_key = (local_dt.year, local_dt.month)

        if len(seen_days) < policy.daily and day_key not in seen_days:
            seen_days.add(day_key)
            kept_set.add(snap)
        if len(seen_weeks) < policy.weekly and week_key not in seen_weeks:
            seen_weeks.add(week_key)
            kept_set.add(snap)
        if len(seen_months) < policy.monthly and month_key not in seen_months:
            seen_months.add(month_key)
            kept_set.add(snap)

        if (
            len(seen_days) >= policy.daily
            and len(seen_weeks) >= policy.weekly
            and len(seen_months) >= policy.monthly
        ):
            break

    keep = tuple(snap for snap in unique_snapshots if snap in kept_set)
    prune = tuple(snap for snap in reversed(unique_snapshots) if snap not in kept_set)
    return PrunePlan(
        keep=keep,
        prune=prune,
        future_protected=tuple(future_protected),
    )
