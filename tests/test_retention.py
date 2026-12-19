"""Unit and differential tests for sysbackup.retention GFS planner."""

from __future__ import annotations

import random
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from sysbackup.domain import PrunePlan, RetentionPolicy, SnapshotId
from sysbackup.retention import plan_gfs_prune

SHANGHAI = ZoneInfo("Asia/Shanghai")
NEW_YORK = ZoneInfo("America/New_York")


def _snap_local(
    year: int,
    month: int,
    day: int,
    hour: int = 5,
    minute: int = 17,
    second: int = 0,
    *,
    tz: ZoneInfo = SHANGHAI,
    fold: int = 0,
) -> SnapshotId:
    dt = datetime(year, month, day, hour, minute, second, tzinfo=tz, fold=fold)
    return SnapshotId.from_datetime(dt)


def _naive_oracle(
    snapshots: list[SnapshotId],
    now: datetime,
    tz: ZoneInfo,
    policy: RetentionPolicy,
    protected_id: SnapshotId,
) -> PrunePlan:
    unique = set(snapshots)
    now_utc = now.astimezone(UTC)

    future = {s for s in unique if s.timestamp > now_utc}
    eligible = [s for s in unique if s.timestamp <= now_utc]

    by_day: dict[tuple[int, int, int], list[SnapshotId]] = defaultdict(list)
    by_week: dict[tuple[int, int], list[SnapshotId]] = defaultdict(list)
    by_month: dict[tuple[int, int], list[SnapshotId]] = defaultdict(list)

    for s in eligible:
        local = s.timestamp.astimezone(tz)
        by_day[(local.year, local.month, local.day)].append(s)
        iso = local.isocalendar()
        by_week[(iso.year, iso.week)].append(s)
        by_month[(local.year, local.month)].append(s)

    keep_set: set[SnapshotId] = set(future) | {protected_id}
    for k in sorted(by_day, reverse=True)[: policy.daily]:
        keep_set.add(max(by_day[k]))
    for k in sorted(by_week, reverse=True)[: policy.weekly]:
        keep_set.add(max(by_week[k]))
    for k in sorted(by_month, reverse=True)[: policy.monthly]:
        keep_set.add(max(by_month[k]))

    return PrunePlan(
        keep=tuple(sorted(keep_set, reverse=True)),
        prune=tuple(sorted(unique - keep_set)),
        future_protected=tuple(sorted(future, reverse=True)),
    )


class TestRetentionValidationAndBaseline:
    def test_naive_now_empty_snapshots_and_missing_protected_rejected(self) -> None:
        s1 = _snap_local(2026, 12, 19)
        policy = RetentionPolicy(daily=7, weekly=4, monthly=6)

        with pytest.raises(ValueError, match="timezone-aware"):
            plan_gfs_prune([s1], datetime(2026, 12, 19, 5, 17), SHANGHAI, policy, s1)

        with pytest.raises(ValueError, match="present in snapshots"):
            plan_gfs_prune([], s1.timestamp, SHANGHAI, policy, s1)

        s2 = _snap_local(2026, 12, 20)
        with pytest.raises(ValueError, match="present in snapshots"):
            plan_gfs_prune([s1], s2.timestamp, SHANGHAI, policy, s2)

    def test_single_snapshot_and_duplicate_deduplication(self) -> None:
        s1 = _snap_local(2026, 12, 19)
        policy = RetentionPolicy(daily=1, weekly=1, monthly=1)

        plan = plan_gfs_prune([s1, s1, s1], s1.timestamp, SHANGHAI, policy, s1)
        assert plan == PrunePlan(keep=(s1,), prune=(), future_protected=())


class TestExactGfsBoundaries:
    def test_daily_boundaries_with_minimal_weekly_monthly(self) -> None:
        # 5 consecutive days inside the same ISO week (Mon Dec 14 .. Fri Dec 18, 2026) and month.
        # Only daily=3 differentiates them; weekly=1 and monthly=1 are satisfied by the newest day.
        days = [_snap_local(2026, 12, 14 + i) for i in range(5)]
        policy = RetentionPolicy(daily=3, weekly=1, monthly=1)

        # daily - 1 = 2 snapshots
        p2 = plan_gfs_prune(days[:2], days[1].timestamp, SHANGHAI, policy, days[1])
        assert p2.keep == (days[1], days[0])
        assert p2.prune == ()

        # daily = 3 snapshots
        p3 = plan_gfs_prune(days[:3], days[2].timestamp, SHANGHAI, policy, days[2])
        assert p3.keep == (days[2], days[1], days[0])
        assert p3.prune == ()

        # daily + 1 = 4 snapshots -> oldest pruned
        p4 = plan_gfs_prune(days[:4], days[3].timestamp, SHANGHAI, policy, days[3])
        assert p4.keep == (days[3], days[2], days[1])
        assert p4.prune == (days[0],)

    def test_weekly_boundaries_within_single_month(self) -> None:
        # 4 Mondays in Nov 2026 (Nov 2, 9, 16, 23) + Nov 30 -> 5 ISO weeks in same month.
        mondays = [
            _snap_local(2026, 11, 2),
            _snap_local(2026, 11, 9),
            _snap_local(2026, 11, 16),
            _snap_local(2026, 11, 23),
            _snap_local(2026, 11, 30),
        ]
        policy = RetentionPolicy(daily=1, weekly=3, monthly=1)

        # weekly - 1 = 2 weeks
        p2 = plan_gfs_prune(mondays[:2], mondays[1].timestamp, SHANGHAI, policy, mondays[1])
        assert p2.prune == ()

        # weekly = 3 weeks
        p3 = plan_gfs_prune(mondays[:3], mondays[2].timestamp, SHANGHAI, policy, mondays[2])
        assert p3.prune == ()

        # weekly + 1 = 4 weeks -> oldest week pruned
        p4 = plan_gfs_prune(mondays[:4], mondays[3].timestamp, SHANGHAI, policy, mondays[3])
        assert p4.keep == (mondays[3], mondays[2], mondays[1])
        assert p4.prune == (mondays[0],)

    def test_monthly_boundaries_and_minimal_policy_1_1_1(self) -> None:
        # 4 distinct months on the 15th of each month
        months = [
            _snap_local(2026, 9, 15),
            _snap_local(2026, 10, 15),
            _snap_local(2026, 11, 15),
            _snap_local(2026, 12, 15),
        ]
        policy = RetentionPolicy(daily=1, weekly=1, monthly=3)

        p2 = plan_gfs_prune(months[:2], months[1].timestamp, SHANGHAI, policy, months[1])
        assert p2.prune == ()

        p3 = plan_gfs_prune(months[:3], months[2].timestamp, SHANGHAI, policy, months[2])
        assert p3.prune == ()

        p4 = plan_gfs_prune(months[:4], months[3].timestamp, SHANGHAI, policy, months[3])
        assert p4.keep == (months[3], months[2], months[1])
        assert p4.prune == (months[0],)

        # Minimal RetentionPolicy(1, 1, 1) keeps only the single newest snapshot
        p_min = plan_gfs_prune(
            months, months[-1].timestamp, SHANGHAI, RetentionPolicy(1, 1, 1), months[-1]
        )
        assert p_min.keep == (months[-1],)
        assert p_min.prune == (months[0], months[1], months[2])

    def test_multiple_same_day_snapshots_keep_only_newest_unless_protected(self) -> None:
        morning = _snap_local(2026, 12, 19, 5, 17, 0)
        noon = _snap_local(2026, 12, 19, 12, 0, 0)
        evening = _snap_local(2026, 12, 19, 21, 30, 0)
        policy = RetentionPolicy(daily=7, weekly=4, monthly=6)

        plan = plan_gfs_prune(
            [morning, noon, evening], evening.timestamp, SHANGHAI, policy, evening
        )
        assert plan.keep == (evening,)
        assert plan.prune == (morning, noon)

        # If morning is explicitly protected, morning and evening are kept, noon is pruned
        plan_prot = plan_gfs_prune(
            [morning, noon, evening], evening.timestamp, SHANGHAI, policy, morning
        )
        assert plan_prot.keep == (evening, morning)
        assert plan_prot.prune == (noon,)

    def test_old_protected_id_and_future_protected_clock_regression(self) -> None:
        old1 = _snap_local(2026, 1, 1)
        old2 = _snap_local(2026, 2, 1)
        mid = _snap_local(2026, 11, 1)
        future1 = _snap_local(2026, 12, 25)
        future2 = _snap_local(2026, 12, 30)
        policy = RetentionPolicy(daily=1, weekly=1, monthly=1)

        # Case 1: old1 is protected_id, now is mid; future snapshots protected by clock skew
        plan = plan_gfs_prune(
            [old1, old2, mid, future1, future2],
            mid.timestamp,
            SHANGHAI,
            policy,
            old1,
        )
        assert plan.future_protected == (future2, future1)
        assert plan.keep == (future2, future1, mid, old1)
        assert plan.prune == (old2,)

        # Case 2: protected_id itself is in future_protected
        plan_future_prot = plan_gfs_prune(
            [old1, mid, future1],
            mid.timestamp,
            SHANGHAI,
            policy,
            future1,
        )
        assert plan_future_prot.future_protected == (future1,)
        assert plan_future_prot.keep == (future1, mid)
        assert plan_future_prot.prune == (old1,)


class TestCalendarAndTimezoneEdgeCases:
    def test_iso_week_year_rollover_dec31_jan1(self) -> None:
        # 2025-12-29 (Mon) .. 2026-01-04 (Sun) are all ISO week (2026, 1).
        # Previous ISO week is 2025-W52 (Mon 2025-12-22 .. Sun 2025-12-28).
        w51 = _snap_local(2025, 12, 15)  # 2025-W51 (month 12)
        w52 = _snap_local(2025, 12, 28)  # 2025-W52 (month 12)
        dec31 = _snap_local(2025, 12, 31)  # 2026-W01 (month 12)
        jan01 = _snap_local(2026, 1, 1)  # 2026-W01 (month 1)
        jan04 = _snap_local(2026, 1, 4)  # 2026-W01 (month 1)

        # daily=1, weekly=2, monthly=1 -> keeps newest in 2026-W01 (jan04) and 2025-W52 (w52);
        # dec31 & jan01 share ISO week 2026-W01 with jan04 so only jan04 survives for that week.
        policy = RetentionPolicy(daily=1, weekly=2, monthly=1)
        plan = plan_gfs_prune(
            [w51, w52, dec31, jan01, jan04], jan04.timestamp, SHANGHAI, policy, jan04
        )
        assert plan.keep == (jan04, w52)
        assert plan.prune == (w51, dec31, jan01)

    def test_leap_year_feb_29(self) -> None:
        feb28 = _snap_local(2024, 2, 28)
        feb29 = _snap_local(2024, 2, 29)
        mar01 = _snap_local(2024, 3, 1)
        policy = RetentionPolicy(daily=2, weekly=1, monthly=2)

        plan = plan_gfs_prune([feb28, feb29, mar01], mar01.timestamp, SHANGHAI, policy, mar01)
        # Daily keeps mar01 & feb29; monthly keeps mar01 (Mar) & feb29 (Feb); feb28 pruned
        assert plan.keep == (mar01, feb29)
        assert plan.prune == (feb28,)

    def test_shanghai_midnight_boundary_assigns_local_calendar_day(self) -> None:
        # 2026-12-19 15:30:00Z == 2026-12-19 23:30:00+08:00 (Dec 19 local)
        # 2026-12-19 16:30:00Z == 2026-12-20 00:30:00+08:00 (Dec 20 local)
        # 2026-12-20 05:17:00+08:00 (Dec 20 local)
        dec19_late = SnapshotId.from_datetime(datetime(2026, 12, 19, 15, 30, 0, tzinfo=UTC))
        dec20_early = SnapshotId.from_datetime(datetime(2026, 12, 19, 16, 30, 0, tzinfo=UTC))
        dec20_morning = _snap_local(2026, 12, 20, 5, 17, 0)
        policy = RetentionPolicy(daily=2, weekly=1, monthly=1)

        plan = plan_gfs_prune(
            [dec19_late, dec20_early, dec20_morning],
            dec20_morning.timestamp,
            SHANGHAI,
            policy,
            dec20_morning,
        )
        # In Shanghai, dec20_early and dec20_morning are both Dec 20 (morning wins),
        # while dec19_late is Dec 19 (kept as 2nd daily bucket).
        assert plan.keep == (dec20_morning, dec19_late)
        assert plan.prune == (dec20_early,)

    def test_dst_fall_back_transition_orders_by_utc_instant(self) -> None:
        # America/New_York falls back on 2026-11-01 at 02:00 EDT -> 01:00 EST.
        # 01:30 fold=0 (05:30Z) occurs BEFORE 01:30 fold=1 (06:30Z).
        oct31 = _snap_local(2026, 10, 31, 23, 30, 0, tz=NEW_YORK)
        nov01_edt = _snap_local(2026, 11, 1, 1, 30, 0, tz=NEW_YORK, fold=0)
        nov01_est = _snap_local(2026, 11, 1, 1, 30, 0, tz=NEW_YORK, fold=1)
        policy = RetentionPolicy(daily=2, weekly=1, monthly=1)

        plan = plan_gfs_prune(
            [oct31, nov01_edt, nov01_est],
            nov01_est.timestamp,
            NEW_YORK,
            policy,
            nov01_est,
        )
        assert plan.keep == (nov01_est, oct31)
        assert plan.prune == (nov01_edt,)

    def test_extended_downtime_preserves_distinct_buckets(self) -> None:
        # Daily backups Jan 1..5, then 30-day downtime, then backup on Feb 4.
        # With daily=5, weekly=4, monthly=6, none of the distinct daily/weekly/monthly buckets
        # are lost just because wall-clock time jumped 30 days.
        jan = [_snap_local(2026, 1, d) for d in range(1, 6)]
        feb4 = _snap_local(2026, 2, 4)
        policy = RetentionPolicy(daily=5, weekly=4, monthly=6)

        plan = plan_gfs_prune([*jan, feb4], feb4.timestamp, SHANGHAI, policy, feb4)
        # Distinct days: Feb 4, Jan 5, Jan 4, Jan 3, Jan 2 (5 days). Jan 1 is also week 2026-W01
        # (same ISO week as Jan 2..4, newest is Jan 4), and month Jan (newest is Jan 5) -> Jan 1
        # is the 6th day so only Jan 1 is pruned, while 4 Jan days + Feb 4 survive.
        assert plan.keep == (feb4, jan[4], jan[3], jan[2], jan[1])
        assert plan.prune == (jan[0],)


class TestSeededDifferentialOracle:
    @pytest.mark.parametrize(
        ("seed", "policy"),
        [
            (20261219, RetentionPolicy(daily=7, weekly=4, monthly=6)),
            (42, RetentionPolicy(daily=3, weekly=2, monthly=2)),
            (999, RetentionPolicy(daily=1, weekly=1, monthly=1)),
        ],
    )
    def test_randomized_trace_matches_naive_oracle_and_hits_all_events(
        self, seed: int, policy: RetentionPolicy
    ) -> None:
        rng = random.Random(seed)
        tz = SHANGHAI if seed != 42 else NEW_YORK

        cursor = datetime(2026, 1, 1, 5, 17, 0, tzinfo=tz)
        initial = SnapshotId.from_datetime(cursor)
        existing: list[SnapshotId] = [initial]

        event_counts: dict[str, int] = {
            "normal_daily": 0,
            "same_day_extra": 0,
            "downtime_gap": 0,
            "clock_regression": 0,
            "old_protected": 0,
            "duplicate_inputs": 0,
            "prune_happened": 0,
        }

        for step in range(180):
            roll = rng.random()
            if roll >= 0.88 and len(existing) >= 2:
                # Evaluate with `now` jumped backward relative to latest snapshots
                sorted_snaps = sorted(existing)
                idx = rng.randint(0, len(sorted_snaps) - 2)
                eval_now = sorted_snaps[idx].timestamp
                new_snap = sorted_snaps[idx]
                event_counts["clock_regression"] += 1
            else:
                if roll < 0.55:
                    cursor = cursor + timedelta(days=1, minutes=rng.randint(-15, 15))
                    event_counts["normal_daily"] += 1
                elif roll < 0.77:
                    cursor = cursor + timedelta(
                        hours=rng.randint(1, 5), seconds=rng.randint(1, 59)
                    )
                    event_counts["same_day_extra"] += 1
                else:
                    cursor = cursor + timedelta(
                        days=rng.randint(5, 25), hours=rng.randint(0, 12)
                    )
                    event_counts["downtime_gap"] += 1
                new_snap = SnapshotId.from_datetime(cursor)
                if new_snap not in existing:
                    existing.append(new_snap)
                eval_now = cursor

            # Occasionally protect an older snapshot instead of new_snap
            if len(existing) >= 2 and step % 7 == 0:
                older_pool = [s for s in existing if s != new_snap]
                if older_pool:
                    protected = rng.choice(older_pool)
                    event_counts["old_protected"] += 1
                else:
                    protected = new_snap
            else:
                protected = new_snap

            # Occasionally inject duplicate SnapshotIds in the input sequence
            candidates = list(existing)
            if step % 5 == 0:
                candidates.extend(rng.sample(existing, k=min(3, len(existing))))
                rng.shuffle(candidates)
                event_counts["duplicate_inputs"] += 1

            actual = plan_gfs_prune(candidates, eval_now, tz, policy, protected)
            expected = _naive_oracle(candidates, eval_now, tz, policy, protected)
            assert actual == expected

            # Sanity invariants
            assert protected in actual.keep
            assert set(actual.future_protected).issubset(set(actual.keep))
            assert set(actual.keep).isdisjoint(set(actual.prune))
            assert set(actual.keep) | set(actual.prune) == set(existing)
            assert list(actual.keep) == sorted(actual.keep, reverse=True)
            assert list(actual.prune) == sorted(actual.prune)
            assert list(actual.future_protected) == sorted(actual.future_protected, reverse=True)

            if actual.prune:
                event_counts["prune_happened"] += 1

            # Usually apply prune, occasionally defer pruning (e.g. dry-run) so multi-snapshot
            # pools accumulate even under minimal RetentionPolicy(1, 1, 1).
            if rng.random() < 0.70:
                existing = list(actual.keep)

        for event_name, count in event_counts.items():
            assert count > 0, f"Event {event_name!r} did not occur during seed={seed}"
