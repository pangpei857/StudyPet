"""Timing-only evidence for invitations outside a focus or rest session.

Read the existing local timer history on demand. No task text, reminders,
conversation contents or sensor settings are needed for these estimates.
"""
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta
import math
import sqlite3
from statistics import median

from .history import FINAL_STATES, LOCAL_ZONE, HistoryStore, parse, stamp


@dataclass(frozen=True)
class StudyPatterns:
    habit_due: bool = False
    habit_days: int = 0
    habit_time: str = ''
    rest_due: bool = False
    today_minutes: int = 0
    recent_minutes: int = 0
    last_focus_at: datetime | None = None


@dataclass(frozen=True)
class _Round:
    kind: str
    status: str
    start: datetime
    end: datetime
    elapsed: float
    today: float


def _rounds(history, now, midnight):
    # Use the session_started index and a point lookup in session_days. A
    # locked or unavailable history should not stall the desktop event loop.
    uri = history.path.resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True, timeout=0.02)) as db:
        rows = db.execute("""
            SELECT s.kind, s.status, s.started_at, COALESCE(s.ended_at,s.updated_at),
                   s.elapsed, s.planned_seconds, d.seconds
              FROM sessions s LEFT JOIN session_days d ON d.session_id=s.id AND d.day=?
             WHERE s.started_at >= ? AND s.started_at <= ? AND s.kind IN ('focus','break')
             ORDER BY s.started_at DESC LIMIT 2048
        """, (midnight.date().isoformat(), stamp(midnight - timedelta(days=14)), stamp(now)))
        for kind, status, start, end, elapsed, planned, today in rows:
            if status not in FINAL_STATES and status not in ('running', 'paused'):
                continue
            try:
                start, end = parse(start), parse(end)
                if start.tzinfo is None or end.tzinfo is None:
                    continue
                start, end = start.astimezone(LOCAL_ZONE), end.astimezone(LOCAL_ZONE)
                if not start <= end <= now or not 0 <= elapsed <= planned <= 120 * 60:
                    continue
                if elapsed > (end - start).total_seconds() + 1:
                    continue
                # Whole-day rounds are exact. For a round spanning midnight
                # only use the time actually allocated to today by checkpoints.
                if start >= midnight:
                    today = elapsed
                elif end <= midnight or today is None or not math.isfinite(today):
                    today = 0
                else:
                    today = min(elapsed, max(0, today), (end - midnight).total_seconds())
                yield _Round(kind, status, start, end, elapsed, today)
            except (ValueError, OverflowError, TypeError):
                continue


def _habit(focus, now):
    """Find nearby independent starts, at most one vote per local date."""
    minute = now.hour * 60 + now.minute
    nearest = {}
    previous_end = None
    for row in focus:
        if row.elapsed < 5 * 60 or row.status == 'interrupted':
            continue
        continuation = previous_end and row.start - previous_end < timedelta(minutes=45)
        previous_end = row.end
        day = row.start.date()
        if continuation or day == now.date():
            continue
        start = row.start.hour * 60 + row.start.minute
        if abs(start - minute) <= 30 and (
            day not in nearest or abs(start - minute) < abs(nearest[day] - minute)
        ):
            nearest[day] = start
    # Do not present a single unusual day or a stale routine as a habit.
    days = len(nearest)
    if days < 3 or (now.date() - max(nearest)).days > 7:
        return False, days, ''
    usual = int(median(nearest.values()))
    due = -10 <= minute - usual <= 20
    return due, days, f'{usual // 60:02d}:{usual % 60:02d}'


def _load_minutes(focus, now, last_rest):
    """Count each interval at most once, even for duplicate timer records."""
    today = recent = 0
    cursor = now
    in_stretch = True
    for row in reversed(focus):
        end = min(cursor, row.end)
        credit = min(row.today, max(0, (end - row.start).total_seconds()))
        today += credit
        # A long gap or a long unlocated pause makes recency uncertain.
        untracked = (row.end - row.start).total_seconds() - row.elapsed
        if cursor - row.end >= timedelta(minutes=15) or untracked >= 15 * 60:
            in_stretch = False
        if in_stretch:
            # One focus timer can straddle a separate break timer.
            recent += min(credit, max(0, (end - last_rest).total_seconds()))
        cursor = row.start
    return int((today + 1e-6) // 60), int((recent + 1e-6) // 60)


def study_patterns(history: HistoryStore, now=None, *, rest_minutes=5) -> StudyPatterns:
    """Return local timing hints. The caller still gates delivery and frequency.

    Totals reflect timed rounds only. The load thresholds are product defaults
    for offering a break. An idle interval ends the window without proving rest.
    """
    now = now or history.clock()
    now = now.astimezone(LOCAL_ZONE) if now.tzinfo else now.replace(tzinfo=LOCAL_ZONE)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    try:
        rows = list(_rounds(history, now, midnight))
    except (sqlite3.Error, OSError, OverflowError):
        return StudyPatterns()
    busy = any(r.status in ('running', 'paused') for r in rows)
    last_rest = max((r.end for r in rows if r.kind == 'break' and r.elapsed >= rest_minutes * 60),
                    default=None)
    focus = sorted((r for r in rows if r.kind == 'focus' and r.elapsed > 0), key=lambda r: r.start)
    if not focus:
        return StudyPatterns()

    due, days, usual = _habit(focus, now)
    last = focus[-1]
    since = now - last.end
    today, recent = _load_minutes(focus, now, max(midnight, last_rest or midnight))
    heavy = recent >= 75 or (today >= 120 and recent >= 40)
    just_rested = last_rest is not None and now - last_rest < timedelta(minutes=10)
    return StudyPatterns(
        habit_due=due and not busy and not just_rested and since >= timedelta(minutes=45),
        habit_days=days,
        habit_time=usual,
        rest_due=(heavy and not busy and last.status in ('completed', 'stopped')
                  and since < timedelta(minutes=12)),
        today_minutes=today,
        recent_minutes=recent,
        last_focus_at=last.end,
    )
