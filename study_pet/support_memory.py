"""Opt-in local memory for explicit responses to learning support."""

from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import logging
import json
from pathlib import Path
import re
import sqlite3

from .history import KIND_LABELS, response_allowed, utc_now
from .support_policy import Experience, MOMENTS, STRATEGIES, TIMING_RATINGS


_ID = re.compile(r'[a-fA-F0-9]{32}\Z')
_MODES = {'computer': '电脑学习', 'paper': '纸质学习', 'mixed': '混合学习', 'unknown': '学习'}
_EXTRA_KINDS = {'sigh': '声音关怀'}
_EXTRA_RESPONSES = {'ignored_timeout', 'downgrade_silent', 'helpful', 'unhelpful', 'no_need'}
_OUTCOMES = {'helpful', 'unhelpful', 'resumed', 'rested'}
_CORRECTIONS = {'research', 'thinking', 'paper', 'false_positive', 'no_need'}
_DECLINED = _CORRECTIONS | {'downgrade_silent', 'dismiss', 'unhelpful'}
_REQUESTED = {'help', 'talk', 'rest_now', 'helpful', 'refocus'}
_DELAYED = {'snooze', 'later'}
_ACTIVE_DAYS = 30
_RETENTION_DAYS = 90
_ROW_LIMIT = 2000


@dataclass(frozen=True)
class SupportRecord:
    reminder_id: str
    session_id: str
    kind: str
    mode: str
    response: str
    observed_at: datetime
    updated_at: datetime
    outcome: str | None
    moment: str = ''
    strategy: str = ''
    ratings: dict[str, str] = field(default_factory=dict)
    timing: str = ''


@dataclass(frozen=True)
class SupportPreference:
    reduce_interruptions: bool
    feedback_count: int
    session_count: int
    declined_count: int
    requested_count: int
    delayed_count: int
    delivery_tier: str = 'bubble'
    cooldown_multiplier: float = 1.0
    unanswered_count: int = 0
    experience: Experience = field(default_factory=Experience)


def _ratings(raw):
    try:
        data = json.loads(raw) if raw and len(raw) <= 512 else {}
    except (ValueError, TypeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {key: value for key, value in data.items()
            if key in STRATEGIES and value in ('helpful', 'unhelpful')}


def _experience(rows, now):
    """Discount older choices. An unanswered bubble is not a negative label."""
    accepted = corrected = delayed = 0.
    timing = defaultdict(float)
    good, poor, choices = defaultdict(float), defaultdict(float), defaultdict(float)
    for row in rows:
        age = (now - datetime.fromisoformat(row['observed_at'])).total_seconds()
        weight = .5 ** (max(0., age) / (7 * 86400))
        response = row['response']
        if row['timing'] in TIMING_RATINGS:
            timing[row['timing']] += weight
        if row['timing'] == 'unneeded':
            corrected += weight
        elif response in _REQUESTED:
            accepted += weight
        elif response in _CORRECTIONS:
            corrected += weight
        elif response in _DELAYED or response == 'dismiss':
            delayed += weight
        if row['strategy'] in STRATEGIES and response in _REQUESTED:
            strategy = row['strategy']
            choices[strategy] += weight
            ratings = _ratings(row['ratings']) or {strategy: row['outcome']}
            for method, result in ratings.items():
                if result == 'helpful':
                    good[method] += weight
                elif result == 'unhelpful':
                    poor[method] += weight
    return Experience(accepted, corrected, delayed, dict(good), dict(poor), dict(choices),
                      timing['early'], timing['right'], timing['late'])


class SupportMemory:
    """Keep a bounded, separate history of category codes and explicit feedback.

    Reads never import existing learning or chat records. App callers decide
    which reminder supplied the response and when to show or share the summary.
    """

    def __init__(self, directory, clock=utc_now):
        self.path = Path(directory) / 'support_memory.sqlite3'
        self.clock = clock
        self.error = ''

    @staticmethod
    def _schema(conn):
        conn.executescript('''
            CREATE TABLE IF NOT EXISTS settings(
                id INTEGER PRIMARY KEY CHECK (id = 1),
                enabled INTEGER NOT NULL CHECK (enabled IN (0, 1))
            );
            CREATE TABLE IF NOT EXISTS feedback(
                reminder_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                mode TEXT NOT NULL,
                response TEXT NOT NULL,
                observed_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                outcome TEXT
            );
            CREATE INDEX IF NOT EXISTS feedback_time ON feedback(observed_at, reminder_id);
        ''')

    def _run(self, operation, default, *, write=False, create=False):
        try:
            if not create and not self.path.is_file():
                self.error = ''
                return default
            if create:
                self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=0.7)) as conn:
                conn.row_factory = sqlite3.Row
                if write:
                    conn.execute('PRAGMA secure_delete=ON')
                if create:
                    self._schema(conn)
                with conn:
                    conn.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
                    result = operation(conn)
            self.error = ''
            return result
        except (OSError, sqlite3.Error):
            logging.exception('Could not read or write local support memory')
            self.error = '陪伴记忆暂时无法读写，请检查本地应用数据目录。'
            return default

    @staticmethod
    def _enabled(conn):
        row = conn.execute('SELECT enabled FROM settings WHERE id = 1').fetchone()
        return bool(row and row['enabled'])

    @staticmethod
    def _feedback_columns(conn):
        return {r['name'] for r in conn.execute('PRAGMA table_info(feedback)')}

    @property
    def enabled(self):
        return self._run(self._enabled, False)

    def set_enabled(self, enabled):
        def change(conn):
            conn.execute('''INSERT INTO settings(id, enabled) VALUES (1, ?)
                            ON CONFLICT(id) DO UPDATE SET enabled = excluded.enabled''', (int(bool(enabled)),))
            self._prune(conn, self.clock())
            return True

        return self._run(change, not enabled, write=True, create=bool(enabled))

    @staticmethod
    def _id_ok(value):
        return isinstance(value, str) and bool(_ID.fullmatch(value))

    @staticmethod
    def _stamp(value):
        if not isinstance(value, datetime) or value.utcoffset() is None:
            raise ValueError('Support memory timestamps must include a timezone')
        return value.astimezone(timezone.utc).isoformat(timespec='microseconds')

    @classmethod
    def _prune(cls, conn, now):
        conn.execute('DELETE FROM feedback WHERE observed_at < ?', (cls._stamp(now - timedelta(days=_RETENTION_DAYS)),))
        conn.execute('''DELETE FROM feedback WHERE reminder_id IN (
            SELECT reminder_id FROM feedback ORDER BY observed_at DESC, reminder_id DESC LIMIT -1 OFFSET ?
        )''', (_ROW_LIMIT,))

    @staticmethod
    def _valid_response(kind, response):
        if kind not in KIND_LABELS and kind not in _EXTRA_KINDS:
            return False
        if response in _EXTRA_RESPONSES:
            return True
        if response == 'talk':
            return kind in {'care', 'sigh', 'confused'}
        return response_allowed('care' if kind == 'sigh' else kind, response)

    def record_feedback(self, reminder_id, session_id, kind, mode, response, *, observed_at=None,
                        outcome=None, moment='', strategy='', timing=None):
        """Save a response by reminder ID. Later edits replace response and outcome."""
        if not self._id_ok(reminder_id) or not self._id_ok(session_id):
            return False
        if not all(isinstance(value, str) for value in (kind, mode, response)):
            return False
        if mode not in _MODES:
            return False
        if timing is not None:
            if (not isinstance(timing, str) or timing not in TIMING_RATINGS or response != 'timing_only'
                    or kind not in KIND_LABELS or not moment or outcome is not None):
                return False
        elif not self._valid_response(kind, response):
            return False
        if (not isinstance(moment, str) or not isinstance(strategy, str)
                or (moment and moment not in MOMENTS) or (strategy and strategy not in STRATEGIES)):
            return False
        if outcome is not None and (not isinstance(outcome, str) or outcome not in _OUTCOMES):
            return False
        now = self.clock()
        observed_at = now if observed_at is None else observed_at
        try:
            observed_stamp, updated_stamp = self._stamp(observed_at), self._stamp(now)
        except (TypeError, ValueError, OverflowError):
            return False
        if not now - timedelta(days=_RETENTION_DAYS) <= observed_at <= now + timedelta(minutes=5):
            return False

        def record(conn):
            if not self._enabled(conn):
                return False
            # Upgrade old opt-in databases in the same write transaction.
            columns = self._feedback_columns(conn)
            for name in ('moment', 'strategy', 'ratings', 'timing'):
                if name not in columns:
                    conn.execute(f"ALTER TABLE feedback ADD COLUMN {name} TEXT NOT NULL DEFAULT ''")
            if timing is not None:
                # End-of-round review can cover a reminder without a click.
                # Never overwrite an actual response or its method ratings.
                cursor = conn.execute('''INSERT INTO feedback
                    (reminder_id,session_id,kind,mode,response,observed_at,updated_at,moment,strategy,timing)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(reminder_id) DO UPDATE SET timing = excluded.timing,
                        updated_at = excluded.updated_at,
                        response = CASE WHEN feedback.response = 'ignored_timeout'
                                        THEN 'timing_only' ELSE feedback.response END
                    WHERE feedback.session_id = excluded.session_id AND feedback.kind = excluded.kind
                        AND feedback.mode = excluded.mode AND feedback.moment = excluded.moment
                        AND excluded.updated_at >= feedback.updated_at''',
                    (reminder_id.lower(), session_id.lower(), kind, mode, response, observed_stamp,
                     updated_stamp, moment, strategy, timing))
                self._prune(conn, now)
                return cursor.rowcount == 1
            cursor = conn.execute('''INSERT INTO feedback(reminder_id,session_id,kind,mode,response,observed_at,updated_at,outcome,moment,strategy)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(reminder_id) DO UPDATE SET response = excluded.response,
                    moment = COALESCE(NULLIF(excluded.moment, ''), feedback.moment),
                    strategy = COALESCE(NULLIF(excluded.strategy, ''), feedback.strategy),
                    ratings = CASE WHEN feedback.response = excluded.response THEN feedback.ratings ELSE '' END,
                    updated_at = excluded.updated_at, outcome = CASE
                        WHEN excluded.outcome IS NOT NULL THEN excluded.outcome
                        WHEN feedback.response = excluded.response THEN feedback.outcome
                        ELSE NULL END
                WHERE feedback.session_id = excluded.session_id AND feedback.kind = excluded.kind
                    AND excluded.updated_at >= feedback.updated_at''',
                (reminder_id.lower(), session_id.lower(), kind, mode, response, observed_stamp,
                 updated_stamp, outcome, moment, strategy))
            self._prune(conn, now)
            return cursor.rowcount == 1

        return self._run(record, False, write=True)

    def record_outcome(self, reminder_id, outcome, *, expected_response=None, strategy=None):
        """Attach or clear an observation without changing the original feedback."""
        if not self._id_ok(reminder_id):
            return False
        if outcome is not None and (not isinstance(outcome, str) or outcome not in _OUTCOMES):
            return False
        if strategy is not None and (not isinstance(strategy, str) or strategy not in STRATEGIES
                                     or outcome not in ('helpful', 'unhelpful')):
            return False
        now = self.clock()
        updated = self._stamp(now)
        cutoff = self._stamp(now - timedelta(days=_RETENTION_DAYS))

        def record(conn):
            if not self._enabled(conn):
                return False
            cursor = conn.execute('''UPDATE feedback SET outcome = ?, updated_at = ?
                WHERE reminder_id = ? AND observed_at >= ? AND updated_at <= ?
                    AND (? IS NULL OR response = ?)''',
                (outcome, updated, reminder_id.lower(), cutoff, updated, expected_response, expected_response))
            if cursor.rowcount != 1:
                return False
            if 'ratings' in self._feedback_columns(conn):
                ratings = {}
                if strategy:
                    row = conn.execute('SELECT ratings FROM feedback WHERE reminder_id = ?',
                                       (reminder_id.lower(),)).fetchone()
                    ratings = _ratings(row['ratings'])
                    ratings[strategy] = outcome
                conn.execute('UPDATE feedback SET ratings = ? WHERE reminder_id = ?',
                             (json.dumps(ratings) if ratings else '', reminder_id.lower()))
            return True

        return self._run(record, False, write=True)

    def forget(self, reminder_id):
        if not self._id_ok(reminder_id):
            return False
        return self._run(lambda conn: conn.execute('DELETE FROM feedback WHERE reminder_id = ?',
                                                     (reminder_id.lower(),)).rowcount == 1,
                         False, write=True)

    def clear(self):
        def remove(conn):
            conn.execute('DELETE FROM feedback')
            return True

        return self._run(remove, True, write=True)

    @staticmethod
    def _read_record(row):
        return SupportRecord(row['reminder_id'], row['session_id'], row['kind'], row['mode'], row['response'],
                             datetime.fromisoformat(row['observed_at']), datetime.fromisoformat(row['updated_at']),
                             row['outcome'], row['moment'] if 'moment' in row.keys() else '',
                             row['strategy'] if 'strategy' in row.keys() else '',
                             _ratings(row['ratings']) if 'ratings' in row.keys() else {},
                             row['timing'] if 'timing' in row.keys() and row['timing'] in TIMING_RATINGS else '')

    def recent(self, limit=30):
        """Return a small reviewable view, including while memory is disabled."""
        limit = min(100, max(0, int(limit)))
        cutoff = self._stamp(self.clock() - timedelta(days=_RETENTION_DAYS))

        def read(conn):
            rows = conn.execute('''SELECT * FROM feedback WHERE observed_at >= ?
                                  ORDER BY observed_at DESC, reminder_id DESC LIMIT ?''', (cutoff, limit))
            return [self._read_record(row) for row in rows]

        return self._run(read, [])

    def restore(self, mode, kind):
        """Reset only the selected learned preference, preserving other categories."""
        if mode not in _MODES or kind not in KIND_LABELS:
            return False
        def reset(conn):
            # Keep the review history, excluding old rows only from future decisions.
            if 'preference_active' not in self._feedback_columns(conn):
                conn.execute('ALTER TABLE feedback ADD COLUMN preference_active INTEGER NOT NULL DEFAULT 1')
            conn.execute('UPDATE feedback SET preference_active=0 WHERE mode=? AND kind=?', (mode, kind))
            return True
        return self._run(reset, True, write=True)

    def preferences(self, mode='unknown', *, moment=None):
        """Without a moment return a review summary, never use that as a timing prediction."""
        if mode not in _MODES or (moment is not None and moment not in MOMENTS):
            return {}
        now = self.clock()
        cutoff = self._stamp(now - timedelta(days=_ACTIVE_DAYS))
        recent = self._stamp(now - timedelta(hours=1))

        def read(conn):
            if not self._enabled(conn):
                return {}
            rows_by_kind = defaultdict(list)
            columns = self._feedback_columns(conn)
            active = 'AND preference_active=1' if 'preference_active' in columns else ''
            details = ','.join(k if k in columns else f"'' AS {k}" for k in ('moment', 'strategy', 'ratings', 'timing'))
            rows = conn.execute(f'''SELECT session_id,kind,response,observed_at,outcome,{details} FROM feedback
                                  WHERE mode = ? AND observed_at >= ? {active}
                                  ORDER BY observed_at DESC, rowid DESC''', (mode, cutoff))
            for row in rows:
                if moment and row['moment'] and row['moment'] != moment:
                    continue
                if row['response'] == 'ignored_timeout' and row['observed_at'] < recent:
                    continue
                rows_by_kind[row['kind']].append(row)
            result = {}
            for kind, rows in rows_by_kind.items():
                sessions = {row['session_id'] for row in rows}
                declined = sum(row['response'] in _DECLINED or row['timing']=='unneeded' for row in rows)
                requested = sum(row['response'] in _REQUESTED and row['timing']!='unneeded' for row in rows)
                delayed = sum(row['response'] in _DELAYED for row in rows)
                unanswered = sum(row['response'] == 'ignored_timeout' for row in rows)
                # Corrections can fade support, but postponements only change timing.
                quiet_sessions = {row['session_id'] for row in rows
                                  if row['response'] in _DECLINED or row['timing']=='unneeded'}
                reduce = len(quiet_sessions) >= 2 and declined >= 3 and declined * 3 >= (declined + requested) * 2
                streak = 0
                for row in rows:
                    if row['timing'] != 'unneeded' and row['response'] not in {
                            'dismiss', 'no_need', 'unhelpful', 'false_positive', 'ignored_timeout', 'downgrade_silent'}:
                        break
                    streak += 1
                manual = any(row['response'] == 'downgrade_silent' for row in rows)
                reduce = reduce or manual or streak >= 2
                extended = streak >= 3 or (manual and streak >= 2)
                tier = 'extended_cooldown' if extended else 'ambient_only' if reduce else 'bubble'
                result[kind] = SupportPreference(reduce, len(rows), len(sessions), declined, requested,
                                                 delayed, tier, 2.0 if extended else 1.0,
                                                 unanswered, _experience(rows, now))
            return result

        return self._run(read, {})

    def prompt_context(self, mode='unknown'):
        """Make a fixed-format excerpt for an explicit per-message share choice."""
        preferences = self.preferences(mode)
        if not preferences:
            return ''
        lines = [f'近 {_ACTIVE_DAYS} 天「{_MODES[mode]}」中的用户反馈。只是此前的选择，请以当前意愿为准。']
        for kind, label in (KIND_LABELS | _EXTRA_KINDS).items():
            preference = preferences.get(kind)
            if preference is None:
                continue
            report = (f'{label}（{preference.session_count} 轮学习）：不需要或校正 '
                      f'{preference.declined_count} 次，延后 {preference.delayed_count} 次，'
                      f'接受或请求帮助 {preference.requested_count} 次。')
            if preference.unanswered_count:
                report += f'近期未回应 {preference.unanswered_count} 次，原因未知。'
            if preference.reduce_interruptions:
                report += '类似情境宜减少主动打扰。'
            lines.append(report)
        return '\n'.join(lines)
