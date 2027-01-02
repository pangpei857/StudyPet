from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from uuid import uuid4

from study_pet.history import HistoryStore, LOCAL_ZONE
from study_pet.study_patterns import StudyPatterns, study_patterns


class StudyPatternTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.now = datetime(2027, 1, 1, 9, 2, tzinfo=LOCAL_ZONE)
        self.history = HistoryStore(Path(folder.name) / '学习 #1', clock=lambda: self.now)

    def begin(self, start, minutes, kind='focus'):
        session = SimpleNamespace(round_id=uuid4().hex, task='不应出现在结果中', kind=kind,
                                  duration=minutes * 60, started_at=start)
        return self.history.ensure_session(session)

    def record(self, start, minutes=25, kind='focus', status='completed'):
        identifier = self.begin(start, minutes, kind)
        self.history.checkpoint(identifier, minutes * 60, status, now=start + timedelta(minutes=minutes))
        return identifier

    def routine(self, days=(1, 2, 3)):
        for day, minute in zip(days, (0, 5, -5)):
            self.record(self.now.replace(minute=0) - timedelta(days=day) + timedelta(minutes=minute))

    def test_distinct_local_dates_and_no_private_text_or_writes(self):
        self.routine()
        before = self.history.path.read_bytes()
        revision = self.history.revision
        result = study_patterns(self.history, self.now.astimezone(timezone.utc))
        self.assertEqual(result, study_patterns(self.history))
        self.assertTrue(result.habit_due)
        self.assertEqual((result.habit_time, result.habit_days), ('09:00', 3))
        self.assertFalse(result.rest_due)
        self.assertEqual(result.today_minutes, 0)
        self.assertNotIn('不应出现在结果中', repr(result))
        self.assertEqual(self.history.revision, revision)
        self.assertEqual(self.history.path.read_bytes(), before)
        self.assertFalse(study_patterns(self.history, self.now.replace(minute=21)).habit_due)

    def test_no_habits_from_short_trials_restarts_breaks_or_old_rounds(self):
        self.routine((8, 9, 14))
        self.assertFalse(study_patterns(self.history).habit_due)
        for offset in (1, 2):
            day = self.now - timedelta(days=offset)
            for n in range(3):
                self.record(day + timedelta(minutes=n * 8), 7)
        self.record(self.now - timedelta(days=3), 1)
        self.record(self.now - timedelta(days=4), kind='break')
        self.record(self.now - timedelta(days=5), status='interrupted')
        self.record(self.now - timedelta(days=7), status='completed')
        self.record(self.now - timedelta(days=15))
        result = study_patterns(self.history)
        self.assertEqual(result.habit_days, 6)
        self.assertFalse(study_patterns(self.history, self.now.replace(hour=11)).habit_due)

    def test_few_days_and_continuations_are_insufficient(self):
        for day in (1, 2, 3):
            start = self.now - timedelta(days=day, minutes=50)
            self.record(start, 45)
            self.record(start + timedelta(minutes=50), 20)
        self.assertFalse(study_patterns(self.history).habit_due)
        self.routine((4, 5))
        self.assertFalse(study_patterns(self.history).habit_due)

    def test_habit_does_not_interrupt_a_timer_or_repeat_after_learning(self):
        self.routine()
        self.assertTrue(study_patterns(self.history).habit_due)
        self.record(self.now - timedelta(minutes=5), 5, kind='break')
        self.assertFalse(study_patterns(self.history).habit_due)
        self.now += timedelta(minutes=11)
        self.assertTrue(study_patterns(self.history).habit_due)
        self.begin(self.now, 25)
        self.assertFalse(study_patterns(self.history).habit_due)

    def test_no_start_invitation_immediately_after_learning(self):
        self.routine()
        self.record(self.now - timedelta(minutes=31))
        self.assertFalse(study_patterns(self.history).habit_due)

    def test_load_only_at_a_recent_finished_boundary(self):
        for minutes in (79, 53, 27):
            self.record(self.now - timedelta(minutes=minutes))
        result = study_patterns(self.history)
        self.assertTrue(result.rest_due)
        self.assertEqual((result.recent_minutes, result.today_minutes), (75, 75))
        self.assertEqual(result.last_focus_at, self.now - timedelta(minutes=2))
        self.assertFalse(study_patterns(self.history, self.now + timedelta(minutes=10)).rest_due)
        self.assertEqual(study_patterns(self.history, self.now + timedelta(minutes=15)).recent_minutes, 0)
        self.record(self.now - timedelta(minutes=1), 1, kind='break', status='paused')
        self.assertFalse(study_patterns(self.history).rest_due)

    def test_high_daily_load_can_prompt_after_another_substantial_stretch(self):
        self.record(self.now - timedelta(hours=4), 80)
        self.record(self.now - timedelta(minutes=42), 40, status='stopped')
        result = study_patterns(self.history)
        self.assertTrue(result.rest_due)
        self.assertEqual((result.today_minutes, result.recent_minutes), (120, 40))

    def test_completed_rest_cuts_a_stretch_without_deleting_today_credit(self):
        self.record(self.now - timedelta(minutes=90), 60)
        self.record(self.now - timedelta(minutes=30), 5, kind='break')
        self.record(self.now - timedelta(minutes=24), 20)
        result = study_patterns(self.history)
        self.assertFalse(result.rest_due)
        self.assertEqual((result.today_minutes, result.recent_minutes), (80, 20))
        self.assertTrue(study_patterns(self.history, rest_minutes=10).rest_due)

    def test_rest_inside_a_paused_and_resumed_round(self):
        start = self.now - timedelta(minutes=86)
        identifier = self.begin(start, 80)
        self.history.checkpoint(identifier, 60 * 60, 'paused', 1, now=start + timedelta(minutes=60))
        self.record(start + timedelta(minutes=60), 5, kind='break')
        self.history.checkpoint(identifier, 60 * 60, 'running', 1, now=start + timedelta(minutes=65))
        self.history.checkpoint(identifier, 80 * 60, 'completed', 1,
                                now=self.now - timedelta(minutes=1))
        result = study_patterns(self.history)
        self.assertEqual((result.today_minutes, result.recent_minutes), (80, 20))
        self.assertFalse(result.rest_due)

    def test_midnight_uses_the_daily_credit_and_excludes_stale_totals(self):
        self.now = self.now.replace(hour=0, minute=7)
        self.record(self.now - timedelta(minutes=81), 80)
        self.history.add_legacy_credit(6000, True)
        result = study_patterns(self.history)
        self.assertEqual((result.today_minutes, result.recent_minutes), (6, 6))
        self.assertFalse(result.rest_due)

    def test_pause_across_midnight_preserves_daily_allocation(self):
        self.now = self.now.replace(hour=0, minute=20)
        start = self.now - timedelta(minutes=80)
        identifier = self.begin(start, 60)
        self.history.checkpoint(identifier, 50 * 60, 'paused', 1, now=start + timedelta(minutes=50))
        self.history.checkpoint(identifier, 50 * 60, 'running', 1, now=start + timedelta(minutes=70))
        self.history.checkpoint(identifier, 60 * 60, 'completed', 1, now=self.now)
        result = study_patterns(self.history)
        self.assertEqual(result.today_minutes, 10)
        self.assertEqual(result.recent_minutes, 0)
        self.assertFalse(result.rest_due)

    def test_duplicate_timed_rounds_are_not_counted_twice(self):
        for _ in range(2):
            self.record(self.now - timedelta(minutes=63), 61)
        result = study_patterns(self.history)
        self.assertEqual((result.today_minutes, result.recent_minutes), (61, 61))
        self.assertFalse(result.rest_due)

    def test_invalid_future_and_interrupted_records_do_not_trigger(self):
        self.record(self.now + timedelta(days=1), 90)
        bad = self.record(self.now - timedelta(minutes=100), 95)
        with closing(sqlite3.connect(self.history.path)) as db, db:
            db.execute('UPDATE sessions SET ended_at=? WHERE id=?', ('bad', bad))
        self.assertEqual(study_patterns(self.history), StudyPatterns())
        self.record(self.now - timedelta(minutes=81), 80, status='interrupted')
        self.assertFalse(study_patterns(self.history).rest_due)

    def test_unavailable_history_is_silent_and_not_recreated(self):
        self.history.path = self.history.path.with_name('absent.sqlite3')
        self.assertEqual(study_patterns(self.history), StudyPatterns())
        self.assertFalse(self.history.path.exists())
        self.history.path.write_bytes(b'invalid')
        self.assertEqual(study_patterns(self.history), StudyPatterns())
        self.assertEqual(self.history.path.read_bytes(), b'invalid')
