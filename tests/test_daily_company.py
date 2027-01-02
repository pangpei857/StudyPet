"""Off-camera invitation policy, using a disposable local settings store."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from study_pet.daily_company import VisitPolicy
from study_pet.history import LOCAL_ZONE
from study_pet.storage import Store
from study_pet.study_patterns import StudyPatterns


class VisitPolicyTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.now = datetime(2026, 12, 31, 9, tzinfo=LOCAL_ZONE)
        self.habit = StudyPatterns(habit_due=True, habit_days=3, habit_time='09:00')
        self.load = StudyPatterns(rest_due=True, today_minutes=135, recent_minutes=45)
        self.topic = SimpleNamespace(message='上次那段写顺了吗？', task_label='论文', turn_id='private-turn')
        self.restart()

    def restart(self):
        self.store = Store(self.directory)
        self.policy = VisitPolicy(self.store)

    def choose(self, now=None, *, patterns=None, followup=None, idle=600, mode='supportive',
               remember=False, allow_chat=True):
        return self.policy.choose(now or self.now, patterns or StudyPatterns(), followup,
                                  idle_seconds=idle, mode=mode, remember=remember, allow_chat=allow_chat)

    def test_quiet_mode_and_night_gate_all_unsolicited_invitations_in_local_time(self):
        self.assertIsNone(self.choose(mode='quiet', patterns=self.load, followup=self.topic))
        for hour, minute, eligible in ((7, 59, False), (8, 0, True), (21, 59, True), (22, 0, False)):
            with self.subTest(hour=hour):
                now = self.now.replace(hour=hour, minute=minute).astimezone(timezone.utc)
                self.assertEqual(self.choose(now, patterns=self.load) is not None, eligible)

    def test_idle_thresholds_are_specific_to_the_invitation(self):
        for kind, seconds, options in (
            ('load', 20, {'patterns': self.load}),
            ('habit', 45, {'patterns': self.habit}),
            ('followup', 60, {'followup': self.topic}),
            ('hello', 180, {}),
            ('hello', 300, {'mode': 'balanced'}),
        ):
            with self.subTest(kind=kind, seconds=seconds):
                self.assertIsNone(self.choose(idle=seconds - 1, **options))
                self.assertEqual(self.choose(idle=seconds, **options).kind, kind)
        self.assertIsNone(self.store.get('company_limits'), 'Considering a visit must not spend its budget')

    def test_no_chat_when_disabled_or_immediately_after_study(self):
        self.assertIsNone(self.choose(allow_chat=False))
        self.assertEqual(self.choose(patterns=self.habit, allow_chat=False).kind, 'habit')
        patterns = StudyPatterns(last_focus_at=self.now)
        self.assertIsNone(self.choose(self.now + timedelta(minutes=19, seconds=59), patterns=patterns))
        visit = self.choose(self.now + timedelta(minutes=20), patterns=patterns)
        self.assertEqual(visit.kind, 'hello')
        self.assertTrue(visit.answer)
        self.assertNotIn(visit.answer, visit.text)
        self.assertNotEqual(visit.answer, self.choose(self.now + timedelta(days=1)).answer)

    def test_candidate_ranking_and_feedback_can_change_the_choice(self):
        visit = self.choose(patterns=self.load, followup=self.topic)
        self.assertEqual(visit.kind, 'load')
        self.assertIn('135', visit.text)
        self.assertIn('45', visit.reason)
        visit = self.choose(patterns=self.habit, followup=self.topic)
        self.assertEqual(visit.kind, 'followup')
        self.assertEqual((visit.text, visit.task, visit.turn_id),
                         (self.topic.message, self.topic.task_label, self.topic.turn_id))
        self.policy.react('habit', 'goal', self.now, remember=False)
        visit = self.choose(patterns=self.habit, followup=self.topic)
        self.assertEqual(visit.kind, 'habit')
        self.assertIn('09:00', visit.text)

    def test_chosen_style_of_conversation_follows_opt_in_feedback(self):
        self.policy.react('hello', 'chat', self.now, remember=True)
        self.restart()
        chat = self.choose(remember=True)
        self.assertNotEqual(chat.reveal_label, '揭晓答案')
        self.policy.react('hello', 'reveal', self.now, remember=True)
        self.assertEqual(self.choose(remember=True).reveal_label, '揭晓答案')

    def test_seen_topics_and_budget_survive_restart_but_private_content_does_not_persist(self):
        visit = self.choose(followup=self.topic)
        self.policy.mark(visit.kind, self.now)
        self.restart()
        later = self.now + timedelta(hours=3)
        self.assertIsNone(self.choose(later, followup=self.topic, allow_chat=False))
        self.assertEqual(self.choose(later).kind, 'hello')
        self.policy.mark('hello', later)
        self.restart()
        self.assertIsNone(self.choose(later + timedelta(hours=3), patterns=self.load))
        settings = self.store.path.read_text(encoding='utf-8')
        for field in (visit.text, visit.turn_id, visit.task):
            self.assertNotIn(field, settings)
        tomorrow = self.now + timedelta(days=1)
        self.assertEqual(self.choose(tomorrow, followup=self.topic).kind, 'followup')

    def test_mute_and_unmute_preserve_counts_and_reset_at_local_midnight(self):
        self.policy.mark('habit', self.now)
        self.policy.react('habit', 'quiet_day', self.now, remember=False)
        self.restart()
        later = self.now + timedelta(hours=3)
        self.assertIsNone(self.choose(later, patterns=self.load))
        self.policy.mute(later, False)
        self.assertEqual(self.choose(later, patterns=self.load).kind, 'load')
        self.assertIsNone(self.choose(later, patterns=self.habit))
        self.policy.mute(later)
        midnight = self.now.replace(hour=0).astimezone(timezone.utc) + timedelta(days=1)
        self.assertTrue(self.policy.ledger(midnight - timedelta(seconds=1))['quiet'])
        self.assertEqual(self.policy.ledger(midnight), {'date': '2027-01-01', 'shown': []})
        self.assertIsNotNone(self.choose(midnight + timedelta(hours=8)))

    def test_cadence_and_daily_caps(self):
        for pace, mode, gap_minutes, limit in (
            ('light', 'supportive', 150, 1),
            ('normal', 'supportive', 90, 2),
            ('normal', 'balanced', 112.5, 2),
            ('lively', 'supportive', 45, 3),
        ):
            with self.subTest(pace=pace, mode=mode):
                self.store.save(company_pace=pace, company_limits={})
                now = self.now
                for kind in ('hello', 'habit', 'followup')[:limit]:
                    self.assertFalse(self.policy.blocked(now, mode, False))
                    self.policy.mark(kind, now)
                    now += timedelta(minutes=gap_minutes)
                    self.assertTrue(self.policy.blocked(now - timedelta(seconds=1), mode, False))
                self.assertIsNone(self.choose(now, patterns=self.load, mode=mode))

    def test_ignore_and_decline_give_space_without_rewarding_silence_or_resolution(self):
        self.store.save(company_pace='lively')
        self.policy.mark('hello', self.now)
        self.policy.react('followup', 'solved', self.now, remember=True)
        self.policy.react('hello', 'ignored', self.now, remember=True)
        self.assertEqual(self.policy.weights(self.now, True), {})
        self.assertIsNone(self.choose(self.now + timedelta(minutes=59), patterns=self.habit))
        hour = self.now + timedelta(hours=1)
        self.assertIsNotNone(self.choose(hour, patterns=self.habit))
        self.policy.react('habit', 'pass', hour, remember=False)
        self.assertIsNone(self.choose(hour + timedelta(minutes=119), patterns=self.load))
        self.assertIsNotNone(self.choose(hour + timedelta(hours=2), patterns=self.load))
        self.assertEqual(self.policy.weights(hour, False), {'habit': -1})
        self.assertIsNone(self.store.get('company_feedback'))
        self.restart()
        self.assertEqual(self.policy.weights(hour, False), {})

    def test_remembered_feedback_selectively_shortens_the_gap_and_can_be_cleared(self):
        self.policy.mark('habit', self.now)
        self.policy.react('habit', 'goal', self.now, remember=True)
        self.restart()
        early = self.now + timedelta(minutes=80)
        self.assertIsNone(self.choose(early, remember=False))
        self.assertIsNotNone(self.choose(early, remember=True))
        self.policy.clear_feedback()
        self.restart()
        self.assertIsNone(self.choose(early, remember=True))
        self.assertEqual(self.policy.weights(early, True), {})
        self.assertEqual(self.policy.ledger(early)['shown'], ['habit'])

    def test_repeated_declines_temporarily_suppress_only_that_type_and_then_fade(self):
        day = timedelta(days=1)
        self.policy.react('habit', 'pass', self.now, remember=True)
        self.policy.react('habit', 'pass', self.now + day, remember=True)
        self.restart()
        later = self.now + 2 * day
        self.assertIsNone(self.choose(later, patterns=self.habit, remember=True))
        self.assertIsNotNone(self.choose(later, patterns=self.load, remember=True))
        self.assertIsNotNone(self.choose(self.now + 7 * day, patterns=self.habit, remember=True))
        self.assertEqual(self.policy.weights(self.now + 22 * day, True), {})

    def test_invalid_or_mismatched_responses_neither_reward_nor_mute(self):
        for kind, response in (('hello', 'goal'), ('habit', 'bad'), ('unknown', 'quiet_day'),
                               ('invalid', 'pass'), ('invalid', 'ignored')):
            with self.subTest(kind=kind, response=response):
                self.policy.react(kind, response, self.now, remember=True)
                self.assertFalse(self.policy.blocked(self.now, 'supportive', True))
                self.assertIsNone(self.store.get('company_feedback'))
                self.assertIsNone(self.store.get('company_limits'))

    def test_malformed_local_settings_cannot_invent_interests_or_consume_the_day(self):
        self.store.data.update(company_pace=['normal'], company_limits='unknown', company_feedback=123)
        self.assertEqual(self.policy.pace, 'normal')
        self.assertIsNotNone(self.choose(remember=True))
        now = self.now.timestamp()
        self.store.data.update(company_pace='bogus',
            company_limits={'date': '2026-12-31', 'quiet': 'true', 'last': float('nan'),
                            'shown': [None, {}, 'habit', 'habit', 'unexpected']},
            company_feedback={'habit': {'value': True, 'at': now}, 'load': {'value': 99, 'at': now},
                              'followup': {'value': -2, 'at': now + 999}, 'hello': {'value': 1, 'at': None}})
        self.assertEqual(self.policy.pace, 'normal')
        self.assertEqual(self.policy.weights(self.now, True), {'load': 2})
        self.assertEqual(self.policy.ledger(self.now)['shown'], ['habit'])
        self.assertEqual(self.choose(remember=True).kind, 'hello')
