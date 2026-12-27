"""Exercise Chinese reminder commands through the real runner and a disposable database."""
from datetime import datetime, timedelta
import tempfile
import unittest

from study_pet.chat_core import explicit_reminder_request, validate_action
from study_pet.chat_tools import ChatToolRunner
from study_pet.desk_commands import desk_command
from study_pet.history import LOCAL_ZONE
from study_pet.local_chat import respond_offline
from study_pet.schedule import ScheduleStore, display


class ReminderCommandTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.now = datetime(2026, 12, 31, 14, 0, 59, tzinfo=LOCAL_ZONE)
        self.store = ScheduleStore(directory.name, clock=lambda: self.now)
        self.tools = ChatToolRunner(self.store, None, clock=lambda: self.now)

    def say(self, text):
        return respond_offline(text, now=self.now, tool_executor=self.tools.execute)

    def test_dont_remind_me_does_not_create_or_cancel_anything(self):
        original = self.store.add('event', '喝水', start_at=self.now + timedelta(hours=2))
        before = self.store.items()
        for text in ('30分钟后不要提醒我喝水', '半小时后，别再提醒我喝水了',
                     '不要在30分钟后提醒我喝水', '请别在半小时后，提醒我喝水',
                     '1个小时后, 请不用提醒我喝水', '每天晚上12点不需要提醒我睡觉',
                     '每周五下午三点，不必通知我开会', '明天上午八点不要提醒我喝水'):
            with self.subTest(text=text):
                self.assertIsNone(desk_command(text, self.now))
                self.assertFalse(explicit_reminder_request(text))
                self.assertEqual(self.say(text)['receipts'], [])
                self.assertEqual(self.store.items(), before)
        self.assertEqual(self.store.item(original)['status'], 'open')

    def test_questions_examples_and_multi_part_requests_are_not_stored_as_titles(self):
        for text in ('30分钟后提醒我喝水吗？', '每天晚上12点提醒我睡觉会不会太晚',
                     '比如30分钟后提醒我喝水', '30分钟后提醒我喝水，然后再提醒我开会',
                     '每天早上八点我都很困'):
            with self.subTest(text=text):
                self.assertEqual(self.say(text)['receipts'], [])
        self.assertEqual(self.store.open_count(), 0)

    def test_command_separator_is_not_part_of_the_title(self):
        for text, title in (
            ('30分钟后，提醒我喝水', '喝水'),
            ('半个小时后, 请提醒我：起来走走。', '起来走走'),
            ('一小时后 ,  叫我 休息', '休息'),
            ('15分钟后，通知我交作业', '交作业'),
            ('20分钟后，喊我吃饭', '吃饭'),
            ('30分钟后喝茶，提醒我', '喝茶'),
            ('30分钟后，别忘了提醒我去吃饭', '去吃饭'),
            ('30分钟后请特别提醒我洗衣服', '洗衣服'),
            ('30分钟后，提醒我，打电话，谢谢', '打电话'),
            ('每天晚上八点，提醒我不要熬夜', '不要熬夜'),
            ('每周一上午九点, 提醒我开会', '开会'),
        ):
            with self.subTest(text=text):
                result = self.say(text)
                self.assertEqual(len(result['receipts']), 1, result['answer'])
                key = result['receipts'][0]['payload']['schedule_id']
                self.assertEqual(self.store.item(key)['title'], title)

    def test_one_full_minute_is_preserved_through_validation_storage_and_receipt(self):
        for moment in (self.now, self.now.replace(hour=23, minute=59, microsecond=875321)):
            with self.subTest(moment=moment):
                self.now = moment
                result = self.say('1分钟后提醒我')
                expected = moment + timedelta(minutes=1)
                self.assertIn(expected.strftime('%H:%M:%S'), result['answer'])
                self.assertNotIn('.875321', result['answer'])
                key = result['receipts'][0]['payload']['schedule_id']
                item = self.store.item(key)
                self.assertEqual(datetime.fromisoformat(item['start_at']), expected)
                self.assertIn(expected.strftime('%H:%M:%S'), display(item['start_at']))
                self.assertEqual(self.store.due_reminders(expected - timedelta(microseconds=1)), [])
                self.assertEqual([r['id'] for r in self.store.due_reminders(expected)], [key])
                self.store.mark_reminded(key, expected)
                action = desk_command('1分钟后提醒我', moment)
                self.assertEqual(validate_action(action), action)

    def test_midnight_is_distinct_from_noon_and_weekday_moves_with_it(self):
        # Thursday night at 12 is Friday at 00:00, including the year boundary.
        self.now = self.now.replace(hour=9)
        for text, expected, rule in (
            ('每天晚上12点', '2027-01-01 00:00', 'daily'),
            ('每天晚上十二点，提醒我', '2027-01-01 00:00', 'daily'),
            ('每天晚上12点提醒我睡觉', '2027-01-01 00:00', 'daily'),
            ('每日晚上十二点半，提醒我关灯', '2027-01-01 00:30', 'daily'),
            ('每天中午12点提醒我吃饭', '2026-12-31 12:00', 'daily'),
            ('每周四晚上12点提醒我交作业', '2027-01-01 00:00', 'weekly'),
            ('每周日晚上十二点提醒我查看课表', '2027-01-04 00:00', 'weekly'),
            ('今天晚上12点提醒我睡觉', '2027-01-01 00:00', 'none'),
            ('明天晚上十二点半提醒我关灯', '2027-01-02 00:30', 'none'),
            ('明天凌晨12点提醒我值班', '2027-01-01 00:00', 'none'),
        ):
            with self.subTest(text=text):
                action = desk_command(text, self.now)
                self.assertIsNotNone(action)
                self.assertEqual(action['start_at'], expected)
                self.assertEqual(action.get('repeat', 'none'), rule)
                self.assertEqual(validate_action(action), action)
        self.now = datetime(2027, 1, 1, 0, 5, tzinfo=LOCAL_ZONE)
        self.assertEqual(desk_command('每周四晚上12点半提醒我关灯', self.now)['start_at'], '2027-01-01 00:30')

    def test_invalid_seconds_and_extra_input_do_not_silently_turn_into_minutes(self):
        for text in ('2027-01-01 07:00:60', '2027-01-01 07:00:30abc', '2027-01-01 07:00:05.1234567'):
            with self.subTest(text=text):
                args = {'kind': 'event', 'start_at': text, 'title': '出门'}
                self.assertFalse(self.tools.execute('create_schedule', args)['ok'])
                self.assertIsNone(validate_action({'type': 'add_event', **args}))
        self.assertEqual(self.store.items(), [])
