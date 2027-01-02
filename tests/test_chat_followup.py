"""Local chat follow-ups use live user turns, not saved conversation text."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from study_pet.chat_followup import ChatFollowups
from study_pet.chat_store import ChatStore
from study_pet.history import LOCAL_ZONE
from study_pet.support_dialogue import topic_for


class ChatFollowupTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name) / '本地测试'
        self.now = datetime(2026, 12, 31, 21, tzinfo=LOCAL_ZONE)
        self.tomorrow = (self.now + timedelta(hours=12)).astimezone(timezone.utc)
        self.chats = ChatStore(self.directory)
        self.conversation = self.chats.new_conversation('学习')
        self.followups = ChatFollowups(self.directory)

    def say(self, text, *, answer='收到', purpose='chat', status='complete', enabled=True):
        key = self.chats.start_turn(self.conversation, text, purpose, 'offline')
        self.assertTrue(self.chats.update_turn(key, answer, status))
        turn, = self.chats.turns(self.conversation, limit=1)
        self.followups.observe(turn, self.now, enabled)
        return turn

    def test_restart_keeps_only_fixed_topic_and_one_source_until_consumed(self):
        original = '我最近在写毕业论文的时候一直卡住了'
        turn = self.say(original, answer='不会出现在跟进中的模型回复')
        restarted = ChatFollowups(self.directory)
        candidate = restarted.due(self.tomorrow, True)
        self.assertEqual(candidate.turn_id, turn['id'])
        self.assertEqual(candidate.topic, 'writing')
        self.assertEqual(candidate.created_at, self.now)
        self.assertIn('昨天提到的论文', candidate.message)
        self.assertNotIn('毕业', str(candidate))
        self.assertNotIn('模型回复', str(candidate))
        self.assertNotIn(original.encode(), self.chats.path.read_bytes())
        with closing(sqlite3.connect(self.chats.path)) as conn:
            row, = conn.execute('SELECT * FROM chat_followups').fetchall()
            self.assertEqual(row, (turn['id'], 'writing', self.now.astimezone(timezone.utc).isoformat(timespec='microseconds')))
        self.assertEqual(candidate, self.followups.due(self.tomorrow, True))
        self.assertTrue(restarted.consume(candidate.turn_id))
        self.assertFalse(self.followups.consume(candidate.turn_id))
        self.followups.observe(turn, self.now, True)
        self.assertIsNone(ChatFollowups(self.directory).due(self.tomorrow, True))

    def test_only_explicit_self_report_and_matching_local_support_card(self):
        for text, topic in (('论文写不下去了', 'writing'), ('我论文写不出来，怎么办？', 'writing'),
                            ('我不知道论文怎么写', 'writing'), ('论文不知道怎么写', 'writing'),
                            ('我不知道这篇论文该怎么写', 'writing'), ('我的代码报错了', 'code'),
                            ('这篇论文我看不懂', 'reading'), ('我不会做这道题', 'practice'),
                            ('我做推导有点卡住了', 'proof'), ('我在调试代码，总是报错', 'code'),
                            ('准备PPT没什么头绪', 'slides'), ('我记不住单词', 'recall')):
            with self.subTest(text=text):
                turn = self.say(text)
                candidate = self.followups.due(self.tomorrow, True)
                self.assertEqual(candidate.turn_id, turn['id'])
                self.assertEqual(candidate.topic, topic)
                self.assertEqual(topic_for(candidate.task_label), topic)
                self.assertEqual(topic_for(candidate.draft), topic)

    def test_no_guess_from_quotes_negations_third_parties_private_details_or_failed_requests(self):
        for text in ('开始写论文', '论文怎么写？', '我不是写不下去', '论文不再卡住了',
                     '论文写不下去了，不过现在解决了', '论文写不下去了，不要记这个',
                     '论文写不下去了，先别跟进', '如果论文写不下去了怎么办？',
                     '例句：我论文写不下去了', '他说论文写不下去了', '朋友的论文写不下去了',
                     '“我论文写不下去了”', '请翻译「这道题我不会做」', '我论文写不下去了吗？',
                     '我有点卡住了', '密码是123，论文写不下去', '我身体不舒服，论文写不下去',
                     '论文写不下去，老师邮箱 test@example.org', '这题不会做，明天提醒我'):
            with self.subTest(text=text):
                self.say(text, answer='我写论文卡住了')
                self.assertIsNone(self.followups.due(self.tomorrow, True))
        self.say('这题我不会做', purpose='plan')
        for status in ('pending', 'stopped', 'error'):
            self.say('这题我不会做', status=status)
        self.assertIsNone(self.followups.due(self.tomorrow, True))

    def test_time_boundaries_and_local_day_rollover(self):
        self.say('论文写不下去了')
        for offset in (-1, 0, 119):
            self.assertIsNone(self.followups.due(self.now + timedelta(minutes=offset), True))
        for hours, label in ((2, '早些时候'), (3, '昨天'), (27, '前天')):
            candidate = self.followups.due(self.now + timedelta(hours=hours), True)
            self.assertTrue(candidate.message.startswith(label))
        self.assertIsNone(self.followups.due(self.now + timedelta(hours=48), True))
        self.assertIsNone(ChatFollowups(self.directory).due(self.tomorrow, True))

    def test_stop_resolution_and_opt_out_clear_instead_of_postponing(self):
        for text in ('已经解决了', '论文终于写完了', '不用再提了', '你别再跟进论文了',
                     '已解决', '请停止追问', '我先自己来', '先别打扰我', '我论文写完了',
                     '不用再问了', '以后不问了', '已经解决', '别再问我这个了', '刚才的问题已经搞定了，谢谢'):
            with self.subTest(text=text):
                self.say('论文写不下去了')
                self.say(text)
                self.assertIsNone(ChatFollowups(self.directory).due(self.tomorrow, True))
        self.say('论文写不下去了', enabled=False)
        self.assertIsNone(self.followups.due(self.tomorrow, True))
        self.say('论文写不下去了')
        self.assertIsNone(self.followups.due(self.tomorrow, False))
        self.assertIsNone(ChatFollowups(self.directory).due(self.tomorrow, True))

    def test_unrelated_reminders_other_topics_and_unresolved_questions_leave_original_intact(self):
        source = self.say('论文写不下去')
        for text in ('30分钟后不要提醒我喝水', '不用提醒我喝水', '别在明天下午三点提醒我交论文',
                     '30分钟后别提醒我写论文', '待办已经完成了', '喝水提醒已经解决了',
                     '这道题做完了', '我的代码修好了', '作业不用再问了', '不用再问我代码了',
                     '我在查资料', '论文还没有写完', '我论文写完了吗？', '我不知道论文写完了吗'):
            with self.subTest(text=text):
                self.say(text)
                item = ChatFollowups(self.directory).due(self.tomorrow, True)
                self.assertIsNotNone(item)
                self.assertEqual(item.turn_id, source['id'])

    def test_named_resolutions_only_close_the_matching_difficulty(self):
        for issue, solved in (('这道题我不会做', '这道题做完了'),
                              ('我的代码报错了', '我的代码修好了'),
                              ('这篇论文我看不懂', '这篇论文我看懂了'),
                              ('我的论文写不下去了', '论文不用再问了')):
            with self.subTest(solved=solved):
                self.say(issue)
                self.assertIsNotNone(self.followups.due(self.tomorrow, True))
                self.say(solved)
                self.assertIsNone(self.followups.due(self.tomorrow, True))

    def test_unresolved_then_newer_topic_replaces_older_without_backlog(self):
        old = self.say('我代码调不通')
        self.say('还没解决')
        self.assertEqual(self.followups.due(self.tomorrow, True).turn_id, old['id'])
        new = self.say('公式推不出来')
        self.assertFalse(self.followups.consume(old['id']))
        self.assertEqual(self.followups.due(self.tomorrow, True).turn_id, new['id'])
        self.assertTrue(self.followups.consume(new['id']))
        self.assertIsNone(self.followups.due(self.tomorrow, True))

    def test_deleted_or_invalid_source_cannot_be_delivered(self):
        for change in ('DELETE FROM turns WHERE id=?', "UPDATE turns SET status='stopped' WHERE id=?"):
            turn = self.say('论文写不下去了')
            self.assertIsNotNone(self.followups.due(self.tomorrow, True))
            with closing(sqlite3.connect(self.chats.path)) as conn, conn:
                conn.execute(change, (turn['id'],))
            self.assertFalse(self.followups.consume(turn['id']))
            self.assertIsNone(self.followups.due(self.tomorrow, True))

    def test_no_database_created_before_chat_and_bad_metadata_is_discarded(self):
        fresh = ChatFollowups(self.directory / '空档案')
        self.assertIsNone(fresh.due(self.tomorrow, True))
        self.assertTrue(fresh.clear())
        self.assertFalse(fresh.path.exists())
        self.say('这题我不会做')
        with closing(sqlite3.connect(self.chats.path)) as conn, conn:
            conn.execute("UPDATE chat_followups SET created_at='broken',topic='arbitrary text'")
        self.assertIsNone(self.followups.due(self.tomorrow, True))
