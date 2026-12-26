from datetime import datetime,timedelta
from pathlib import Path
import tempfile
import unittest

from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication, QCheckBox, QPushButton

from study_pet.chat_core import build_messages,explicit_reminder_request,parse_actions,validate_action
from study_pet.chat_ui import ChatPanel
from study_pet.history import LOCAL_ZONE
from study_pet.schedule import ScheduleStore
from study_pet.storage import Store
from study_pet.ui import Companion

APP=QApplication.instance() or QApplication([])
APP.setQuitOnLastWindowClosed(False)


class ScheduleStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.now=datetime(2026,12,3,10,tzinfo=LOCAL_ZONE)
        self.s=ScheduleStore(self.temp.name,clock=lambda:self.now)

    def tearDown(self):self.temp.cleanup()

    def test_crud_deduplicate_and_summary(self):
        key=self.s.add('todo','交作业',due_at='2026-12-03 12:00',notes='检查格式')
        self.assertEqual(self.s.add('todo','交作业',due_at='2026-12-03 12:00'),key)
        self.assertEqual(len(self.s.items()),1)
        self.assertTrue(self.s.update(key,title='交论文',due_at='2026-12-04 12:00'))
        self.assertEqual(self.s.item(key)['title'],'交论文')
        self.assertIn('交论文',self.s.format_schedule_summary('tomorrow',self.now))
        self.assertEqual(self.s.find_open_by_title('论文')[0]['id'],key)
        self.assertEqual(self.s.complete(key),key)
        self.assertEqual(self.s.item(key)['status'],'done')
        self.assertTrue(self.s.reopen(key));self.assertTrue(self.s.delete(key));self.assertIsNone(self.s.item(key))

    def test_repeat_daily_weekly(self):
        for rule,days in [('daily',1),('weekly',7)]:
            key=self.s.add('event',rule,start_at='2026-12-03 15:00',repeat_rule=rule)
            next_key=self.s.complete(key)
            self.assertNotEqual(key,next_key)
            self.assertEqual(self.s.item(next_key)['status'],'open')
            self.assertEqual(datetime.fromisoformat(self.s.item(next_key)['start_at']).astimezone(LOCAL_ZONE).day,3+days)

    def test_due_snooze_and_old_expiry(self):
        key=self.s.add('event','组会',start_at='2026-12-03 10:15')
        self.assertEqual([r['id'] for r in self.s.due_reminders(self.now)],[key])
        self.s.mark_reminded(key,self.now);self.assertEqual(self.s.due_reminders(self.now),[])
        self.s.snooze(key,10,self.now);self.assertEqual(self.s.due_reminders(self.now+timedelta(minutes=9)),[])
        self.assertEqual(len(self.s.due_reminders(self.now+timedelta(minutes=10))),1)
        self.s.mark_reminded(key,self.now+timedelta(minutes=10));self.assertEqual(self.s.due_reminders(self.now+timedelta(minutes=20)),[])
        old=self.s.add('todo','旧待办',due_at='2026-12-02 10:00')
        self.assertNotIn(old,[r['id'] for r in self.s.due_reminders(self.now)])
        self.assertIsNone(self.s.add('event','坏日期',start_at='2026-02-30 12:00'))


class ScheduleActionTests(unittest.TestCase):
    def test_local_reminder_only_executes_a_single_clear_request(self):
        from study_pet.desk_commands import desk_command
        now=datetime(2026,12,31,18,tzinfo=LOCAL_ZONE)
        action=desk_command('明天下午三点半交周报，到时候提醒我',now)
        self.assertEqual((action['start_at'],action['title']),('2027-01-01 15:30','交周报'))
        for text in ('明天下午三点我要开会吗？','明天三点提醒我交周报','明天15:00我要开组会，提前十分钟提醒',
                     '明天15:00我要开会然后去吃饭','举例：明天下午三点提醒我开会'):
            with self.subTest(text=text):
                self.assertIsNone(desk_command(text,now))

    def test_explicit_chat_reminder_is_saved_and_shown_as_saved(self):
        self.assertTrue(explicit_reminder_request('帮我设个提醒，明天吃饭'))
        self.assertFalse(explicit_reminder_request('怎么设置提醒？'))
        with tempfile.TemporaryDirectory() as directory:
            store=Store(Path(directory))
            schedule=ScheduleStore(directory)
            def save(action):
                key=schedule.add('event',action['title'],start_at=action['start_at'],
                                 remind_before_minutes=action.get('remind_minutes'))
                return '已加入日程：'+action['title'] if key else '日程保存失败。'
            panel=ChatPanel(store,auto_schedule=save)
            try:
                panel.conversation_id=panel.chats.new_conversation('吃饭提醒')
                turn=panel.chats.start_turn(panel.conversation_id,'帮我设个提醒，六点十分的提醒','chat','test')
                panel._turn_id=turn
                panel._turns=panel.chats.turns(panel.conversation_id)
                panel._purpose='chat'
                panel._testing=False
                panel.on_complete('好的。\n<<ACTION {"type":"add_event","title":"去吃饭","start_at":"2099-12-03 18:10","remind_minutes":0}>>','stop')
                self.assertEqual(len(schedule.items()),1)
                self.assertIn('桌宠已确认',panel.chats.turns(panel.conversation_id)[0]['answer'])
                self.assertEqual(panel.chats.applied_actions(turn),{0})
                self.assertFalse(panel.action_layout.itemAt(0).widget().isEnabled())
            finally:
                panel.shutdown()
                panel.deleteLater()

    def test_actions_and_local_time(self):
        now=datetime(2026,12,3,10,tzinfo=LOCAL_ZONE)
        self.assertIn('2026-12-03（周四）10:00',build_messages([], '明天下午见',current_time=now)[0]['content'])
        old={'type':'add_todo','title':'复习矩阵'}
        self.assertEqual(validate_action(old),old)
        self.assertEqual(validate_action({'type':'add_todo','title':'交作业','due_at':'2026-12-04 20:00'})['due_at'],'2026-12-04 20:00')
        self.assertIsNone(validate_action({'type':'add_event','title':'组会','start_at':'2026-02-30 15:00'}))
        self.assertIsNone(validate_action({'type':'query_schedule','range':None}))
        self.assertEqual(validate_action({'type':'complete_task','title':'交作业'})['type'],'complete_task')
        lines='回答\n'+''.join('<<ACTION '+__import__('json').dumps({'type':'add_todo','title':f'待办{i}'},ensure_ascii=False)+'>>\n' for i in range(4))
        self.assertEqual(len(parse_actions(lines)[1]),3)


class ScheduleIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.c=Companion(Store(Path(self.temp.name)),tray_enabled=False,music_autostart=False)
        self.c.timer.stop();self.now=datetime(2026,12,3,10,tzinfo=LOCAL_ZONE)
        self.c.history.clock=lambda:self.now

    def tearDown(self):
        c=self.c;c.timer.stop()
        APP.aboutToQuit.disconnect(c.shutdown_audio);APP.aboutToQuit.disconnect(c.summary_service.shutdown)
        c.shutdown_vision();c.shutdown_chat();c.shutdown_audio();c.shutdown_music();c.summary_service.shutdown()
        for timer in (c.pet.canvas._animation,c.pet.canvas._click_timer,c.pet._bubble_timer,c.pet._mood_timer,c.pet._screen_timer):timer.stop()
        for w in (c.schedule_panel,c.memory_panel,c.chat_panel,c.panel,c.pet):
            if w:w.hide();w.deleteLater()
        APP.sendPostedEvents(None,QEvent.Type.DeferredDelete);APP.processEvents();self.temp.cleanup()

    def test_chat_cards_confirm_then_remind_and_respond(self):
        self.assertIn('已加入',self.c.execute_chat_action({'type':'add_event','title':'组会','start_at':'2026-12-03 10:15'}))
        self.c.on_tick();self.assertEqual(self.c.pet.bubble.reminder_kind,'schedule_due')
        key=self.c.pet.bubble.reminder_id
        self.assertIsNotNone(self.c.schedule.item(key)['reminded_at'])
        self.assertTrue(self.c.respond_to_reminder(key,'schedule_snooze'))
        self.assertIsNotNone(self.c.schedule.item(key)['snooze_until'])
        self.now+=timedelta(minutes=10);self.c._last_schedule_scan=-float('inf');self.c.on_tick()
        self.assertEqual(self.c.pet.bubble.reminder_id,key)
        self.assertTrue(self.c.respond_to_reminder(key,'schedule_done'))
        self.assertEqual(self.c.schedule.item(key)['status'],'done')

    def test_desk_chat_without_key_remembers_and_reminds_across_sessions(self):
        self.c.pet.canvas.double_clicked.emit()
        panel=self.c.chat_panel
        self.assertEqual(self.c.panel.sections.currentIndex(),1)
        def say(text):
            panel.composer.setPlainText(text)
            self.assertTrue(panel.send())
            return panel.chats.turns(panel.conversation_id)[-1]['answer']
        self.assertIn('已记下',say('记住我喜欢先听结论'))
        panel.new_conversation()
        self.assertIn('先听结论',panel.read_long_memory())
        self.assertIn('2026-12-04 15:00',say('明天下午三点我要开组会'))
        self.assertIn('开组会',say('明天有什么安排？'))
        self.assertEqual(len(self.c.schedule.items()),1)
        self.assertEqual(self.c.schedule.due_reminders(self.now),[])
        self.now+=timedelta(days=1,hours=5)
        self.c.scan_schedule()
        self.assertEqual(self.c.pet.bubble.reminder_kind,'schedule_due')
        self.c.long_memory.set_enabled(False)
        self.assertIn('已关闭',say('以后回答简短一点'))
        self.assertEqual(len(self.c.long_memory.items('preference')),1)
        self.c.pet.badge.click()
        self.assertEqual(self.c.panel.sections.currentIndex(),0)

    def test_expired_chat_reminder_is_not_saved_late(self):
        self.now=datetime(2026,12,3,19,35,tzinfo=LOCAL_ZONE)
        result=self.c.execute_chat_action(
            {'type':'add_event','title':'去吃饭','start_at':'2026-12-03 18:10','remind_minutes':0})
        self.assertIn('时间已过',result)
        self.assertEqual(self.c.schedule.items(),[])

    def test_panel_add_complete_delete_and_bubble_sizes(self):
        self.c.show_schedule();panel=self.c.schedule_panel
        self.assertEqual(self.c.panel.sections.currentIndex(),2)
        panel.kind.setCurrentIndex(1);panel.title_edit.setText('组会');panel.timed.setChecked(True)
        panel.when.setDateTime(datetime(2026,12,3,10,15))
        panel.add_item()
        key = self.c.schedule.items(status='open')[0]['id']
        def current_check():
            APP.processEvents()
            return next(c for c in panel.checklist.findChildren(QCheckBox) if c.isVisibleTo(panel.checklist))
        current_check().click()
        self.assertEqual(self.c.schedule.item(key)['status'], 'done')
        self.assertTrue(current_check().isChecked())
        header = next(b for b in panel.checklist.findChildren(QPushButton, 'section') if b.isVisibleTo(panel.checklist))
        header.click()
        self.assertFalse(any(c.isVisibleTo(panel.checklist) for c in panel.checklist.findChildren(QCheckBox)))
        panel.refresh_data()
        APP.processEvents()
        header = next(b for b in panel.checklist.findChildren(QPushButton, 'section') if b.isVisibleTo(panel.checklist))
        header.click()
        panel.filter.setCurrentIndex(panel.filter.findData('done'))
        current_check().click()
        self.assertEqual(self.c.schedule.item(key)['status'], 'open')
        panel.filter.setCurrentIndex(0)
        for scale in (70,100,160):
            self.c.pet.set_scale(scale)
            self.c.pet.say('日程提醒：组会，还有 15 分钟开始。','remind',reminder=(key,'schedule_due'))
            b=self.c.pet.bubble
            self.assertFalse(b.label.geometry().intersects(b.actions.geometry()))
            for name in ('schedule_done','schedule_snooze','schedule_focus','schedule_ack'):
                button=b.action_buttons[name]
                self.assertLessEqual(button.fontMetrics().horizontalAdvance(button.text()),button.width()-4)
        from unittest.mock import patch
        from PySide6.QtWidgets import QMessageBox
        with patch.object(QMessageBox,'question',return_value=QMessageBox.StandardButton.Yes):panel.delete_item(key, '组会')
        self.assertIsNone(self.c.schedule.item(key))

    def test_focus_ack_and_ambiguous_completion(self):
        a=self.c.schedule.add('todo','写报告第一版')
        self.c.schedule.add('todo','写报告第二版')
        self.assertIn('多项',self.c.execute_chat_action({'type':'complete_task','title':'写报告'}))
        self.assertEqual(self.c.schedule.item(a)['status'],'open')
        self.c._schedule_bubble_id=a
        self.assertTrue(self.c.respond_to_reminder(a,'schedule_ack'))
        self.c._schedule_bubble_id=a
        self.assertTrue(self.c.respond_to_reminder(a,'schedule_focus'))
        self.assertEqual(self.c.session.task,'写报告第一版')
        self.assertFalse(self.c.respond_to_reminder(a,'schedule_done'))
