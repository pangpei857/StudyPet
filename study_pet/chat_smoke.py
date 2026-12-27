"""Packaged chat protocol check using a loopback fixture, never a paid model."""
import json
from datetime import datetime, timedelta
from pathlib import Path
import time


def _check_reminders(c, panel):
    """Also exercise the packaged chat-to-SQLite-to-bubble path, without a real alarm."""
    from .history import LOCAL_ZONE

    original_clock = c.history.clock
    now = datetime(2026, 12, 31, 14, 0, 59, tzinfo=LOCAL_ZONE)
    c.history.clock = lambda: now
    try:
        assert panel.send_text('30分钟后不要提醒我喝水', from_quick=True)
        assert not c.schedule.items()
        assert panel.send_text('1分钟后，提醒我喝水', from_quick=True)
        water, = c.schedule.items()
        assert water['title'] == '喝水'
        assert datetime.fromisoformat(water['start_at']) == now + timedelta(minutes=1)
        now += timedelta(seconds=59)
        c.scan_schedule()
        assert not c.schedule.item(water['id'])['reminded_at']
        now += timedelta(seconds=1)
        c.scan_schedule()
        assert c.pet.bubble.reminder_id == water['id'] and '14:01:59' in c.pet.bubble.raw_text
        c.pet.dismiss_bubble()
        for text, days in (('每天晚上12点提醒我睡觉', 1), ('每周五晚上12点提醒我关灯', 7)):
            assert panel.send_text(text, from_quick=True)
            event, = c.schedule.find_open_by_title(text[-2:])
            now = datetime.fromisoformat(event['start_at']).astimezone(LOCAL_ZONE)
            assert now.hour == now.minute == 0
            c.scan_schedule()
            assert c.pet.bubble.reminder_id == event['id']
            c.pet.dismiss_bubble()  # No acknowledgement.
            now += timedelta(days=days)
            c.scan_schedule()
            assert datetime.fromisoformat(c.schedule.item(event['id'])['reminded_at']) == now
            assert not c.schedule.due_reminders(now)
            c.pet.dismiss_bubble()
            assert c.schedule.delete(event['id'])
    finally:
        c.history.clock = original_clock


def run(companion,preview=None):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor,QImage,QPainter
    from PySide6.QtNetwork import QSslSocket
    from PySide6.QtTest import QTest
    from .chat_core import DEFAULT_BASE
    from .chat_fixture import local_model,ANSWER
    from .chat_store import ChatStore

    def wait_for(predicate,seconds=12):
        deadline=time.monotonic()+seconds
        while not predicate() and time.monotonic()<deadline:QTest.qWait(25)
        assert predicate(),'Chat protocol check timed out'

    c=companion;c.panel.task.setText('复习第三章，弄懂三个关键概念');c.panel.duration.setValue(30)
    c.show_chat();p=c.chat_panel
    assert c.vision_controller is None
    assert not p.has_model_ready()
    assert p.send_text('我好累呀学不动了', from_quick=True)
    assert p.chats.turns(p.conversation_id)[-1]['answer']
    previous_conversations = p.chats.conversations()
    ollama = p.provider_combo.findData('ollama')
    assert ollama >= 0
    p.provider_combo.setCurrentIndex(ollama)
    p.detect_local_button.click()
    wait_for(lambda: p.detect_local_button.isEnabled() and not p.local_probe.busy)
    assert '本机' in p.status.text() or '本地模型' in p.status.text()
    assert QSslSocket.supportsSsl(),'Qt HTTPS backend missing'
    with local_model() as (server,base):
        p.base_edit.setText(base);p.key_edit.setText('test-key-not-a-real-secret');assert p.save_config()
        assert p.test_connection();wait_for(lambda:not p.client.busy)
        assert p.chats.conversations() == previous_conversations,'Connection probe must not create a conversation'
        before = len(server.requests)
        _check_reminders(c, p)
        assert not p.client.busy and len(server.requests) == before
        p.composer.setPlainText('我准备复习第三章，应该从哪里开始？');assert p.send();wait_for(lambda:not p.client.busy)
        assert ANSWER in p.transcript.toPlainText()
        assert 'TEST_REASONING' not in p.transcript.toPlainText()
        p.purpose.setCurrentIndex(1);p.composer.setPlainText('帮我把这30分钟拆成几个学习步骤。')
        assert p.send();wait_for(lambda:not p.client.busy);assert p.steps.rowCount()==3
        p.steps.item(0,0).setText('先梳理第三章的三个核心概念');p.steps.cellWidget(0,1).setValue(8)
        QTest.mouseClick(p.apply_step,Qt.MouseButton.LeftButton)
        assert c.panel.task.text()=='先梳理第三章的三个核心概念' and c.panel.duration.value()==8
        assert c.session.status.value=='idle','Selecting a task must not start a timer'
        if preview:
            path=Path(preview);path.parent.mkdir(parents=True,exist_ok=True)
            p.tabs.setCurrentIndex(0);p.status.setText('本地接口模拟验证：此预览未调用DeepSeek真实模型。');QTest.qWait(90)
            chat=p.grab();pet=c.pet.grab()
            image=QImage(chat.width()+pet.width()+100,max(chat.height(),pet.height())+60,QImage.Format.Format_ARGB32)
            image.fill(QColor('#F0EDE2'));paint=QPainter(image);paint.drawPixmap(25,30,chat)
            paint.drawPixmap(chat.width()+65,image.height()-pet.height()-25,pet);paint.end();assert image.save(str(path))
            p.tabs.setCurrentIndex(1);assert p.grab().save(str(path.with_name(path.stem+'-steps.png')))
            p.base_edit.setText(DEFAULT_BASE);p.tabs.setCurrentIndex(2)
            assert p.grab().save(str(path.with_name(path.stem+'-config.png')))
            p.base_edit.setText(base);assert p.save_config()
        server.mode='slow';p.purpose.setCurrentIndex(0);p.composer.setPlainText('给我一个小提示。')
        assert p.send();wait_for(lambda:bool(p._answer));p.client.stop();wait_for(lambda:not p.client.busy)
        turns=p.chats.turns(p.conversation_id);assert turns[-1]['status']=='stopped' and turns[-1]['answer']
        reopened=ChatStore(c.store.path.parent)
        assert reopened.latest_plan(p.conversation_id)[1]['steps'][0]['minutes']==8
        assert b'test-key-not-a-real-secret' not in p.vault.path.read_bytes()
        assert 'test-key-not-a-real-secret' not in c.store.path.read_text(encoding='utf-8')
        assert c.vision_controller is None
    c.shutdown_chat();c.panel.hide()
    if preview:
        Path(preview).with_suffix('.json').write_text(json.dumps({'passed':True,'transport':'local DeepSeek-compatible fixture',
            'streaming':True,'stop_preserves_partial':True,'plan_edit_and_handoff':True,
            'reminders':{'negation':True,'title':True,'midnight':True,'full_minute':True,'daily':True,'weekly':True},
            'credentials_encrypted':True,'https_backend':True,'real_deepseek_model_called':False},indent=2),encoding='utf-8')
    print('PASS: chat streaming, encrypted key, probe, plan editing, explicit task handoff, stop, local persistence, TLS backend',flush=True)
