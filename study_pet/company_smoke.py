"""Frozen-app check for local invitations in an isolated, synthetic profile."""
from datetime import datetime, timedelta
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from PySide6.QtWidgets import QApplication

from .focus import Status
from .history import LOCAL_ZONE


def run(c, preview=None):
    c.timer.stop()
    c.store.save(model_privacy='rules', company_followup=True)
    wall = datetime(2026, 12, 27, 10, tzinfo=LOCAL_ZONE)
    clock = 1000.
    c.history.clock = c.session.wall_clock = lambda: wall
    c.session.clock = c.reminder_gate.clock = lambda: clock
    c.company.reset_idle()
    c.pet.dismiss_bubble()
    captures = []
    bubble = c.pet.bubble

    def advance(seconds):
        nonlocal clock, wall
        wall += timedelta(seconds=seconds)
        clock += seconds
        c.on_tick()
        QApplication.processEvents()

    def capture(label):
        if preview:
            path = Path(preview)
            path.parent.mkdir(parents=True, exist_ok=True)
            image = path if not captures else path.with_name(path.stem + '-' + label + '.png')
            assert c.pet.grab().save(str(image))
        captures.append(label)

    def record(start, minutes):
        row = SimpleNamespace(round_id=uuid4().hex, task='模拟学习', kind='focus',
                              duration=minutes*60, started_at=start)
        key = c.history.ensure_session(row)
        c.history.checkpoint(key, minutes*60, 'completed', now=start + timedelta(minutes=minutes))

    advance(190)
    assert c.company.active.kind == 'hello' and c.chat_panel is None
    capture('hello')
    answer = c.company.active.answer
    bubble.action_buttons['reveal'].click()
    assert bubble.raw_text == answer
    c.pet.dismiss_bubble()
    c.show_schedule()
    key = c.schedule.add('todo', '读完文章')
    c.schedule_panel.set_completed(key, '读完文章', True)
    advance(3)
    assert '完成' in bubble.raw_text and not bubble.reminder_id
    capture('done')
    c.pet.dismiss_bubble()
    c.panel.hide()
    c.show_chat()
    assert c.chat_panel.send_text('我论文写不下去了')
    c.panel.hide()
    c.pet.dismiss_bubble()
    QApplication.processEvents()
    advance(86400)
    assert c.company.active.kind == 'followup'
    capture('followup')
    bubble.action_buttons['hint_step'].click()
    assert c.chat_panel.support_card.task == '写论文'
    assert len(c.chat_panel._turns) == 1
    c.chat_panel.support_card.finish()
    c.panel.hide()
    QApplication.processEvents()
    for days in (1, 2, 3):
        record(wall + timedelta(days=1-days), 25)
    advance(86400)
    assert c.company.active.kind == 'habit'
    capture('habit')
    bubble.action_buttons['goal'].click()
    assert c.session.status == Status.IDLE
    c.panel.hide()
    QApplication.processEvents()
    for offset in (79, 53, 27):
        record(wall + timedelta(days=1, minutes=-offset), 25)
    advance(86400)
    assert c.company.active.kind == 'load'
    capture('load')
    bubble.action_buttons['pause_now'].click()
    assert c.session.kind == 'break' and c.session.status == Status.RUNNING
    assert c.vision_controller is None and c.audio_sensing is None and not c.activity_enabled
    assert not c.chat_panel.client.busy
    if preview:
        Path(preview).with_suffix('.json').write_text(json.dumps({
            'passed': True, 'scenarios': captures, 'camera': False, 'audio': False,
            'activity': False, 'model': False, 'clock': 'synthetic',
        }, indent=2), encoding='utf-8')
