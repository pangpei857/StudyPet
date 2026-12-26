"""Isolated desktop regression for proactive coaching and source-linked records.

Synthetic observations verify integration, not real-camera recognition accuracy.
No camera, microphone, API key, or remote service is used.
"""
from datetime import timedelta
import json
from pathlib import Path
from unittest.mock import patch


def run(c,preview=None):
    from PySide6.QtTest import QTest
    import numpy as np
    import sounddevice
    from .audio_sensing import LiveSighDetector, YAMNet
    from .focus import Status
    from .history import utc_now,stamp,local_day
    from .perception import FeedbackEvent
    assert sounddevice.InputStream
    # Import only. No microphone, dictation model download, or transcription.
    import sherpa_onnx
    assert callable(sherpa_onnx.OfflineRecognizer.from_sense_voice)
    detector=LiveSighDetector()
    try:
        silence = np.zeros(round(16000 * detector.model.window_seconds), dtype=np.float32)
        scores = detector.model.scores(silence, 16000)
        if detector.surround:
            assert scores.max() < detector.model.thresholds['balanced']
        else:
            assert scores.get('Silence', 0) > .5
    finally:detector.model.close()
    if detector.surround:
        fallback = YAMNet()
        try:
            scores = fallback.scores(np.zeros(16000, dtype=np.float32), 16000)
            assert scores.get('Silence', 0) > .5
        finally:
            fallback.close()
    c.timer.stop();mono=[1000.];wall=[utc_now()]
    c.session.clock=lambda:mono[0];c.session.wall_clock=lambda:wall[0]
    c.history.clock=lambda:wall[0];c.reminder_gate.clock=lambda:mono[0]
    c.coach.configure(interval_minutes=1,global_cooldown_seconds=0,kind_cooldown_seconds=0)

    def advance(seconds):
        for _ in range(seconds):
            mono[0]+=1;wall[0]+=timedelta(seconds=1);c.on_tick()

    c.panel.task.setText('测试：学习状态转移，整理练习思路');c.panel.duration.setValue(25);c.begin()
    original=c.session.round_id;start=wall[0]
    assert not c.memory.enabled and c.memory.set_enabled(True)
    advance(20)
    c.receive_behavior({'id':'smoke-presence','type':'presence','started_at':stamp(start),
        'ended_at':stamp(wall[0]),'duration':20.,'status':'closed','evidence':{'synthetic':True}})
    phone=c.receive_behavior({'id':'smoke-phone','type':'phone','started_at':stamp(start+timedelta(seconds=5)),
        'ended_at':stamp(wall[0]),'duration':15.,'status':'closed','evidence':{'synthetic':True}})
    assert phone
    reminder=c.present_reminder(FeedbackEvent('phone','测试：手机线索需要用户确认。','remind',behavior_id='smoke-phone'),'vision')
    assert c.respond_to_reminder(reminder,'research')
    advance(40)
    due=[r for r in c.history.reminders(session_id=original) if r['kind']=='break_due']
    assert len(due)==1
    if preview:
        path=Path(preview);path.parent.mkdir(parents=True,exist_ok=True)
        c.show_panel();QTest.qWait(80)
        assert c.panel.grab().save(str(path))
        assert c.pet.grab().save(str(path.with_name(path.stem+'-pet.png')))
    before=c.session.remaining
    assert c.respond_to_reminder(due[0]['id'],'rest_now')
    assert c._suspended_focus.round_id==original and c.session.kind=='break'
    advance(300)
    assert c.session.status==Status.COMPLETED and c.coach.streak_seconds==0
    assert any(r.reminder_id==due[0]['id'] and r.outcome=='rested' for r in c.memory.recent())
    c.toggle()
    assert c.session.round_id==original and c.session.remaining==before
    advance(10)
    turn=c.summary_service.chats.start_turn(c.summary_service.chats.new_conversation('测试学习对话'),
        '为什么要明确状态定义？','chat','local-fixture',session_id=original,context_snapshot={'task':c.session.task})
    c.summary_service.chats.update_turn(turn,'状态定义明确后，才能推导转移条件和边界。','complete')
    c.stop()
    summary=c.history.learning_summary('session',original)
    assert summary and summary['facts']['study_seconds']==70
    assert summary['facts']['behaviors']['phone']['research']==1
    assert turn in summary['facts']['source_turn_ids']
    assert c.history.learning_summary('day',local_day(wall[0]))
    c.show_history();QTest.qWait(80)
    if preview:
        assert c.history_panel.grab().save(str(path.with_name(path.stem+'-history.png')))
        with patch('study_pet.camera.VisionController.refresh_devices'):c.show_camera()
        QTest.qWait(80)
        assert c.camera_panel.grab().save(str(path.with_name(path.stem+'-camera.png')))
    check_adaptive_support(c,advance,preview)
    if preview:
        path.with_suffix('.json').write_text(json.dumps({'passed':True,'study_seconds':70,
            'rest_seconds':300,'original_round_restored':True,'behavior_feedback_linked':True,
            'dialogue_linked':True,'local_summary_saved':True,'camera_started':False,
            'network_called':False,'offline_audio_model':True,'memory_rest_outcome':True,
            'adaptive_support':True,'feedback_changes_next_method':True,'timing_review_saved':True,
            'observations':'synthetic; does not measure camera or microphone accuracy'},
            ensure_ascii=False,indent=2),encoding='utf-8')
    print('PASS: proactive rest, task recovery, support memory, study summaries and offline audio model; no live sensors or network',flush=True)


def check_adaptive_support(c, advance, preview):
    """Exercise the shipped UI and schema, including giving the learner control."""
    from PySide6.QtTest import QTest
    from .activity_sensing import ActivitySample
    from .perception import FeedbackEvent

    c.select_privacy('rules')
    c.memory.clock = c.history.clock
    c.set_research(True)
    c.coach.configure(interval_minutes=60, global_cooldown_seconds=0, kind_cooldown_seconds=0)
    c.panel.task.setText('精读论文的方法部分')
    c.panel.duration.setValue(25)
    state = dict(idle_seconds=.1)
    c.activity_sampler = lambda ts: ActivitySample(ts, 'study', 'paper', **state)
    c.set_activity_sensing(True)
    c.begin()
    cue = FeedbackEvent('care', 'synthetic candidate', 'care')
    assert c.route_vision_event(cue) is None and 'care' in c.thoughts.pending
    state['idle_seconds'] = 5
    advance(1)
    key = c.pet.bubble.reminder_id
    assert key and c.pet.bubble.reminder_kind=='care'
    with patch('study_pet.chat_network.ChatClient.start') as network:
        c.pet.bubble.action_buttons['help'].click()
        card = c.chat_panel.support_card
        assert card.isVisible() and '证据' in card.step.text()
        if preview:
            QTest.qWait(60)
            path = Path(preview)
            assert c.panel.grab().save(str(path.with_name(path.stem+'-support.png')))
        card.alternate.click()
        assert card.method=='check'
        card.useful.click()
        network.assert_not_called()
    saved = next(row for row in c.memory.recent() if row.reminder_id==key)
    assert saved.ratings == {'hint':'unhelpful', 'check':'helpful'}
    c.panel.hide()
    advance(120)
    c.stop()
    review = c.session_card
    assert review and review.timing.isVisible() and not review.timing.currentData()
    review.timing.setCurrentIndex(review.timing.findData('right'))
    review.save.click()
    rated = next(row for row in c.memory.recent() if row.reminder_id==key)
    assert rated.timing=='right' and rated.ratings==saved.ratings
    c.begin()
    assert c.route_vision_event(cue)
    assert '自检' in c.pet.bubble.action_buttons['help'].text()
    rows = [json.loads(line) for line in c.research.path.read_text(encoding='utf8').splitlines()]
    assert any(row['decision']['action_level']=='A2' for row in rows)
    assert {row['feedback']['outcome'] for row in rows if row['stage']=='outcome'}=={'helpful','unhelpful'}
    assert any(row['event_id']==key and row['feedback']['timing']=='right' for row in rows)
    assert c.session.task not in c.research.path.read_text(encoding='utf8')
