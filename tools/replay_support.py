"""Replay synthetic traces through Momo's real Qt coordinator in a temporary profile.

Run with .venv/Scripts/python.exe tools/replay_support.py [--json]. No device,
network, existing profile or private study trace is required. Expected windows
are engineering test contracts, not annotations from an experiment.
"""
import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

if __name__ == '__main__':
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    os.environ.setdefault('QT_LOGGING_RULES', 'qt.qpa.*=false')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

from study_pet.activity_sensing import ActivitySample
from study_pet.history import KIND_LABELS, LOCAL_ZONE, parse
from study_pet.perception import Box, FaceFeatures, FeedbackEvent, Observation, PhoneAttention
from study_pet.storage import Store
from study_pet.ui import Companion
from study_pet.vision_behavior import VisualCueSnapshot


@dataclass(frozen=True)
class Scene:
    name: str
    description: str
    duration: int
    window: tuple[int, int] | None = None
    kind: str = ''
    candidates: tuple[tuple[int, str], ...] = ()


# t=0 is the first observed second of each independent study round.
SCENES = [
    Scene('typing', '持续输入，期间收到普通候选', 80, candidates=((10,'care'),)),
    Scene('reading', '安静阅读，只有停留时长', 100),
    Scene('reference', '文献和笔记往返切换', 90, candidates=((35,'care'),)),
    Scene('meeting', '会议持续到候选过期之后', 82, candidates=((6,'care'),)),
    Scene('thinking', '静读初期有两个姿势和表情线索', 15),
    Scene('returned', '休闲窗口切回学习后才停笔', 38),
    Scene('put_down', '放下手机后才停笔，行为记录关', 16),
    Scene('positive', '等待中出现新的正向线索', 24, candidates=((1,'care'),)),
    Scene('ending', '本轮最后几秒出现普通候选', 59, candidates=((54,'care'),)),
    Scene('continued', '手机线索持续到停笔，行为记录关', 16, (8, 12), 'phone'),
    Scene('entertainment', '休闲窗口持续停留且没有输入', 48, (18, 27), 'distracted'),
    Scene('stuck', '停笔后两类较强线索持续出现', 30, (18, 23), 'confused'),
    Scene('chat', '刚聊完，等交谈保护期结束', 45, (30, 33), 'care', ((1,'care'),)),
    Scene('competition', '两条不同优先度候选争用同一空隙', 17, (8, 12), 'phone',
          ((4,'care'),(5,'phone'))),
    Scene('break', '休息已到点，连续输入后出现空隙', 120, (86, 91), 'break_due'),
    # Six 15-second bursts separated by 4 s / 9 s gaps, then the same test gap.
    Scene('short_gaps', '本轮以往停顿均约 4 秒，这次多等一秒', 136, (134, 135), 'care', ((133,'care'),)),
    Scene('long_gaps', '本轮以往停顿均约 9 秒，这次正常邀请', 166, (163, 164), 'care', ((163,'care'),)),
]


def sample(scene, t, now):
    name = scene.name
    cat, token, idle = 'neutral', 'one', 5.
    if name in {'typing','continued','put_down','competition','positive','break','stuck'}:
        pause = {'positive':15,'break':86,'typing':999,'stuck':19}.get(name, 8)
        idle = max(.2, t - pause + 4)
        cat = 'study'
    elif name in {'reading','thinking'}:
        cat, idle = 'study', t + 9
    elif name == 'reference':
        cat, token, idle = 'study', str(int(t // 6) % 2), t % 6
    elif name == 'returned':
        cat, token, idle = ('entertainment','other',.5) if t < 24 else ('study','one',5.)
    elif name == 'entertainment':
        cat, idle = 'entertainment', 6.
    elif name in {'short_gaps','long_gaps'}:
        cycle = 19 if name=='short_gaps' else 24
        phase = (t - 1) % cycle + 1 if t <= cycle * 6 else t - cycle * 6
        cat, idle = 'study', max(0., phase - 15)
    return ActivitySample(now, cat, token, idle, name=='meeting' and t < 75)


def phone_frame(now, looking):
    face, phone = Box(.2,.1,.4,.3), Box(.4,.4,.6,.8)
    return Observation(now, faces=(face,), face_features=(FaceFeatures(face),),
        phones=(phone,) if looking else (),
        hands=(tuple((.5,.6) for _ in range(8)),) if looking else (),
        phone_attention=PhoneAttention(now,None,True,'looking',phone) if looking else None)


def drive(c, scene):
    start = datetime(2026, 12, 20, 10, tzinfo=LOCAL_ZONE)
    t = 0.
    clock = lambda: 1000. + t
    wall = lambda: start + timedelta(seconds=t)
    c.timer.stop()
    c.session.clock = c.reminder_gate.clock = clock
    c.session.wall_clock = c.history.clock = c.memory.clock = wall
    c.activity_sampler = lambda now: sample(scene, t, now)
    c.set_activity_sensing(True)
    c.select_privacy('rules')
    c.set_care_mode('supportive')
    c.set_research(True)
    # A simulated study second elapses much faster than one real second.
    # Pair the normal opt-in records with the replay clock, never the host clock.
    logged_at = []
    write = c.research.log

    def record(*args, **kwargs):
        written = write(*args, **kwargs)
        if written:
            logged_at.append(t)
        return written

    c.research.log = record
    c.panel.duration.setValue(1 if scene.name=='ending' else 10)
    c.panel.task.setText('合成场景中的阅读任务')
    if scene.name == 'break':
        c.coach.configure(interval_minutes=1)
    c.begin()
    if scene.name == 'chat':
        c._last_chat_sent_at, c._last_chat_session_id = clock(), c.session.round_id

    with_phone = scene.name in {'continued','put_down'}
    if with_phone:
        with patch('study_pet.camera.VisionController.refresh_devices'):
            c.show_camera()
        camera = c.camera_panel
        camera.controller.state = 'running'
        camera.phone_duration.setValue(3)
        camera.record.setChecked(False)
        camera.behaviors.wall_anchor, camera.behaviors.mono_anchor = wall(), clock()

    hz = 4 if with_phone else 1
    for index in range(1, scene.duration * hz + 1):
        t = index / hz
        if scene.name in {'stuck','thinking'}:
            c.receive_visual_cues(VisualCueSnapshot(clock(), valid_face=True, expression_score=.58,
                                                  expression_seconds=5., hand_face_seconds=6.))
        if scene.name=='positive' and t==3:
            c.receive_visual_cues(VisualCueSnapshot(clock(), valid_face=True, smile_score=.9, smile_seconds=.6))
        c.on_tick()
        if with_phone:
            camera.on_observation(phone_frame(clock(), scene.name=='continued' or t<6))
        for at, kind in scene.candidates:
            if t == at:
                c.route_vision_event(FeedbackEvent(kind, '模拟候选', 'care'))
    events = sorted(c.history.reminders(), key=lambda r:r['created_at'])
    records = []
    if c.research.path.exists():
        records = [json.loads(line) for line in c.research.path.read_text(encoding='utf-8').splitlines()]
        for entry, at in zip(records, logged_at, strict=True):
            entry['replay_second'] = at
    return [(float((parse(r['created_at'])-start).total_seconds()), r['kind']) for r in events], records


def score(scene, events):
    if not scene.window:
        return '误打扰' if events else '静默正确'
    if not events:
        return '漏掉'
    if len(events) > 1:
        return '重复'
    when, kind = events[0]
    if kind != scene.kind:
        return '类型不符'
    if when < scene.window[0]:
        return '过早'
    if when > scene.window[1]:
        return '过晚'
    return '窗口内一次'


def replay(scene, app):
    with tempfile.TemporaryDirectory(prefix='momo-support-') as folder:
        c = Companion(Store(Path(folder)), tray_enabled=False, music_autostart=False)
        try:
            events, records = drive(c, scene)
        finally:
            app.aboutToQuit.disconnect(c.shutdown_audio)
            app.aboutToQuit.disconnect(c.summary_service.shutdown)
            c.shutdown_vision()
            c.shutdown_audio()
            c.shutdown_chat()
            c.shutdown_music()
            c.summary_service.shutdown()
            for widget in (c.camera_panel,c.chat_panel,c.panel,c.pet):
                if widget is not None:
                    widget.hide()
                    widget.deleteLater()
            app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            app.processEvents()
    return dict(scene=scene.name, description=scene.description, window=scene.window, target=scene.kind,
                observed=events, verdict=score(scene, events),
                decisions=[dict(second=r['replay_second'],kind=r['event_kind'],
                                action=r['decision']['action_level'], queued=r['decision']['queued'],
                                reason=r['decision'].get('reason','') or r['decision']['dropped_reason'],
                                strategy=r['context_features'].get('strategy',''))
                           for r in records if r.get('stage','decision')=='decision'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true', help='Output only controlled scene results as JSON')
    args = parser.parse_args()
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    results = [replay(scene, app) for scene in SCENES]
    passed = sum(row['verdict'] in {'静默正确','窗口内一次'} for row in results)
    if args.json:
        print(json.dumps(results,ensure_ascii=False,indent=2))
    else:
        for row in results:
            actual = '、'.join(f'{KIND_LABELS[kind]} {at:g}s' for at, kind in row['observed']) or '无气泡'
            expected = '静默' if not row['window'] else '{}–{}s'.format(*row['window'])
            print(f"{row['description']} | 预期 {expected} | 实际 {actual} | {row['verdict']}")
        print(f'工程场景通过 {passed}/{len(results)}。不代表学生体验或学习成效。')
    return 0 if passed==len(results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
