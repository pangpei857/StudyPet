"""Replay labelled local clips at recording speed using the real camera pipeline.

python -m tools.evaluate_phone_use --watch videos/watch --other videos/other --seconds 12
Each clip is a single trial. No camera, desktop messages, recorded frames or saved history.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import threading
import time

from study_pet.perception import ReminderPolicy, VisionSettings
from study_pet.vision_config import VISION_LABEL
from study_pet.vision_worker import capture_loop


VIDEO_TYPES = {'.avi', '.mkv', '.mov', '.mp4', '.webm'}


def clips(paths):
    result = []
    for path in paths:
        candidates = sorted(path.iterdir()) if path.is_dir() else [path]
        files = [p.resolve() for p in candidates if p.is_file() and p.suffix.lower() in VIDEO_TYPES]
        if not files:
            raise ValueError(f'找不到可测试的视频文件，请检查 {path.name}。')
        result.extend(files)
    return result


class Trial:
    """Capture-loop sink. Process observations only, retaining aggregate counters."""
    def __init__(self, seconds):
        self.policy = ReminderPolicy(VisionSettings(phone_seconds=seconds, care_enabled=False))
        self.started = self.ended = self.first_seen = self.first_reminder = None
        self.reasons = Counter()
        self.known = self.with_phone = 0
        self.error = None

    def put_nowait(self, item):
        kind = item['type']
        now = time.monotonic()
        if kind == 'error':
            self.error = item['text']
        elif kind == 'ready':
            self.started = now
        elif kind == 'ended':
            self.ended = now
        elif kind == 'observation' and self.started is not None:
            self.observe(item['observation'].freshened(now), now - self.started)

    def cancel_join_thread(self):
        pass  # No background queue or saved preview frames.

    def observe(self, observation, elapsed):
        current = observation.phone_in_use
        reason = observation.phone_attention.reason if observation.phone_attention else 'model'
        self.reasons[reason] += 1
        self.known += current is not None
        self.with_phone += bool(observation.phones and observation.phone_fresh)
        if current and self.first_seen is None:
            self.first_seen = round(elapsed, 3)
        event = self.policy.update(observation, focus_active=True)
        if event and event.kind == 'phone' and self.first_reminder is None:
            self.first_reminder = round(elapsed, 3)

    def result(self, expected):
        if self.error:
            raise RuntimeError(self.error)
        if not self.reasons or self.reasons['model'] or self.started is None or self.ended is None:
            raise RuntimeError('缺少有效的识别输出，请检查本地模型和视频长度。')
        duration = self.ended - self.started
        if duration < self.policy.settings.phone_seconds:
            raise ValueError('视频短于手机提醒阈值，请使用更长的片段。')
        n = self.reasons.total()
        return dict(expected=expected, triggered=self.first_reminder is not None,
                    seconds=round(duration, 2), first_watch_s=self.first_seen,
                    first_reminder_s=self.first_reminder, observations=n,
                    unknown_share=round(1-self.known/n, 3),
                    phone_visible_share=round(self.with_phone/n, 3), states=dict(self.reasons))


def summarize(rows):
    tp = sum(r['triggered'] and r['expected'] for r in rows)
    fp = sum(r['triggered'] and not r['expected'] for r in rows)
    fn = sum(not r['triggered'] and r['expected'] for r in rows)
    tn = len(rows) - tp - fp - fn
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                precision=round(tp/(tp+fp), 4) if tp+fp else None,
                recall=round(tp/(tp+fn), 4) if tp+fn else None,
                false_positive_rate=round(fp/(fp+tn), 4) if fp+tn else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', type=Path, nargs='+', default=[], help='持续看手机的文件或目录')
    parser.add_argument('--other', type=Path, nargs='+', default=[], help='不应触发的文件或目录')
    parser.add_argument('--seconds', type=int, default=VisionSettings().phone_seconds)
    args = parser.parse_args()
    if not 3 <= args.seconds <= 60:
        parser.error('提醒时间须在 3 至 60 秒之间。')
    trials = []
    try:
        jobs = [(p, label) for group, label in ((args.watch, True), (args.other, False)) for p in clips(group)]
        if not jobs or len(set(p for p, _ in jobs)) != len(jobs):
            raise ValueError('请提供至少一个视频，每个文件只能使用一次。')
        for number, (path, expected) in enumerate(jobs, 1):
            print(f'正在回放 {number}/{len(jobs)}', file=sys.stderr, flush=True)
            trial = Trial(args.seconds)
            capture_loop(trial, threading.Event(), str(path))
            trials.append(trial.result(expected))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(detector_and_pose=VISION_LABEL, threshold_s=args.seconds,
                          summary=summarize(trials), clips=trials), indent=2))


if __name__ == '__main__':
    main()
