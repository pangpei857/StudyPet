"""Multimodal fusion for confusion (stuck) and distraction states.

Separates state estimation (Level 1 subtle ambient cue vs. Level 2 confirmed
need) from interruptibility timing (never interrupting active typing).
"""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
from uuid import uuid4

from .activity_sensing import ActivitySummary
from .perception import FeedbackEvent, VisionSettings
from .vision_behavior import VisualCueSnapshot


@dataclass(frozen=True)
class StateEstimate:
    timestamp: float
    confused_score: float = 0.0
    confused_level: int = 0  # 0: none, 1: subtle cue, 2: confirmed
    confused_reasons: tuple[str, ...] = ()
    distracted_score: float = 0.0
    distracted_level: int = 0  # 0: none, 1: subtle cue, 2: confirmed
    distracted_reasons: tuple[str, ...] = ()
    convenient_to_ask: bool = True
    ambient_cue: str | None = None  # 'thinking_cue' | 'attention_cue' | None
    feedback_event: FeedbackEvent | None = None
    behavior_events: tuple[dict, ...] = ()
    deferred_event: FeedbackEvent | None = None
    distraction_kind: str = 'general'
    confusion_dimensions: int = 0


class MultimodalStateEstimator:
    """Fuse visual sub-cues, audio sigh candidates, and desktop activity."""
    MAX_GAP = 5.0
    CONFIRM_HOLD_SECONDS = 2.0

    def __init__(self, settings: VisionSettings | None = None):
        self.settings = settings or VisionSettings()
        self.reset()

    def reset(self):
        self._last: float | None = None
        self._wall_anchor: datetime | None = None
        self._mono_anchor: float | None = None
        self._segments: dict[str, dict] = {}
        self._announced: set[str] = set()
        self._last_emitted_at: dict[str, float] = {}
        self._output: list[dict] = []
        self._emit_records = True
        self.latest = StateEstimate(0.0)

    def _wall(self, mono_t: float, wall_now: datetime | None = None) -> str:
        if wall_now is not None:
            self._wall_anchor = wall_now.astimezone(timezone.utc)
            self._mono_anchor = mono_t
        elif self._wall_anchor is None or self._mono_anchor is None:
            self._wall_anchor = datetime.now(timezone.utc)
            self._mono_anchor = mono_t
        return (self._wall_anchor + timedelta(seconds=mono_t - self._mono_anchor)).isoformat(timespec='microseconds')

    def _emit_segment(self, seg: dict, closed: bool = False):
        if not seg['confirmed'] or not self._emit_records:
            return
        self._output.append({
            'id': seg['id'],
            'type': seg['type'],
            'started_at': self._wall(seg['start']),
            'ended_at': self._wall(seg['end']),
            'duration': round(seg['duration'], 4),
            'status': 'closed' if closed else 'ongoing',
            'evidence': dict(seg['evidence']),
        })
        seg['emitted'] = seg['end']

    def _close_segment(self, kind: str):
        seg = self._segments.pop(kind, None)
        if seg is not None:
            self._announced.discard(seg['id'])
            self._emit_segment(seg, closed=True)

    def active_episode(self, kind, now):
        """Ephemeral identity for revalidation, even if saving behaviors is off."""
        seg = self._segments.get(kind)
        if seg and seg['confirmed'] and seg['active'] and 0 <= now - seg['last_positive'] <= 2:
            return seg['id']
        return None

    def _track_segment(self, kind: str, active: bool, now: float, dt: float, evidence: dict):
        seg = self._segments.get(kind)
        if active:
            if seg is not None and not seg['active'] and now - seg['last_positive'] > 2.5:
                self._close_segment(kind)
                seg = None
            if seg is None:
                seg = {
                    'id': uuid4().hex,
                    'type': kind,
                    'start': now,
                    'end': now,
                    'duration': 0.0,
                    'last_positive': now,
                    'active': True,
                    'confirmed': False,
                    'emitted': -math.inf,
                    'evidence': evidence,
                }
                self._segments[kind] = seg
            elif seg['active']:
                seg['duration'] += dt
            seg['end'] = now
            seg['last_positive'] = now
            seg['active'] = True
            seg['evidence'] = evidence
            seg['confirmed'] = seg['duration'] >= self.CONFIRM_HOLD_SECONDS
            if seg['confirmed'] and now - seg['emitted'] >= 1.0:
                self._emit_segment(seg, closed=False)
        elif seg is not None:
            seg['active'] = False
            if now - seg['last_positive'] >= 2.5:
                self._close_segment(kind)

    def flush(self, now: float | None = None, wall_now: datetime | None = None) -> list[dict]:
        self._output = []
        if now is not None and math.isfinite(now):
            self._wall(now, wall_now)
        for kind in list(self._segments):
            self._close_segment(kind)
        return list(self._output)

    def cooldown_remaining(self, now: float, kind: str) -> float:
        cooldown = float(self.settings.cooldown_seconds)
        last_any = max(self._last_emitted_at.values(), default=-math.inf)
        global_rem = max(0.0, min(30.0, cooldown) - (now - last_any))
        kind_rem = max(0.0, cooldown - (now - self._last_emitted_at.get(kind, -math.inf)))
        return max(global_rem, kind_rem)

    def acknowledge_delivery(self, event: FeedbackEvent, delivered: bool, now: float, *, handled=False):
        """Only visible bubbles consume the global interruption cooldown."""
        if delivered:
            self._last_emitted_at[event.kind] = now
            return
        if handled:
            # Keep this episode marked to prevent retries, but let other kinds compete.
            self._last_emitted_at.pop(event.kind, None)
            return
        if event.behavior_id:
            self._announced.discard(event.behavior_id)
        else:
            seg = self._segments.get(event.kind)
            if seg:
                self._announced.discard(seg['id'])
        cooldown = float(self.settings.cooldown_seconds)
        self._last_emitted_at[event.kind] = now - cooldown + 3.0

    def evaluate(
        self,
        now: float,
        *,
        focus_active: bool,
        learning_mode: str = 'mixed',
        care_mode: str = 'balanced',
        presence: str = 'unobserved',
        visual: VisualCueSnapshot | None = None,
        activity: ActivitySummary | None = None,
        sigh_recent: bool = False,
        smile_or_laugh_recent: bool = False,
        snoozed: bool = False,
        confused_paused: bool = False,
        distracted_paused: bool = False,
        record_behaviors: bool = True,
        wall_now: datetime | None = None,
    ) -> StateEstimate:
        self._output = []
        if not math.isfinite(now):
            self.reset()
            return self.latest
        prev = self._last
        if prev is not None and (now < prev or now - prev > self.MAX_GAP):
            for kind in list(self._segments):
                self._close_segment(kind)
            prev = None

        dt = 0.0 if prev is None else (now - prev)
        self._last = now
        self._wall(now, wall_now)

        if not focus_active or presence == 'away':
            for kind in list(self._segments):
                self._close_segment(kind)
            self.latest = StateEstimate(now, behavior_events=tuple(self._output))
            return self.latest

        vis = visual if (visual is not None and 0.0 <= now - visual.timestamp <= 2.0) else None
        act = activity if (activity is not None and 0.0 <= now - activity.timestamp <= 3.0) else None

        # Interruptibility check: never pop up while user is actively typing or using companion UI.
        actively_typing = bool(act and act.actively_typing)
        using_companion = bool(act and act.category == 'companion')
        input_paused = True if act is None else act.input_paused
        convenient = (not actively_typing) and (not using_companion) and input_paused and (presence != 'unknown')

        c_score, c_level, c_reasons, dimensions = self._assess_confusion(
            learning_mode, care_mode, presence, vis, act, sigh_recent, actively_typing
        )
        if smile_or_laugh_recent:
            c_score, c_level, c_reasons = c_score * .1, 0, ()
        if act and (act.in_meeting or (act.deep_thinking and c_level < 2)):
            convenient = False
        d_score, d_level, d_reasons, d_subkind = self._assess_distraction(
            learning_mode, care_mode, vis, act, using_companion
        )

        s = self.settings
        if not s.confused_enabled:
            c_score, c_level, c_reasons = 0.0, 0, ()
        if not s.distracted_enabled:
            d_score, d_level, d_reasons = 0.0, 0, ()

        persist_records = bool(record_behaviors and s.record_behaviors)
        # Split at either edge of consent. An ephemeral segment collected
        # while saving was off must never be backfilled after re-enabling.
        if persist_records != self._emit_records:
            for kind in list(self._segments):
                self._close_segment(kind)
        self._emit_records = persist_records

        # Always integrate segment confirmation duration; only emit records when enabled.
        self._track_segment(
            'confused',
            c_level >= 2,
            now,
            dt,
            {'basis': '多源卡壳/困惑线索聚合，不直接等同情绪', 'reasons': list(c_reasons), 'mode': learning_mode},
        )
        self._track_segment(
            'distracted',
            d_level >= 2,
            now,
            dt,
            {'basis': '多源注意力偏移线索聚合，需结合查资料等情境确认', 'reasons': list(d_reasons), 'mode': learning_mode},
        )

        # Level 1 subtle ambient cue (non-intrusive).
        ambient = None
        if not snoozed and care_mode != 'quiet' and not (act and act.in_meeting):
            if c_level >= 1 and not confused_paused and c_score >= d_score:
                ambient = 'thinking_cue'
            elif d_level >= 1 and not distracted_paused:
                ambient = 'attention_cue'

        # Level 2 reminder candidate when confirmed and moment is convenient.
        feedback = None
        if not snoozed and care_mode != 'quiet' and presence != 'unknown':
            c_seg = self._segments.get('confused')
            d_seg = self._segments.get('distracted')
            if (c_level >= 2 and not confused_paused and c_seg and c_seg['confirmed']
                    and c_seg['id'] not in self._announced
                    and self.cooldown_remaining(now, 'confused') <= 0):
                self._announced.add(c_seg['id'])
                self._last_emitted_at['confused'] = now
                cue_hint = '、'.join(c_reasons[:2])
                feedback = FeedbackEvent(
                    'confused',
                    f'这一步是不是有点卡住啦？（留意到{cue_hint}）\n需要一起拆解思路，还是先安静自己想想？',
                    'care',
                    c_seg['id'] if persist_records else None,
                )
            elif (d_level >= 2 and not distracted_paused and d_seg and d_seg['confirmed']
                    and d_seg['id'] not in self._announced
                    and self.cooldown_remaining(now, 'distracted') <= 0):
                self._announced.add(d_seg['id'])
                self._last_emitted_at['distracted'] = now
                feedback = self._build_distraction_event(
                    d_subkind,
                    d_reasons,
                    d_seg['id'] if persist_records else None,
                )

        self.latest = StateEstimate(
            timestamp=now,
            confused_score=round(c_score, 3),
            confused_level=c_level,
            confused_reasons=c_reasons,
            distracted_score=round(d_score, 3),
            distracted_level=d_level,
            distracted_reasons=d_reasons,
            convenient_to_ask=convenient,
            ambient_cue=ambient,
            feedback_event=feedback if convenient else None,
            deferred_event=None if convenient else feedback,
            behavior_events=tuple(self._output),
            distraction_kind=d_subkind,
            confusion_dimensions=dimensions if c_level else 0,
        )
        return self.latest

    def _assess_confusion(
        self,
        learning_mode: str,
        care_mode: str,
        presence: str,
        vis: VisualCueSnapshot | None,
        act: ActivitySummary | None,
        sigh_recent: bool,
        actively_typing: bool,
    ) -> tuple[float, int, tuple[str, ...], int]:
        # Flow protection: smooth active typing indicates productive progress, not stuckness.
        if actively_typing:
            return 0.0, 0, (), 0
        if act is not None and act.category == 'entertainment':
            return 0.0, 0, (), 0

        supportive = care_mode == 'supportive'
        stag_l1 = 22.0 if supportive else 28.0
        stag_l2 = 35.0 if supportive else 45.0

        dimensions = 0
        reasons: list[str] = []
        score = 0.0

        # Dimension 1: Fine facial tension (browDown + browInnerUp + squint + lip press)
        if vis is not None:
            if vis.expression_seconds >= 4.0 or vis.expression_bursts_120s >= 2:
                dimensions += 1
                score += 0.38
                reasons.append('眉眼紧锁反复出现' if vis.expression_bursts_120s >= 2 else '眉眼微表情持续紧绷')
            elif vis.expression_seconds >= 2.5:
                score += 0.22
                reasons.append('眉部微表情变化')

            # Dimension 2: Hand-on-face / head tilt posture
            if vis.hand_face_seconds >= 4.5 or (vis.head_tilt_seconds >= 4.0 and vis.expression_seconds >= 2.0):
                dimensions += 1
                score += 0.34
                reasons.append('托腮/扶额停顿' if vis.hand_face_seconds >= 4.5 else '歪头凝思')
            elif vis.hand_face_seconds >= 2.5:
                score += 0.18

        # Dimension 3: Audio sigh candidate
        if sigh_recent:
            dimensions += 1
            score += 0.36
            reasons.append('近期叹气')

        # Dimension 4: Desktop stagnation or rapid reference ping-pong
        if (act is not None and act.category == 'study'
                and learning_mode in {'computer', 'mixed'} and presence in {'present', 'unobserved'}):
            stagnant = act.study_stagnation_seconds >= stag_l2
            ping_pong = act.ping_pong_count_60s >= 3 and act.idle_seconds >= 5.0
            if stagnant or ping_pong:
                dimensions += 1
                score += 0.42
                reasons.append('页面与参考资料反复切换' if ping_pong else '学习界面长时间停顿')
            elif act.study_stagnation_seconds >= stag_l1 or act.ping_pong_count_60s >= 3:
                score += 0.25
                reasons.append('任务推进放缓')

        # Repeated intense facial bursts + long duration also reinforce without desktop sensor.
        if vis is not None and vis.expression_bursts_120s >= 3 and vis.expression_seconds >= 5.0:
            score += 0.25

        score = min(1.0, score)
        if dimensions >= 2:
            level = 2
        elif score >= 0.22 or dimensions == 1:
            level = 1
        else:
            level = 0
        # One entry per supporting dimension, including the weaker desktop
        # cue. Level 2 above still requires two fully confirmed dimensions.
        return score, level, tuple(reasons), len(reasons)

    def _assess_distraction(
        self,
        learning_mode: str,
        care_mode: str,
        vis: VisualCueSnapshot | None,
        act: ActivitySummary | None,
        using_companion: bool,
    ) -> tuple[float, int, tuple[str, ...], str]:
        if using_companion:
            return 0.0, 0, (), 'general'

        supportive = care_mode == 'supportive'
        ent_l1 = 8.0 if supportive else 10.0
        ent_l2 = 18.0 if supportive else 25.0

        reasons: list[str] = []
        score = 0.0
        confirmed = False
        subkind = 'general'

        # Channel 1: Foreground entertainment / social app dwell
        if act is not None and act.category == 'entertainment' and act.entertainment_seconds >= ent_l1:
            if act.entertainment_seconds >= ent_l2:
                score = max(score, 0.85)
                confirmed = True
                subkind = 'app'
                reasons.append('停留在非学习窗口')
            else:
                score = max(score, 0.45)
                reasons.append('切出到休闲窗口')

        # Channel 2: Window switching alone does not establish irrelevance.
        scatter_switches = 0
        if act is not None:
            scatter_switches = max(0, act.switch_count_60s - act.ping_pong_count_60s)
            if scatter_switches >= 7 and not act.actively_typing:
                score = max(score, 0.42)
                reasons.append('短时间频繁切换窗口')
            elif scatter_switches >= 5 and not act.actively_typing:
                score = max(score, 0.42)
                reasons.append('窗口切换较频繁')

        # Channel 3: Head turn / frequent looking around / off-screen gaze
        if vis is not None:
            not_typing = act is None or not act.actively_typing
            if learning_mode == 'computer' and not_typing:
                if vis.head_turn_seconds >= 10.0 or vis.gaze_away_seconds >= 10.0:
                    score = max(score, 0.76)
                    confirmed = True
                    if subkind == 'general':
                        subkind = 'gaze'
                    reasons.append('持续侧头偏离屏幕' if vis.head_turn_seconds >= 10.0 else '视线持续偏离学习区')
                elif vis.head_turn_seconds >= 5.0 or vis.gaze_away_seconds >= 5.0:
                    score = max(score, 0.40)
                    reasons.append('视线短暂偏离')

            if vis.yaw_switches_30s >= 4 and not_typing:
                score = max(score, 0.75)
                confirmed = True
                if subkind == 'general':
                    subkind = 'gaze'
                reasons.append('频繁左右张望')
            elif vis.yaw_switches_30s >= 2 and scatter_switches >= 5 and not_typing:
                # Cross-modal fusion: moderate window switching + looking around confirms distraction.
                score = max(score, 0.78)
                confirmed = True
                if subkind == 'general':
                    subkind = 'scatter'
                reasons.append('切窗伴随左右张望')
            elif vis.yaw_switches_30s >= 2 and not_typing:
                score = max(score, 0.35)

            # Channel 4: Drowsiness / desk-slouch / screen-proximity posture cues
            drowsy_confirmed = (
                vis.eyes_closed_seconds >= 2.2
                or vis.perclos_30s >= 0.38
                or vis.yawn_count_120s >= 2
                or (vis.yawn_count_120s >= 1 and vis.perclos_30s >= 0.25)
                or (vis.slouch_seconds >= 6.0 and (vis.eyes_closed_seconds >= 1.0 or vis.perclos_30s >= 0.22 or vis.yawn_count_120s >= 1))
            )
            if drowsy_confirmed:
                score = max(score, 0.82)
                confirmed = True
                subkind = 'drowsy'
                reasons.append('趴桌犯困线索' if vis.slouch_seconds >= 6.0 else '连续闭眼或哈欠困倦线索')
            elif vis.slouch_seconds >= 12.0:
                score = max(score, 0.74)
                confirmed = True
                if subkind == 'general':
                    subkind = 'slouch'
                reasons.append('持续趴桌或明显下沉')
            elif vis.too_close_seconds >= 18.0:
                score = max(score, 0.70)
                confirmed = True
                if subkind == 'general':
                    subkind = 'posture'
                reasons.append('持续离屏幕过近')
            elif (vis.eyes_closed_seconds >= 1.2 or vis.perclos_30s >= 0.26
                    or vis.yawn_count_120s >= 1 or vis.slouch_seconds >= 6.0
                    or vis.too_close_seconds >= 10.0):
                score = max(score, 0.42)
                if vis.slouch_seconds >= 6.0:
                    reasons.append('坐姿明显下沉')
                elif vis.too_close_seconds >= 10.0:
                    reasons.append('距离屏幕较近')
                else:
                    reasons.append('轻微疲惫线索')

        level = 2 if confirmed else (1 if score >= 0.35 else 0)
        return min(1.0, score), level, tuple(dict.fromkeys(reasons)), subkind

    @staticmethod
    def _build_distraction_event(subkind: str, reasons: tuple[str, ...], behavior_id: str | None) -> FeedbackEvent:
        cue_hint = '、'.join(reasons[:2]) if reasons else '注意力波动'
        if subkind == 'drowsy':
            text = f'看起来有点犯困啦（{cue_hint}）。\n要不要先休息几分钟，恢复精神再继续？'
            mood = 'care'
        elif subkind == 'slouch':
            text = f'好像趴着/驼背有一会儿啦（{cue_hint}）。\n坐直伸个懒腰，或者先休息几分钟吧？'
            mood = 'care'
        elif subkind == 'posture':
            text = f'离屏幕好像有点近啦（{cue_hint}）。\n稍微往后坐一点，让眼睛轻松一下吧～'
            mood = 'care'
        elif subkind in {'app', 'scatter'}:
            text = f'注意力好像切出去一会儿啦（{cue_hint}）。\n是在查资料，还是需要我拉你回当前目标？'
            mood = 'remind'
        else:
            text = f'视线好像离开学习区有一会儿啦（{cue_hint}）。\n是在查资料，还是准备回来继续这一步？'
            mood = 'remind'
        return FeedbackEvent('distracted', text, mood, behavior_id)
