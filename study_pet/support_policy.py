"""Local, deterministic delivery and scaffolding policy. No UI, sensor or model I/O.

The scores are smoothed decision aids, not probabilities of a mental state.
Every prior and cost below is a product default, not a fitted study result.
"""
from dataclasses import dataclass, field

from .activity_sensing import ActivitySummary


MOMENTS = {'unobserved': '未用桌面线索', 'typing_pause': '停笔间隙', 'window_switch': '切换后',
           'pause': '短暂停顿', 'thinking': '安静思考', 'reference': '对照资料',
           'flow': '操作中', 'meeting': '会议中', 'occupied': '交谈中', 'unknown': '时机不明'}
STRATEGIES = {'hint': '拆一步', 'check': '自我检查', 'listen': '先听你说', 'refocus': '回到目标',
              'rest': '休息', 'posture': '舒展', 'water': '喝水', 'tissue': '纸巾'}
TIMING_RATINGS = {'early': '有点早', 'right': '正合适', 'late': '有点晚', 'unneeded': '当时不需要'}
DISCUSSION = {'care', 'sigh', 'confused'}
CHAT_PROTECTION_SECONDS = 30
BREAKPOINTS = {'typing_pause', 'window_switch'}
_REASONS = {'recovered': '原线索已消失，撤回提醒', 'stale': '缺少新的佐证，撤回提醒',
            'expired': '没有等到合适的空隙，已撤回', 'cooldown': '刚提醒过，暂不重复',
            'superseded': '同一空隙只保留一次邀请', 'user_choice': '按当前选择取消',
            'positive_cue': '线索不一致，暂不开口', 'recent_chat': '刚聊过，暂不追问',
            'disabled': '当前设置或在位条件不允许', 'round_end': '临近结束，留给你收尾',
            'round_change': '学习轮次已切换，撤回提醒', 'flow': '连续操作中，略过这次提醒'}


def explain(decision=None, *, dropped='', level='A0', queued=False):
    if dropped:
        return _REASONS.get(dropped, '本次不打扰')
    if not decision:
        return ''
    here = MOMENTS[decision.moment]
    if queued:
        if decision.reason == 'prefer_later':
            return '参考了你之前的时机评价，等一会儿再确认是否还需要提醒。'
        if decision.reason == 'short_pause':
            return '本轮之前的停顿大多很短，等这次停久一点再判断。'
        if decision.reason == 'low_opportunity':
            return '当前时机不合适，等到明显的操作间隙再判断。'
        return f'{here}，先等待。出现空隙时会重新判断。'
    if level == 'A1':
        return f'{here}，只做一个无声动作。'
    if level in {'A2', 'A3'}:
        method = STRATEGIES[decision.strategy]
        why = '等到空隙并复核后' if level == 'A2' else '本次'
        history = '，参考了相似时机的反馈' if decision.experience else ''
        return f'{here}{history}。{why}邀请你试试“{method}”。'
    return ''


@dataclass(frozen=True)
class Experience:
    """Counts weighted by age, in one study mode, kind and moment."""
    accepted: float = 0.
    corrected: float = 0.
    delayed: float = 0.
    # Strategy outcomes are explicit evaluations, separate from opening chat.
    good: dict[str, float] = field(default_factory=dict)
    poor: dict[str, float] = field(default_factory=dict)
    choices: dict[str, float] = field(default_factory=dict)
    early: float = 0.
    right: float = 0.
    late: float = 0.

    @property
    def weight(self):
        return self.accepted + self.corrected + self.delayed + self.early + self.right + self.late

    @property
    def timing_bias(self):
        # Neutral prior. One recent 'early' asks for two more seconds, and
        # conflicting experiences or a long gap bring the margin back to zero.
        return (self.early - self.late) / (1 + self.early + self.right + self.late)

    def best(self, default):
        if default not in {'hint', 'listen', 'check', 'refocus'}:
            return default

        def value(method):
            # A chosen mode is weaker evidence than a rated result.
            yes = self.good.get(method, 0.) + .25 * self.choices.get(method, 0.)
            no = self.poor.get(method, 0.)
            return (1 + yes) / (2 + yes + no)

        methods = ('hint', 'check', 'refocus')
        if default != 'refocus':
            methods += ('listen',)
        return max(dict.fromkeys((default, *methods)), key=value)


@dataclass(frozen=True)
class SupportDecision:
    action: str  # wait, silent, ambient, speak
    reason: str
    moment: str
    strategy: str
    need: float
    opportunity: float
    experience: float = 0.
    pause_survival: float = 1.

    @property
    def value(self):
        return self.need * self.opportunity


def moment_for(activity: ActivitySummary | None, *, occupied=False):
    if activity and activity.in_meeting:
        return 'meeting'
    if occupied or (activity and activity.category == 'companion'):
        return 'occupied'
    if not activity:
        return 'unobserved'
    if activity.actively_typing or not activity.input_paused:
        return 'flow'
    if activity.deep_thinking:
        return 'thinking'
    if activity.ping_pong_count_60s >= 3 and activity.category == 'study':
        return 'reference'
    if activity.natural_breakpoint:
        return activity.breakpoint_kind if activity.breakpoint_kind in BREAKPOINTS else 'typing_pause'
    if activity.category == 'unknown':
        return 'unknown'
    return 'pause'


def default_strategy(kind, *, fatigue=False, near_end=False):
    if kind in DISCUSSION:
        return 'listen' if kind == 'sigh' else 'check' if near_end else 'hint'
    if kind == 'distracted' and fatigue:
        return 'rest'
    return {'head_down': 'posture', 'break_due': 'rest', 'sneeze': 'tissue',
            'hydrate': 'water', 'cough': 'water'}.get(kind, 'refocus')


# Strengths are conditional on the upstream detector already confirming an episode.
_BASE_NEED = {'phone': .83, 'care': .64, 'sigh': .72, 'head_down': .63, 'confused': .72,
              'distracted': .75, 'hydrate': .64, 'cough': .68, 'sneeze': .69, 'break_due': 1.}
_OPENNESS = {'typing_pause': .96, 'window_switch': .88, 'pause': .74, 'unobserved': .77,
             'thinking': .23, 'reference': .32}


def converging_cues(mode, cues, evidence):
    return mode == 'supportive' and cues >= 3 and evidence >= .9


def decide(kind, moment, *, evidence=0., cues=0, fatigue=False, remaining=None,
           mode='balanced', tier='bubble', history=None, load=0., age_fraction=0., pause_survival=1.,
           available_for=0.):
    """Compare the likely benefit of a short invitation with its interruption cost.

    Six prior observations keep isolated corrections from flipping the policy.
    A delay updates only the opportunity estimate, a correction only the need.
    No amount of positive feedback can buy through an unavailable moment.
    """
    history = history or Experience()
    near_end = remaining is not None and remaining <= 90
    default = default_strategy(kind, fatigue=fatigue, near_end=near_end)
    strategy = history.best(default)
    prior = evidence if evidence > 0 and kind in {'confused', 'distracted'} else _BASE_NEED.get(kind, .5)
    prior = min(1., prior)
    need = (6 * prior + history.accepted) / (6 + history.accepted + history.corrected)
    opening = _OPENNESS.get(moment, 0.)
    # Deep thinking is only a proxy. A sustained convergence of independent
    # cues can justify one low-pressure check-in in supportive mode.
    convergence = kind == 'confused' and converging_cues(mode, cues, evidence)
    if moment == 'thinking' and convergence:
        opening = .45
    opportunity = (6 * opening + history.accepted) / (6 + history.accepted + history.delayed)
    opportunity *= (1 - .4 * min(1., max(0., load)))
    survival = min(1., max(0., pause_survival)) if moment in {'typing_pause', 'pause'} else 1.
    if kind != 'break_due':
        # When the learner wanted earlier help, discount the uncertain
        # short-pause penalty. No busy-time or availability guard changes.
        opportunity *= survival + (1 - survival) * max(0., -history.timing_bias)
        need *= 1 - .35 * min(1., max(0., age_fraction))
        if near_end:
            opportunity *= .86

    def result(action, reason, available=opportunity):
        return SupportDecision(action, reason, moment, strategy, need, available, history.weight, survival)

    if tier == 'off':
        return result('silent', 'disabled', 0.)
    if remaining is not None and remaining <= 10 and kind != 'break_due':
        return result('silent', 'round_end')
    if not opening or (moment == 'thinking' and not convergence) or moment == 'reference':
        return result('wait', moment, 0. if not opening else opening)
    if mode == 'quiet' or tier != 'bubble':
        return result('ambient', 'preference')
    if kind in {'hydrate', 'sneeze', 'cough'} and moment not in BREAKPOINTS:
        return result('wait', 'no_breakpoint')
    # A due break was configured by the learner. Protect busy moments but
    # do not silently cancel the timer because of optional support history.
    if kind == 'break_due':
        return result('speak', 'due')
    cost = .34 if mode == 'supportive' else .39
    if need * opportunity >= cost:
        if history.timing_bias > .05 and available_for < 4 * history.timing_bias:
            return result('wait', 'prefer_later')
        return result('speak', 'useful_window')
    if survival < 1. and need >= .55:
        return result('wait', 'short_pause')
    if need >= .55 and moment not in BREAKPOINTS and opportunity < .7:
        return result('wait', 'low_opportunity')
    return result('ambient', 'low_value')
