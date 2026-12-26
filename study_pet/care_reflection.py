"""Local, bounded reflection on a proactive care candidate.

This layer uses summaries already held by the app. It never captures images or
calls the chat provider. The existing coach and UI gates still own delivery.
"""
from dataclasses import dataclass

from .perception import FeedbackEvent
from .support_dialogue import intent, scaffold, short_topic
from .support_policy import DISCUSSION, default_strategy


@dataclass(frozen=True)
class CareContext:
    task: str = ''
    focus_active: bool = False
    presence: str = 'unobserved'
    confused_level: int = 0
    distracted_level: int = 0
    last_chat_seconds: float | None = None
    recent_user_text: str = ''
    strategy: str = ''
    chat_protection_seconds: float = 180.


class CareReflection:
    """Decide whether a fresh candidate should be said and phrase it briefly."""

    def review(self, event, context: CareContext):
        if event is None or event.kind == 'break_due':
            return event

        # A recent conversation already offered a chance to ask for help.
        if (event.kind in {'care', 'confused', 'sigh'}
                and context.last_chat_seconds is not None
                and 0 <= context.last_chat_seconds < context.chat_protection_seconds):
            return None

        # Do not turn uncertain visual evidence into a claim about the student.
        if event.kind in {'confused', 'head_down'} and context.presence in {'away', 'unknown'}:
            return None

        task = short_topic(context.task) if context.focus_active else ''
        topic = f'“{task}”' if task and len(task)<=10 else '刚才这一步'
        method = context.strategy or default_strategy(event.kind)
        if event.kind in DISCUSSION:
            current = intent(context.recent_user_text)
            if current == 'finish':
                return None
            if method == 'listen':
                message = '如果想说说刚才的感受，我在听。\n也可以先自己想一会儿。'
            elif method == 'check':
                message = f'想用一个问题检查一下{topic}的思路吗？'
            elif method == 'refocus':
                message = f'要一起理一理{topic}，看看接下来做什么吗？'
            else:
                action = scaffold(context.task).invite
                if current == 'stuck':
                    message = f'刚才提到的难点，要一起{action}吗？'
                else:
                    message = f'如果{topic}有点卡，\n要一起{action}吗？'
        elif event.kind in {'phone', 'distracted'} and method in {'hint', 'check'}:
            option = '用一个问题检查思路' if method == 'check' else scaffold(context.task).invite
            message = f'是在查资料吗？\n想接着学的话，要一起{option}吗？'
        elif event.kind == 'distracted':
            message = ('如果有点犯困，要不要先休息一下再继续？' if method == 'rest' else
                       f'是在查资料吗？需要的话，我们可以回到{topic}。')
        elif event.kind == 'phone':
            message = '在用手机查资料吗？\n也可以和我一起找回刚才的思路。'
        else:
            return event
        return FeedbackEvent(event.kind, message, event.mood, event.behavior_id)


class ImplicitCueContext:
    """Ephemeral non-verbal observations. No waveform, transcript or inference."""
    LABELS = {'smile': '微笑', 'laughter': '笑声', 'cough': '咳嗽或清嗓', 'sneeze': '喷嚏', 'sigh': '叹气'}

    def __init__(self):
        from collections import deque
        self.events = deque(maxlen=256)

    def discard(self, kinds):
        from collections import deque
        self.events = deque(((t,k) for t,k in self.events if k not in kinds), maxlen=self.events.maxlen)

    def trim(self, now):
        while self.events and now - self.events[0][0] > 900:
            self.events.popleft()

    def observe(self, kind, now, *, playback=False, smile=False):
        self.trim(now)
        if kind not in self.LABELS or (kind == 'laughter' and not smile):
            return False
        recent = [t for t, k in self.events if k == kind and 0 <= now-t <= 120]
        if recent and now-recent[-1] < (10 if kind == 'smile' else 1.5):
            return False
        self.events.append((now, kind))
        return kind == 'sneeze' or (kind == 'cough' and len(recent) % 2 == 1)

    def prompt(self, now):
        self.trim(now)
        parts = []
        for key, label in self.LABELS.items():
            times = [t for t, k in self.events if k == key and 0 <= now-t <= 900]
            if times:
                parts.append(f'{label}约{len(times)}次（最近在{int((now-times[-1])//60)}分钟前）')
        return '、'.join(parts)
