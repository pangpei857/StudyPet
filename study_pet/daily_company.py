"""Local invitations between rounds. No sensor, model or Qt dependency."""
from dataclasses import dataclass
from datetime import timedelta
import math

from .history import LOCAL_ZONE


# Limits apply to unsolicited invitations. Checking off an item gets inline
# acknowledgement, never a new invitation, even if a user clears a whole list.
PACE = {
    'light': ('少一些 · 每天最多 1 次', 1, 150),
    'normal': ('适中 · 每天最多 2 次', 2, 90),
    'lively': ('多一些 · 每天最多 3 次', 3, 45),
}
NAMES = {'habit': '学习习惯', 'followup': '上次的难点', 'load': '学习时长', 'hello': '轻松闲聊'}
BUTTONS = {
    'goal': '写个小目标', 'hint_step': '给我个提示', 'solved': '已经解决了',
    'chat': '聊一会儿', 'reveal': '揭晓答案', 'pause_now': '休息一下',
    'pass': '这次先不用', 'quiet_day': '今天先不聊',
}
CHOICES = {
    'habit': ('goal', 'chat'), 'followup': ('hint_step', 'solved'),
    'load': ('pause_now',), 'hello': ('reveal', 'chat'),
}
# A tiny, self-contained exchange is available even in offline mode.
PUZZLES = (
    ('从 1 加到 100，能不挨个加吗？', '把头尾配成对。1 加 100，2 加 99……\n一共 50 对，每对 101，总和是 5050。'),
    ('一张方纸剪掉一个角，最多还剩几个角？', '一刀斜着剪下小三角，原来少了一个角，\n却添了两个新角。还剩五个！'),
    ('我和两只小猫互相碰爪，每两只碰一次，\n一共碰几次？', '我和两只小猫各碰一次，它们再碰一次。\n一共三次，喵！'),
    ('两枚硬币一共六角，其中一枚不是一角。\n它们各是多少？', '那一枚是五角，另一枚可以是一角。\n谜面只限定了其中一枚。'),
    ('写下 1 到 20，数字 1 会出现几次？', '十位有 10 次，个位在 1 和 11 里各一次。\n合起来是 12 次。'),
    ('一根绳子剪成五段，不能折叠，\n最少剪几次？', '四次。开始就有一段，\n再剪四次，每次多一段。'),
    ('一口钟敲三下用四秒，间隔相同，\n敲六下需要几秒？', '三下只有两个间隔，每个间隔两秒。\n六下有五个间隔，所以是十秒。'),
    ('有一群小猫，每只都看见另外四只。\n如果大家都互相看得见，共有几只？', '五只！别忘了把正在数的那只也算上。'),
    ('我用三个相同的数字相加得到 12。\n如果改成相乘，结果是多少？', '三个数字都是 4。\n4 乘 4 再乘 4，等于 64。'),
    ('一个正方形沿对角线对折一次，\n摊开后两边的形状一样吗？', '一样，是两个完全重合的直角三角形。\n对折本身就能帮你验证。'),
)

# Rotate questions with small discoveries and moments that need no answer.
NOTES = (
    ('我给你留了一张小纸条。\n今天不用每件事都做得漂亮。', '翻开纸条', '能在一件小事上多试一次，\n就已经是今天的进展了。'),
    ('今天有没有哪一刻，\n你想把时间调慢一点？', '听听我的', '如果是我，我会挑晒太阳的时候。\n让那一小块暖和的地方，多留一会儿。'),
    ('长方形的纸上画两条对角线。\n它们交叉的地方有什么特别？', '听个小发现', '交点到四个角的距离都一样。\n以它为圆心，可以画一个穿过四个角的圆。'),
    ('给今天的自己放个小假吧。\n如果只有一分钟，你想做什么？', '给个点子', '找找窗外最远的一点颜色。\n一分钟里，不用赶着完成什么。'),
    ('如果要给今天取个书名，\n你会把哪个瞬间写上封面？', '听听我的', '我会叫它《窗边的两个座位》。\n一个给太阳，一个给你。'),
    ('不用计算器也能看出一个数\n能不能被 9 整除。想试试吗？', '看看窍门', '把各位数字相加就行。比如 729，\n7 加 2 加 9 得 18，所以 729 能被 9 整除。'),
)


@dataclass(frozen=True)
class Invitation:
    kind: str
    text: str
    reason: str
    answer: str = ''
    task: str = ''
    turn_id: str = ''
    reveal_label: str = '揭晓答案'


def celebration(count, style='warm'):
    if count > 1:
        return f'刚刚划掉了 {count} 项待办。\n这几步都算数，给自己留口气吧。'
    return {
        'concise': '完成一项。今天又往前走了一步。',
        'playful': '清单上少了一项，\n我的小爪子给你盖个完成章！',
        'calm': '这一项完成了。\n可以慢慢收个尾。',
    }.get(style, '又完成了一项。\n刚才那份努力，有了看得见的结果。')


def _number(value):
    return value if type(value) in (float, int) and 0 <= value < 1e11 and math.isfinite(value) else 0


class VisitPolicy:
    """Persist only delivery limits unless feedback memory is explicitly enabled."""

    def __init__(self, store):
        self.store = store
        self.transient = {}
        self.ignore_until = 0
        self.last_decline = 0

    @property
    def pace(self):
        key = self.store.get('company_pace')
        return key if isinstance(key, str) and key in PACE else 'normal'

    def day(self, now):
        return now.astimezone(LOCAL_ZONE).date().isoformat()

    def ledger(self, now):
        state = self.store.get('company_limits')
        if not isinstance(state, dict) or state.get('date') != self.day(now):
            return {'date': self.day(now), 'shown': []}
        seen = state.get('shown')
        return {'date': self.day(now), 'quiet': state.get('quiet') is True,
                'last': _number(state.get('last')),
                'shown': [k for k in NAMES if isinstance(seen, list) and k in seen]}

    def mute(self, now, quiet=True):
        self.store.save(company_limits={**self.ledger(now), 'quiet': quiet})

    def weights(self, now, remember):
        data = self.store.get('company_feedback') if remember else self.transient
        if not isinstance(data, dict):
            return {}
        # Old feedback fades, so a preference never becomes a permanent ban.
        result = {}
        for kind in NAMES:
            row = data.get(kind)
            if not isinstance(row, dict) or type(row.get('value')) is not int:
                continue
            days = (now.timestamp() - _number(row.get('at'))) / 86400
            if 0 <= days < 21:
                result[kind] = max(-2, min(2, row['value'])) * (1 - days / 21)
        return result

    def clear_feedback(self):
        self.transient.clear()
        self.ignore_until = self.last_decline = 0
        self.store.save(company_feedback={})

    def react(self, kind, response, now, remember):
        if kind not in CHOICES or response not in CHOICES[kind] + ('pass', 'quiet_day', 'ignored'):
            return
        if response == 'quiet_day':
            self.mute(now)
            return
        if response == 'ignored':
            self.ignore_until = now.timestamp() + 3600
            return
        if response == 'pass':
            self.last_decline = now.timestamp()
        # Resolution is a fact, not a rating of the invitation.
        if response == 'solved':
            return
        old = self.weights(now, remember)
        value = round(old.get(kind, 0)) + (-1 if response == 'pass' else 1)
        src = self.store.get('company_feedback') if remember else self.transient
        data = {k: src[k] for k in old}
        data[kind] = {'value': max(-2, min(2, value)), 'at': now.timestamp()}
        if kind == 'hello' and response in ('chat', 'reveal'):
            data[kind]['choice'] = response
        if remember:
            self.store.save(company_feedback=data)
        else:
            self.transient = data

    def blocked(self, now, mode, remember):
        state = self.ledger(now)
        limit, gap = PACE[self.pace][1:]
        if mode == 'quiet' or state.get('quiet'):
            return '今天先安静陪伴'
        if not 8 <= now.astimezone(LOCAL_ZONE).hour < 22:
            return '夜间不主动发起闲聊'
        if len(state['shown']) >= limit:
            return '今天的主动邀约已达上限'
        if self.ignore_until > now.timestamp() or 0 <= now.timestamp() - self.last_decline < 7200:
            return '刚才没空，稍后再来'
        interest = sum(self.weights(now, remember).values())
        factor = max(.8, min(1.8, 1 - .15 * interest)) * (1.25 if mode == 'balanced' else 1)
        if now.timestamp() - state.get('last', 0) < gap * 60 * factor:
            return '两次邀约之间留点空档'
        return ''

    def mark(self, kind, now):
        state = self.ledger(now)
        self.store.save(company_limits={**state, 'shown': state['shown'] + [kind], 'last': now.timestamp()})

    def choose(self, now, patterns, followup, *, idle_seconds, mode, remember, allow_chat=True):
        if self.blocked(now, mode, remember):
            return None
        local = now.astimezone(LOCAL_ZONE)
        shown = self.ledger(now)['shown']
        weights = self.weights(now, remember)
        candidates = []

        def offer(value, visit):
            weight = weights.get(visit.kind, 0)
            if visit.kind not in shown and weight > -1.5:
                candidates.append((value + weight * 15, visit))

        if patterns.rest_due and idle_seconds >= 20:
            offer(100, Invitation('load',
                f'今天已累计计时 {patterns.today_minutes} 分钟。\n要不要起来走走，让眼睛歇一会儿？',
                f'最近累计计时 {patterns.recent_minutes} 分钟，刚好在两轮之间。'))
        if idle_seconds >= 60 and followup:
            offer(75, Invitation('followup', followup.message,
                '你开启了难点跟进，最近还有一个没收尾的话题。',
                task=followup.task_label, turn_id=followup.turn_id))
        if patterns.habit_due and idle_seconds >= 45:
            offer(60 + min(20, patterns.habit_days * 2), Invitation('habit',
                f'你最近常在 {patterns.habit_time} 左右开始学习。\n今天想先做哪一小步？',
                f'近两周有 {patterns.habit_days} 天在这个时段开始学习。'))
        recently_studied = (patterns.last_focus_at is not None and
                            now - patterns.last_focus_at < timedelta(minutes=20))
        if (allow_chat and not recently_studied and not patterns.rest_due and not patterns.habit_due
                and idle_seconds >= (180 if mode == 'supportive' else 300)):
            day = local.date().toordinal()
            records = self.store.get('company_feedback') if remember else self.transient
            choice = records['hello'].get('choice') if 'hello' in weights else None
            if choice == 'chat' or (choice != 'reveal' and day % 2 == 0):
                question, label, answer = NOTES[(day if choice else day // 2) % len(NOTES)]
                offer(35, Invitation('hello', question, '计时和聊天都停下来了，留个轻松话题。',
                                     answer=answer, reveal_label=label))
            else:
                puzzle, answer = PUZZLES[(day if choice else day // 2) % len(PUZZLES)]
                greeting = '早呀，来道小题热热身？' if local.hour < 12 else (
                    '下午好，换换脑筋吗？' if local.hour < 18 else '晚上好，来猜一猜？')
                offer(35, Invitation('hello', greeting + '\n' + puzzle,
                                     '目前没有计时任务，来分享一道小趣题。', answer=answer))
        if candidates:
            return max(candidates, key=lambda item: item[0])[1]
        return None
