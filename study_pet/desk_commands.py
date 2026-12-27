"""Recognize short, unambiguous Chinese requests that can be handled locally."""
from datetime import timedelta
import re

from .history import LOCAL_ZONE
from .schedule import local_datetime_text


_NUMBER = r'(?:[0-9]{1,2}|[零一二两三四五六七八九十]{1,3})'
_POLITE = r'(?:请(?:帮我)?|帮我|麻烦(?:你|帮我)?)?\s*'
_REMIND = r'(?:提醒我|叫我|通知我|喊我|设个提醒)'
_PREFIX = rf'{_POLITE}(?P<prefix>{_REMIND}[，,：:\s]*)?'
_CLOCK = (
    rf'(?P<period>凌晨|早上|上午|中午|下午|晚上)?\s*'
    rf'(?P<hour>{_NUMBER})(?:(?:点|时)(?:(?P<half>半)|(?P<minute>{_NUMBER})分?)?|[:：](?P<digital>[0-9]{{2}}))'
)
_DATED = re.compile(rf'{_PREFIX}(?P<day>今天|明天|后天)\s*{_CLOCK}')
_REPEATING = re.compile(rf'{_PREFIX}(?P<freq>每天|每日|每周[一二三四五六日天])\s*{_CLOCK}')
_RELATIVE = re.compile(
    rf'{_PREFIX}(?:(?P<half>半)\s*个?小时|(?P<val>[0-9]{{1,3}}|{_NUMBER})\s*(?P<unit>分钟|分|个?小时))'
    r'\s*(?:以?后|之后)'
)
_INTENT = re.compile(rf'{_POLITE}(?:记得|到时候|别忘了|特别)?(?:{_REMIND}|我要|我需要|我得)')
_SUFFIX = re.compile(rf'[，,]\s*{_POLITE}(?:记得|到时候)?{_REMIND}$')
_NEGATIVE = re.compile(
    r'(?:不要|不用|不需要|无需|不必|(?<![特区分])别|不想要?|不再)(?:你)?(?:再|继续)?(?:帮我|给我|为我)?(?:在)?'
)
_REMINDER_VERB = re.compile(r'(?:设置?|创建|添加|定)?(?:一个|个)?(?:定时)?(?:提醒|叫我|通知我|喊我)')
_SEPARATORS = '，,：: \t'


def _time_prefix(text):
    return _RELATIVE.match(text) or _REPEATING.match(text) or _DATED.match(text)


def negated_reminder(text):
    """Negation of the command, as distinct from e.g. 提醒我不要熬夜."""
    text = re.sub(r'\s+', '', str(text or ''))
    for negative in _NEGATIVE.finditer(text):
        tail = text[negative.end():].lstrip(_SEPARATORS)
        if _REMINDER_VERB.match(tail):
            return True
        # Both “半小时后别提醒我” and “别在半小时后提醒我”.
        when = _time_prefix(tail)
        if when and _REMINDER_VERB.match(tail[when.end():].lstrip(_SEPARATORS)):
            return True
    return False


def _number(text):
    if text.isdecimal():
        return int(text)
    digits = '零一二三四五六七八九'
    text = text.replace('两', '二')
    if text in digits and len(text) == 1:
        return digits.index(text)
    tens, sep, units = text.partition('十')
    if sep and (not tens or len(tens) == 1 and tens in digits) and (not units or len(units) == 1 and units in digits):
        return (digits.index(tens) if tens else 1) * 10 + (digits.index(units) if units else 0)
    return -1


def _clock_parts(match, *, dated):
    hour = _number(match['hour'])
    minute = 30 if match['half'] else _number(match['minute'] or match['digital'] or '0')
    period = match['period']
    if not (0 <= hour <= 23 and 0 <= minute <= 59) or (period and not 1 <= hour <= 12):
        return None
    # 晚上十二点 belongs to the *end* of the named day. 凌晨十二点 starts it.
    carry = int(period == '晚上' and hour == 12)
    if period in ('晚上', '凌晨') and hour == 12:
        hour = 0
    elif period in ('下午', '晚上') and hour < 12:
        hour += 12
    elif period == '中午':
        if hour in (1, 2):
            hour += 12
        elif hour not in (11, 12):
            return None
    elif dated and not period and 1 <= hour <= 11 and not match['digital']:
        return None
    return hour, minute, carry


def _reminder(text, now):
    # Match the time first. A required title must never make the regex backtrack
    # and reinterpret a separator, 提醒我 or the minutes as part of the title.
    suffix = _SUFFIX.search(text)
    if suffix:
        text = text[:suffix.start()]
    match = _time_prefix(text)
    if not match:
        return None
    relative = match.re is _RELATIVE
    dated = match.re is _DATED
    tail = text[match.end():].lstrip(_SEPARATORS)
    intent = _INTENT.match(tail)
    if intent:
        tail = tail[intent.end():].lstrip(_SEPARATORS)
    elif not (match['prefix'] or suffix) and (dated or _NEGATIVE.match(tail) or tail.startswith('我')):
        return None
    title = re.sub(r'[，,]\s*谢谢(?:你)?$', '', tail).strip()
    complex_title = r'[，,。；;]|提前|每[天周月]|改[到成]|取消|提醒|再帮我|然后|(?:一|三)刻|[0-9一二两三四五六七八九十](?:点|时|[:：])'
    if title and (not 2 <= len(title) <= 80 or re.search(complex_title, title)):
        return None

    local = now.astimezone(LOCAL_ZONE)
    title = title or ('休息活动一下' if relative else '日程提醒')
    action = {'type': 'add_event', 'title': title, 'remind_minutes': 0}
    if relative:
        amount = 30 if match['half'] else _number(match['val'])
        if not 1 <= amount <= 720:
            return None
        minutes = amount * 60 if '小时' in (match['unit'] or '') else amount
        target = local + timedelta(minutes=minutes)
        # Keep the full interval, including the fraction of the current second.
        action['start_at'] = local_datetime_text(target)
        return action

    parts = _clock_parts(match, dated=dated)
    if parts is None:
        return None
    hour, minute, carry = parts
    target = local.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if dated:
        target += timedelta(days={'今天': 0, '明天': 1, '后天': 2}[match['day']] + carry)
    else:
        freq = match['freq']
        weekly = freq.startswith('每周')
        action['repeat'] = 'weekly' if weekly else 'daily'
        if weekly:
            weekday = '一二三四五六日'.index(freq[-1].replace('天', '日'))
            target += timedelta(days=(weekday + carry - local.weekday()) % 7)
        if target <= local:
            target += timedelta(days=7 if weekly else 1)
    action['start_at'] = target.strftime('%Y-%m-%d %H:%M')
    return action


def desk_command(text, now):
    """Return an ordinary validated-action candidate, or defer to conversation."""
    text = text.strip().rstrip('。！!~～').strip()
    query = re.fullmatch(r'(?:查一下|看看|查看)?我?(今天|明天)我?(?:有(?:什么|哪些)|的)(?:安排|日程|待办)[？?]?', text)
    if query:
        return {'type': 'query_schedule', 'range': 'today' if query[1] == '今天' else 'tomorrow'}
    if not text or len(text) > 125 or negated_reminder(text):
        return None
    if re.search(r'[?？\n]|(?:吗|么|呢)$|如果|假如|举例|比如|要不要|是否|会不会|怎么|如何|怎样|几点', text):
        return None
    pref = re.fullmatch(r'(?:请|帮我)?记住[：:，, ]*((?:我喜欢|我希望|我更喜欢|我习惯|我偏好|以后).{1,70})', text)
    style = re.fullmatch(r'(以后(?:请)?(?:回答|回复|说话|称呼我|叫我).{1,65})', text)
    if pref or style:
        return {'type': 'remember', 'kind': 'preference', 'content': (pref or style)[1]}
    todo = re.fullmatch(r'(?:请|帮我)?(?:添加|加个|加一个|记个)待办[：:，, ]*(.{2,80})', text)
    if todo and not re.search(r'今天|明天|后天|周[一二三四五六日天]|点|提醒|\d', todo[1]):
        return {'type': 'add_todo', 'title': todo[1]}
    return _reminder(text, now)
