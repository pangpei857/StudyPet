"""Opt-in local follow-up on one explicit learning difficulty, never on a transcript."""
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
import re
import sqlite3

from .history import LOCAL_ZONE, stamp
from .support_dialogue import pause_request


@dataclass(frozen=True)
class ChatFollowup:
    turn_id: str
    topic: str
    created_at: datetime
    message: str
    task_label: str

    @property
    def draft(self):
        return f'我在{self.task_label}，请给我一个提示，先不直接给答案。'


# Fixed invitations and editable drafts. Never interpolate words from a turn.
_TOPICS = {
    'writing': ('写论文', '论文后来写得顺些了吗？要不要一起想想下一段最想说什么？'),
    'reading': ('阅读文献', '文章，后来读得顺些了吗？可以一起找找作者的核心观点。'),
    'practice': ('做题', '那道题后来有思路了吗？要不要从一个已知条件试起？'),
    'proof': ('公式推导', '推导后来接上了吗？我们可以只看中间缺的一步。'),
    'code': ('调试代码', '代码后来跑通了吗？想继续的话，我们可以先看一个小例子。'),
    'slides': ('准备汇报', '汇报准备得怎么样了？要不要一起提炼一页的重点？'),
    'recall': ('复习单词', '单词复习得怎么样了？要不要挑一个最容易混淆的词试试？'),
}
_SUBJECT = (
    r'(?P<writing>(?:毕业|课程|学位|小)?论文(?:的?(?:摘要|引言|结论|初稿|开头))?|文献综述|开题报告)'
    r'|(?P<reading>文献|文章)|(?P<practice>(?<![问话])题目?|习题|作业|练习题|数学题|高数题)'
    r'|(?P<proof>公式|证明|推导|定理)|(?P<code>代码|程序|编程|bug)'
    r'|(?P<slides>汇报|答辩|幻灯片|ppt)|(?P<recall>单词|词汇)'
)
_METHOD = r'(?:该)?(?:如何|怎么|从哪)(?:继续写?|下手|入手|写|做|解|证|推|改|开始|讲|办)?'
_ISSUE = (
    r'写不(?:出来|下去|完)|(?:看|读|弄|搞)不(?:懂|明白|下去)|不理解|没看懂|记不住|背不下来'
    r'|卡(?:住|壳|在开头)?|遇到了?困难|没(?:有)?(?:什么)?(?:思路|头绪)|不会(?:做|写|解|证|用|推)?'
    rf'|不知(?:道)?{_METHOD}|一点思路(?:也|都)没有'
    r'|老出错|报错|(?:做|解|推|证)不出来|跑不(?:起来|通)|调不通|修不好'
)
# Accept only a short, self-contained utterance. Never extract a substring of
# a quote, a hypothetical, another person's difficulty, or a sensitive message.
_PREFIX = r'(?:我|我的|觉得|今天|现在|这两天|最近|在|正在|写|改|做|看|读|背|复习|准备|调试|这(?:篇|道|个|份|段|次|些)?){0,6}'
_MODIFIER = r'(?:我|还|还是|一直|老是|总是|完全|真的|又|有点|有些|实在|已经|总){0,4}'
_ENDING = r'(?:了|啦|啊|呀|了啊|了呀)?(?:[，,。]?(?:怎么办呢?|能帮帮我吗|能帮我吗|能给我一个提示吗)[?？]?)?[。！!~～…]*'
_DIFFICULTY = re.compile(
    rf'{_PREFIX}(?:{_MODIFIER}(?P<before>{_ISSUE}))?(?:这篇|这道|这个|这段)?(?:{_SUBJECT})'
    rf'(?:的时候|写到一半)?(?:[，,]?(?:但(?:是)?)?{_MODIFIER}(?P<after>{_ISSUE}))?{_ENDING}',
    re.I,
)
_UNKNOWN = re.compile(
    rf'{_PREFIX}{_MODIFIER}不知(?:道)?(?:这篇|这道|这个|这段)?(?:{_SUBJECT}){_METHOD}{_ENDING}', re.I
)
# Match a complete response. In a scoped response only the recognized topic
# is replaced by @, so a separate reminder or unrelated achievement cannot
# cancel a pending invitation by merely containing “不要提醒” or “完成了”.
_CLOSURE = re.compile(
    r'(?:我|你|请|麻烦|以后|先|就|刚才|之前|上次|这|那|个|件|道|篇|段|的|问题|话题|事|@|已经|现在|终于|都){0,10}'
    r'(?:(?:别|不要|不用|不需要|不想|不必|无需|停止|取消|先不|请勿)(?:再|你|帮我|给我|继续|主动){0,3}'
    r'(?:提起?|提醒|问|说|聊|谈|记|追问|打扰|跟进|关心|过问|存|保存|建议|帮助|管)'
    r'|忘掉|忘记(?=刚才|那|这|@)|清空记忆|已经?(?:解决|完成|搞定)|不再?(?:问|追问|跟进|聊)了'
    r'|不再卡|不卡了|没问题了|有思路了|不用了'
    r'|(?:解决|搞定|搞懂|弄懂|想通|明白|写完|写好|完成|做完|学会|看懂|读懂|跑通|记住|修好|推出来|交上去|会|懂|好)了)'
    r'(?:我|这个|那个|刚才|的|那篇|这篇|那道|这道|问题|话题|事情|事|@|了|啦|吧|谢谢你?){0,8}'
)
_MIN_AGE = timedelta(hours=2)
_MAX_AGE = timedelta(hours=48)


def _subject_code(match, text):
    topic = next(code for code in _TOPICS if match[code])
    if topic == 'writing' and re.search(r'看|读|不理解', text):
        return 'reading'
    return topic


def _closure_scope(text):
    if pause_request(text) in {'snooze', 'thinking'}:
        return '*'
    if len(text) > 80 or '@' in text:
        return None
    text = re.sub(r'[，,。！!~～]', '', text)
    if _CLOSURE.fullmatch(text):
        return '*'
    match = re.search(_SUBJECT, text, re.I)
    if match and _CLOSURE.fullmatch(text[:match.start()] + '@' + text[match.end():]):
        return _subject_code(match, text)
    return None


def _topic(text):
    if len(text) > 80:
        return None
    match = _DIFFICULTY.fullmatch(text)
    if not match or not (match['before'] or match['after']):
        match = _UNKNOWN.fullmatch(text)
    return _subject_code(match, text) if match else None


def _moment(now):
    return now if now.tzinfo is not None else now.replace(tzinfo=LOCAL_ZONE)


class ChatFollowups:
    """Link one pending invitation per profile to a completed local turn."""

    def __init__(self, directory):
        self.path = Path(directory) / 'chat_history.sqlite3'
        self._last_seen = None
        self._erase_pending = None

    def _run(self, fn, default=None):
        try:
            # Polling must never create a database or recover interrupted turns.
            uri = self.path.resolve().as_uri() + '?mode=rw'
            with closing(sqlite3.connect(uri, uri=True, timeout=0.1)) as conn:
                conn.execute('PRAGMA foreign_keys=ON')
                conn.execute('PRAGMA secure_delete=ON')
                with conn:
                    return fn(conn)
        except (OSError, sqlite3.Error):
            return default

    @staticmethod
    def _exists(conn):
        return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='chat_followups'").fetchone()

    def observe(self, turn, now, enabled):
        """Called after finish_turn. Never infer a topic from a reply or a plan."""
        if enabled is not True:
            self.clear()
            return
        if not turn or turn.get('purpose') != 'chat':
            return
        text = re.sub(r'\s+', '', str(turn.get('user_text') or ''))
        if not text or re.search(r'["“”‘’「」『』]|举例|比如|如果|假如|同学说|朋友说|是不是|要不要', text):
            return
        scope = _closure_scope(text)
        if scope:
            self.clear(scope)
            return
        key = turn.get('id')
        if not key or key == self._last_seen or turn.get('status') != 'complete':
            return
        topic = _topic(text)
        if not topic:
            return

        def save(conn):
            if not conn.execute("SELECT 1 FROM turns WHERE id=? AND purpose='chat' AND status='complete'",
                                (key,)).fetchone():
                return False
            conn.execute('''CREATE TABLE IF NOT EXISTS chat_followups(
                turn_id TEXT PRIMARY KEY REFERENCES turns(id) ON DELETE CASCADE,
                topic TEXT NOT NULL, created_at TEXT NOT NULL)''')
            conn.execute('DELETE FROM chat_followups')
            conn.execute('INSERT INTO chat_followups VALUES(?,?,?)', (key, topic, stamp(_moment(now))))
            return True

        if self._run(save):
            self._last_seen = key
            self._erase_pending = None

    def due(self, now, enabled):
        """A quiet period may delay a valid invitation without consuming it."""
        if enabled is not True or self._erase_pending:
            self.clear('*' if enabled is not True else self._erase_pending)
            return None
        now = _moment(now)

        def read(conn):
            if not self._exists(conn):
                return None
            row = conn.execute('''SELECT f.turn_id, f.topic, f.created_at, c.id
                FROM chat_followups f LEFT JOIN turns t ON t.id=f.turn_id
                AND t.status='complete' AND t.purpose='chat'
                LEFT JOIN conversations c ON c.id=t.conversation_id LIMIT 1''').fetchone()
            if not row:
                return None
            key, topic, raw, source = row
            try:
                created = datetime.fromisoformat(raw)
                age = now - created
            except (TypeError, ValueError, OverflowError):
                age = _MAX_AGE
            if not source or topic not in _TOPICS or age >= _MAX_AGE:
                conn.execute('DELETE FROM chat_followups WHERE turn_id=?', (key,))
                return None
            if age < _MIN_AGE:
                return None
            days = (now.astimezone(LOCAL_ZONE).date() - created.astimezone(LOCAL_ZONE).date()).days
            when = ('早些时候', '昨天', '前天')[days]
            label, message = _TOPICS[topic]
            return ChatFollowup(key, topic, created, when + '提到的' + message, label)

        return self._run(read)

    def consume(self, turn_id):
        """Atomically claim once. A stale UI candidate cannot erase a newer one."""
        if self._erase_pending:
            return False

        def claim(conn):
            return conn.execute('''DELETE FROM chat_followups WHERE turn_id=? AND turn_id IN (
                SELECT t.id FROM turns t JOIN conversations c ON c.id=t.conversation_id
                WHERE t.id=? AND t.status='complete' AND t.purpose='chat')''', (turn_id, turn_id)).rowcount == 1

        return self._run(claim, False)

    def clear(self, scope='*'):
        if not self.path.is_file():
            self._erase_pending = None
            return True
        if self._erase_pending == '*':
            scope = '*'

        def remove(conn):
            if self._exists(conn):
                conn.execute("DELETE FROM chat_followups WHERE ?='*' OR topic=?", (scope, scope))
            return True

        self._erase_pending = None if self._run(remove, False) else scope
        return not self._erase_pending
