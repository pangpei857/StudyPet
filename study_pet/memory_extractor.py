"""Silent background extractor that distills user preferences, facts, and speaking style."""
import json
import logging
import re
from uuid import uuid4

from PySide6.QtCore import QObject, QTimer, Signal

from .chat_core import ChatConfig, is_local_endpoint, parse_actions
from .chat_network import ChatClient
from .secrets import KeyVault


_MEMORY_CUE = re.compile(
    r'叫我|称呼我|以后.{0,8}(?:回答|回复|说话|语气|风格|聊|叫|用)|'
    r'说话(?:方式|风格)|语气|太官方|别太|不要老|少用|多用|'
    r'我(?:喜欢|不喜欢|讨厌|习惯|偏好|平时|最近在|目前在|主要做|专业是|工作是|是做)|'
    r'简短(?:点|一点|些)|详细(?:点|一点|些)|幽默(?:点|一点|些)|先(?:说|给)结论|emoji|颜文字',
    re.IGNORECASE,
)

_EXTRACTOR_PROMPT = '''你是用户的长期记忆与说话风格整理器。请阅读“现有画像”和“最新几轮对话”，只提取用户明确表达或稳定透露的长期信息与说话风格偏好。
严格规则：
1. 只提取跨天仍然有价值的稳定信息（称呼、说话风格/语气/篇幅/表情要求、忌讳、长期兴趣/工作或学习领域/习惯、值得记住的学习要点或未解问题）。
2. 不要记录一次性闲聊、临时情绪（如“今天有点困”）、纯日程提醒或模型自己的猜测。
3. 若用户改变了偏好（例如以前要详细，现在要求简短；或换了称呼/习惯），用新值覆盖对应字段，并把被推翻的旧项放进 remove_* 列表以消除冲突。
4. 如果这几轮没有任何值得长期记住的新信息，全部返回 null 或空数组。
5. 只输出严格合法的 JSON 对象，不要包含 Markdown 代码块或任何解释：
{
  "user_name": null,
  "style_preset": null,
  "verbosity": null,
  "emoji_level": null,
  "add_tone_notes": [],
  "remove_tone_notes": [],
  "add_facts": [],
  "remove_facts": [],
  "add_avoids": [],
  "remove_avoids": [],
  "add_memories": [{"kind": "preference|learning_point|open_question", "content": "不超过80字", "replaces": ""}]
}
其中 style_preset 仅限 null / "warm" / "concise" / "playful" / "calm" / "custom"；
verbosity 仅限 null / "short" / "normal" / "detailed"；
emoji_level 仅限 null / "none" / "light" / "rich"。'''


def has_memory_cue(text):
    value = str(text or '').strip()
    if len(value) < 4:
        return False
    return bool(_MEMORY_CUE.search(value))


def parse_extraction(text):
    value = str(text or '').strip()
    if value.startswith('```'):
        value = re.sub(r'^```(?:json)?\s*|\s*```$', '', value, flags=re.IGNORECASE)
    data = json.loads(value)
    if not isinstance(data, dict):
        raise ValueError('Extraction result must be a JSON object')
    return data


class MemoryExtractor(QObject):
    """Runs silently on its own ChatClient after casual chat turns to evolve memory & style."""

    learned = Signal(str, object)

    def __init__(self, store, persona, long_memory, *, parent=None, client=None,
                 vault=None, debounce_ms=1200, batch_size=3):
        super().__init__(parent)
        self.store = store
        self.persona = persona
        self.long_memory = long_memory
        self.vault = vault if vault is not None else KeyVault(store.path.parent)
        self.client = client if client is not None else ChatClient(self)
        self.debounce_ms = max(0, int(debounce_ms))
        self.batch_size = max(1, int(batch_size))
        self._pending = []
        self._in_flight_turns = []
        self._shutting_down = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.flush)
        self.client.completed.connect(self._on_completed)
        self.client.failed.connect(self._on_failed)
        self.client.stopped.connect(self._on_failed)

    @property
    def busy(self):
        return self.client.busy

    def cancel_pending(self):
        self._timer.stop()
        self._pending.clear()
        self._in_flight_turns.clear()
        if self.client.busy:
            self.client.stop()

    def observe_turn(self, turn_id, user_text, assistant_answer, had_schedule_only=False):
        if self.store.get('model_privacy')=='rules' or not is_local_endpoint(
                ChatConfig.from_dict(self.store.get('chat', {})).base_url):
            return False
        if not self.long_memory.enabled or not self.persona.auto_learn:
            return False
        text = str(user_text or '').strip()
        if len(text) < 3:
            return False
        cue = has_memory_cue(text)
        if had_schedule_only and not cue:
            return False
        clean_answer = parse_actions(str(assistant_answer or ''))[0][:500]
        self._pending.append((str(turn_id or ''), text[:600], clean_answer))
        self._pending = self._pending[-6:]
        if cue or len(self._pending) >= self.batch_size:
            self._schedule_flush()
            return True
        return False

    def flush_if_pending(self, min_turns=2):
        if len(self._pending) >= min_turns and self.long_memory.enabled and self.persona.auto_learn:
            self.flush()

    def _schedule_flush(self):
        if self.debounce_ms == 0:
            self.flush()
        else:
            self._timer.start(self.debounce_ms)

    def flush(self):
        self._timer.stop()
        if self.client.busy or not self._pending:
            return False
        if not self.long_memory.enabled or not self.persona.auto_learn:
            self._pending.clear()
            return False
        config = ChatConfig.from_dict(self.store.get('chat', {}))
        if self.store.get('model_privacy')=='rules' or not is_local_endpoint(config.base_url):
            self._pending.clear()
            return False
        config.thinking = False
        try:
            config.validate()
            key = self.vault.load(config.base_url)
        except ValueError:
            return False
        if not key and not is_local_endpoint(config.base_url):
            return False

        turns = list(self._pending)
        self._pending.clear()
        self._in_flight_turns = turns

        existing_prefs = [p['content'] for p in self.long_memory.items('preference', 'active', 8)]
        dialogue = '\n'.join(f'用户：{u}\n助手：{a}' for _, u, a in turns)
        user_payload = (
            f'现有画像：{self.persona.extractor_summary()}\n'
            f'现有长期偏好：{json.dumps(existing_prefs, ensure_ascii=False)}\n\n'
            f'最新对话：\n{dialogue}'
        )
        messages = [
            {'role': 'system', 'content': _EXTRACTOR_PROMPT},
            {'role': 'user', 'content': user_payload},
        ]
        try:
            return bool(self.client.start(config, key, messages, purpose='summary'))
        except ValueError:
            self._in_flight_turns = []
            return False

    def _on_completed(self, answer, reason):
        turns = self._in_flight_turns
        self._in_flight_turns = []
        if not turns:
            return
        if not self.long_memory.enabled or not self.persona.auto_learn:
            return
        try:
            data = parse_extraction(answer)
        except (ValueError, TypeError):
            logging.debug('Background memory extractor returned unparseable JSON')
            return

        old_snapshot = self.persona.snapshot()
        changes = self.persona.apply_updates(data)
        created_memories = []
        source_ids = [tid for tid, _, _ in turns if tid]
        raw_memories = data.get('add_memories') if isinstance(data.get('add_memories'), list) else []
        for entry in raw_memories[:4]:
            if not isinstance(entry, dict):
                continue
            kind = entry.get('kind')
            content = ' '.join(str(entry.get('content', '')).split())[:80]
            if kind not in {'preference', 'learning_point', 'open_question'} or len(content) < 2:
                continue
            replaces = str(entry.get('replaces') or '').strip()
            if replaces:
                mid = self.long_memory.supersede(kind, replaces, content, source='auto_memory')
            else:
                mid = self.long_memory.remember(kind, content, source='auto_memory', source_ids=source_ids)
            if mid:
                created_memories.append({'id': mid, 'content': content})
                changes.append('记住：' + content)

        if not changes:
            self._resume_pending()
            return
        summary = '已自动学习：' + '；'.join(changes[:3]) + (' 等' if len(changes) > 3 else '')
        receipt = {
            'id': uuid4().hex,
            'label': summary,
            'undo_kind': 'restore_persona_batch',
            'payload': {
                'turn_id': turns[-1][0] if turns else '',
                'persona_snapshot': old_snapshot,
                'memory_ids': [m['id'] for m in created_memories],
                'summary': summary,
            },
            'undone': False,
        }
        self.learned.emit(summary, receipt)
        self._resume_pending()

    def _resume_pending(self):
        if not self._shutting_down and self._pending and self.long_memory.enabled and self.persona.auto_learn:
            if any(has_memory_cue(u) for _, u, _ in self._pending) or len(self._pending) >= self.batch_size:
                self._schedule_flush()

    def _on_failed(self, *args):
        self._in_flight_turns = []
        self._resume_pending()

    def shutdown(self):
        self._shutting_down = True
        self._timer.stop()
        self._pending.clear()
        self._in_flight_turns = []
        if self.client.busy:
            self.client.stop()
