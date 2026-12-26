"""Persistent user profile and adaptive speaking-style persona for the desktop pet."""
from copy import deepcopy
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re


# Mode, tone, and timing are applied together only on an explicit preset change.
ROLE_PRESETS = {
    'efficiency': ('效率管家', 'balanced', 'concise', 'drop_typing', 2.0),
    'coach': ('轻监督助手', 'balanced', 'playful', 'breakpoint', 2.0),
    'buddy': ('学习伙伴 / 情感搭子', 'supportive', 'playful', 'breakpoint', 1.5),
    'quiet': ('安静自习室搭子', 'quiet', 'calm', 'ambient', 2.0),
}

STYLE_PRESETS = {
    'warm': ('温和搭子', '温和、亲切、像贴心的工位好朋友，不居高临下。'),
    'concise': ('干脆高效', '简洁利落、先给结论和下一步，少废话、不寒暄。'),
    'playful': ('轻松幽默', '轻松活泼、偶尔带点善意的小吐槽和猫咪俏皮感，但不油腻。'),
    'calm': ('沉稳克制', '平静理性、简短温和、低打扰，不煽情、不夸张。'),
    'custom': ('个性定制', '优先遵循下面列出的具体说话风格细则。'),
}
VERBOSITY_LABELS = {
    'short': ('简短精炼', '闲聊尽量 1～3 句话，解答也先给核心结论，避免长篇大论。'),
    'normal': ('适中自然', '闲聊简短自然，需要解释问题时给出清晰适度的说明。'),
    'detailed': ('详细展开', '讲问题时主动补充步骤、原理或例子，讲透彻。'),
}
EMOJI_LABELS = {
    'none': ('不用表情', '不要使用颜文字或 emoji。'),
    'light': ('少量点缀', '偶尔可用 1 个自然表情或“喵”，不要堆砌。'),
    'rich': ('活泼一点', '可以适当穿插轻快的表情或猫咪口癖增强亲和力。'),
}

_PET_LINES = {
    'warm': {
        'idle': '我在这里，\n安安静静地陪着你。',
        'care': '辛苦啦，先放松一下。\n要不要喝口水？',
        'remind': '喵，该看看小目标啦。\n我们一起推进这一步。',
        'encourage': '喵！一起加油。',
        'pet': '呼噜……好舒服。',
        'poke': '喵？肚子痒痒的！',
        'tail': '尾巴收到啦。',
        'rest': '陪你闭眼歇一会儿。\n准备好了再出发。',
    },
    'concise': {
        'idle': '在岗，随时叫我。',
        'care': '累了就歇两分钟，喝口水。',
        'remind': '该推进当前任务了。',
        'encourage': '稳住，继续推进。',
        'pet': '摸头收到，继续干活吧。',
        'poke': '别戳，我在待命。',
        'tail': '收到。',
        'rest': '休息一下，到点叫你。',
    },
    'playful': {
        'idle': '工位摸鱼小猫已就位，有事随时喊我～',
        'care': '大脑要冒烟啦，先喝口水喘口气！',
        'remind': '喵呜，小目标在向你招手啦～',
        'encourage': '冲呀，早点搞定早点下班！',
        'pet': '呼噜呼噜～再摸两下我就帮你干活（做梦）。',
        'poke': '嘿！肚皮是收费项目！',
        'tail': '尾巴摇起来了，准你摸一下。',
        'rest': '电量告急，一起合法闭眼充会儿电。',
    },
    'calm': {
        'idle': '我在，需要时随时说话。',
        'care': '先缓一缓，喝口水再继续。',
        'remind': '可以回到刚才的安排了。',
        'encourage': '按自己的节奏来就好。',
        'pet': '嗯，安心继续吧。',
        'poke': '我在听。',
        'tail': '收到。',
        'rest': '安静歇一会儿。',
    },
}


def _norm(text):
    return re.sub(r'\s+', '', str(text or '')).lower()


def _clean(text, limit=80):
    return ' '.join(str(text or '').split())[:limit]


def _default_data():
    return {
        'user_name': '',
        'style_preset': 'playful',
        'verbosity': 'normal',
        'emoji_level': 'light',
        'tone_notes': [],
        'user_facts': [],
        'avoids': [],
        'auto_learn': True,
        'updated_at': '',
    }


class PersonaProfile:
    """Stores user preferences, persistent facts, and speaking style with conflict-free merges."""

    def __init__(self, directory, clock=None):
        self.path = Path(directory) / 'persona_profile.json'
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.data = _default_data()
        self.revision = 0
        self._load()

    def _load(self):
        try:
            raw = json.loads(self.path.read_text(encoding='utf-8'))
            if isinstance(raw, dict):
                self._apply_dict(raw)
        except (OSError, ValueError):
            pass

    def _apply_dict(self, raw):
        d = _default_data()
        d['user_name'] = _clean(raw.get('user_name', ''), 24)
        if raw.get('style_preset') in STYLE_PRESETS:
            d['style_preset'] = raw['style_preset']
        if raw.get('verbosity') in VERBOSITY_LABELS:
            d['verbosity'] = raw['verbosity']
        if raw.get('emoji_level') in EMOJI_LABELS:
            d['emoji_level'] = raw['emoji_level']
        for field, cap in (('tone_notes', 6), ('user_facts', 12), ('avoids', 6)):
            items = raw.get(field)
            if isinstance(items, list):
                cleaned = []
                seen = set()
                for item in items:
                    text = _clean(item, 80)
                    key = _norm(text)
                    if len(text) >= 2 and key not in seen:
                        seen.add(key)
                        cleaned.append(text)
                d[field] = cleaned[:cap]
        if isinstance(raw.get('auto_learn'), bool):
            d['auto_learn'] = raw['auto_learn']
        if isinstance(raw.get('updated_at'), str):
            d['updated_at'] = raw['updated_at'][:40]
        self.data = d

    def save(self):
        self.data['updated_at'] = self.clock().astimezone(timezone.utc).isoformat(timespec='seconds')
        self.revision += 1
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix('.tmp')
            tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding='utf-8')
            os.replace(tmp, self.path)
            return True
        except OSError:
            logging.exception('Could not save persona profile')
            return False

    def snapshot(self):
        return deepcopy(self.data)

    def restore(self, snap):
        if not isinstance(snap, dict):
            return False
        self._apply_dict(snap)
        return self.save()

    def reset_style(self):
        self.data['style_preset'] = 'playful'
        self.data['verbosity'] = 'normal'
        self.data['emoji_level'] = 'light'
        self.data['tone_notes'] = []
        self.data['avoids'] = []
        return self.save()

    @property
    def user_name(self):
        return self.data['user_name']

    @property
    def style_preset(self):
        return self.data['style_preset']

    @property
    def verbosity(self):
        return self.data['verbosity']

    @property
    def emoji_level(self):
        return self.data['emoji_level']

    @property
    def auto_learn(self):
        return self.data['auto_learn']

    def set_auto_learn(self, enabled):
        self.data['auto_learn'] = bool(enabled)
        return self.save()

    def is_customized(self):
        d = self.data
        return bool(
            d['user_name']
            or d['style_preset'] != 'playful'
            or d['verbosity'] != 'normal'
            or d['emoji_level'] != 'light'
            or d['tone_notes']
            or d['user_facts']
            or d['avoids']
        )

    def _merge_list(self, field, adds, removes, cap):
        current = list(self.data[field])
        changed = []
        for rem in removes or ():
            rkey = _norm(rem)
            if not rkey:
                continue
            kept = []
            for item in current:
                ikey = _norm(item)
                if rkey == ikey or (len(rkey) >= 3 and (rkey in ikey or ikey in rkey)):
                    changed.append(f'移除：{item}')
                else:
                    kept.append(item)
            current = kept
        for add in adds or ():
            text = _clean(add, 80)
            akey = _norm(text)
            if len(text) < 2:
                continue
            if any(_norm(x) == akey for x in current):
                continue
            current.append(text)
            changed.append(text)
        self.data[field] = current[-cap:]
        return changed

    def apply_updates(self, updates):
        """Apply validated delta updates and return list of concise human-readable changes."""
        if not isinstance(updates, dict):
            return []
        changes = []
        if 'user_name' in updates and updates['user_name'] is not None:
            name = _clean(updates['user_name'], 24)
            if name != self.data['user_name']:
                self.data['user_name'] = name
                changes.append(f'称呼 → {name}' if name else '清除称呼')
        if updates.get('style_preset') in STYLE_PRESETS and updates['style_preset'] != self.data['style_preset']:
            self.data['style_preset'] = updates['style_preset']
            changes.append('风格 → ' + STYLE_PRESETS[updates['style_preset']][0])
        if updates.get('verbosity') in VERBOSITY_LABELS and updates['verbosity'] != self.data['verbosity']:
            self.data['verbosity'] = updates['verbosity']
            changes.append('篇幅 → ' + VERBOSITY_LABELS[updates['verbosity']][0])
        if updates.get('emoji_level') in EMOJI_LABELS and updates['emoji_level'] != self.data['emoji_level']:
            self.data['emoji_level'] = updates['emoji_level']
            changes.append('表情 → ' + EMOJI_LABELS[updates['emoji_level']][0])

        for field, add_key, rem_key, cap, prefix in (
            ('tone_notes', 'add_tone_notes', 'remove_tone_notes', 6, '风格'),
            ('user_facts', 'add_facts', 'remove_facts', 12, '了解'),
            ('avoids', 'add_avoids', 'remove_avoids', 6, '避雷'),
        ):
            adds = updates.get(add_key) if isinstance(updates.get(add_key), list) else []
            rems = updates.get(rem_key) if isinstance(updates.get(rem_key), list) else []
            diff = self._merge_list(field, adds, rems, cap)
            for item in diff:
                changes.append(f'{prefix}：{item}' if not item.startswith('移除：') else item)

        if changes:
            self.save()
        return changes

    def prompt_block(self):
        """Format active persona and user profile as clear instructions for DeepSeek."""
        d = self.data
        lines = []
        if d['user_name']:
            lines.append(f"- 称呼用户为「{d['user_name']}」。")
        preset_name, preset_desc = STYLE_PRESETS[d['style_preset']]
        verb_name, verb_desc = VERBOSITY_LABELS[d['verbosity']]
        emoji_name, emoji_desc = EMOJI_LABELS[d['emoji_level']]
        lines.append(f'- 整体语气（{preset_name}）：{preset_desc}')
        lines.append(f'- 回复篇幅（{verb_name}）：{verb_desc}')
        lines.append(f'- 表情习惯（{emoji_name}）：{emoji_desc}')
        if d['tone_notes']:
            lines.append('- 说话风格细则：' + '；'.join(d['tone_notes']))
        if d['avoids']:
            lines.append('- 请避免：' + '；'.join(d['avoids']))
        if d['user_facts']:
            lines.append('- 你记得的关于用户的常驻信息：' + '；'.join(d['user_facts']))
        return '\n'.join(lines)[:1000]

    def extractor_summary(self):
        """Compact JSON summary sent to the background memory extractor for conflict resolution."""
        return json.dumps({
            'user_name': self.data['user_name'],
            'style_preset': self.data['style_preset'],
            'verbosity': self.data['verbosity'],
            'emoji_level': self.data['emoji_level'],
            'tone_notes': self.data['tone_notes'],
            'user_facts': self.data['user_facts'],
            'avoids': self.data['avoids'],
        }, ensure_ascii=False)

    def pet_line(self, action_key, fallback=''):
        bank = _PET_LINES.get(self.data['style_preset'], _PET_LINES['warm'])
        line = bank.get(action_key, fallback)
        if not line:
            return ''
        name = self.data['user_name']
        if name and action_key in {'care', 'encourage', 'remind'}:
            return f'{name}，{line}'
        return line


def parse_local_style_command(text):
    """Parse explicit offline persona/style adjustments like '以后叫我阿伟' or '以后说话简短点'."""
    value = str(text or '').strip().rstrip('。！!~～').strip()
    if not value or len(value) > 80 or re.search(r'[?？]|(?:吗|么|呢)$|如果|假如', value):
        return None
    updates = {}
    name_match = re.search(r'(?:以后|平时|请|帮我)?(?:叫我|称呼我(?:为)?)[\s：:「“"\']*([^\s，,。！!？?「」“”"\']{1,12})', value)
    if name_match and not re.search(r'喝水|起床|休息|吃饭|开会|打卡|下班|学习', name_match.group(1)):
        updates['user_name'] = name_match.group(1)

    if re.search(r'(?:简短|简洁|短一点|短些|少废话|直奔主题|先说结论|干脆)', value) and re.search(r'以后|回答|回复|说话|语气|风格|偏好', value):
        updates['verbosity'] = 'short'
        if '干脆' in value or '少废话' in value:
            updates['style_preset'] = 'concise'
    elif re.search(r'(?:详细|讲细|多展开|细致)', value) and re.search(r'以后|回答|回复|说话|讲解', value):
        updates['verbosity'] = 'detailed'

    if re.search(r'(?:幽默|俏皮|吐槽|有趣|活泼|搞笑)', value) and re.search(r'以后|说话|语气|风格|聊', value):
        updates['style_preset'] = 'playful'
    elif re.search(r'(?:沉稳|克制|理性|冷静|少打扰)', value) and re.search(r'以后|说话|语气|风格', value):
        updates['style_preset'] = 'calm'
    elif re.search(r'(?:温和|温柔|亲切)', value) and re.search(r'以后|说话|语气|风格', value):
        updates['style_preset'] = 'warm'

    if re.search(r'(?:不要|别用|少用).*(?:emoji|表情|颜文字)', value, re.IGNORECASE):
        updates['emoji_level'] = 'none'
    elif re.search(r'(?:多用|加点).*(?:emoji|表情)', value, re.IGNORECASE):
        updates['emoji_level'] = 'rich'

    return updates or None
