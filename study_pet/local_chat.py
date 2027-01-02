"""Zero-model offline companion responder and natural-language desk command handler."""
from datetime import datetime
import json
import re

from .desk_commands import _number, desk_command, negated_reminder
from .history import LOCAL_ZONE
from .support_dialogue import support_reply


_NUM = r'(?:[0-9]{1,3}|[零一二两三四五六七八九十]{1,3})'

_FOCUS_CMD = re.compile(
    rf'^(?:请|帮我|给我)?(?:开始专注|专注|来个番茄钟?|开启番茄钟?|学习计时)\s*'
    rf'(?:(?P<mins>{_NUM})\s*(?:分钟|分))?\s*(?P<title>.{{0,60}})$'
)
_FOCUS_CMD_ALT = re.compile(
    rf'^(?:请|帮我)?(?:开始专注|专注)\s*(?P<title>[^0-9零一二两三四五六七八九十]{{2,40}}?)\s*(?P<mins>{_NUM})\s*(?:分钟|分)$'
)
_TODO_ADD = re.compile(r'^(?:请|帮我)?(?:记个?|添加|加个?|新建|记录)?待办[：:，, ]+(.{2,80})$')
_TODO_DONE = re.compile(r'^(?:我)?(?:完成了?|做完了?|搞定了?|划掉|勾掉|把)(.+?)(?:标记(?:为)?完成|完成了?|做完了?|搞定了?)?$')
_TODO_DEL = re.compile(r'^(?:请|帮我)?(?:删除|删掉|取消|移除)(?:待办|日程|提醒)?[：:，, ]*(.{2,60})$')
_NAME_CMD = re.compile(r'^(?:以后|请|之后)?(?:叫我|称呼我(?:为)?)[：:，, ]*([^\s，,。！!？?]{1,16})$')
_SCHEDULE_QUERY = re.compile(
    r'^(?:查一下|看看|查看|列出|告诉我)?我?(?:(今天|今日|明天|明日|这周|本周|接下来|所有|全部))?'
    r'(?:有(?:什么|哪些)|的)?(?:安排|日程|待办|计划|提醒)[？?]?$'
)
_PROGRESS_QUERY = re.compile(
    r'^(?:我)?(?:今天|今日)?(?:学了多久|专注了多久|学习进度|完成了几轮|学了多少|今天进度)[？?]?$'
)


def _parse_int(text):
    if not text:
        return -1
    if text.isdecimal():
        return int(text)
    return _number(text)


def _strip_polite(text):
    return str(text or '').strip().rstrip('。！!~～').strip()


def _tone_prefix(persona):
    name = (getattr(persona, 'user_name', '') or '').strip() if persona else ''
    return f'{name}，' if name else ''


def _tone_tail(persona):
    preset = getattr(persona, 'style_preset', 'warm') if persona else 'warm'
    return ' 喵～' if preset == 'playful' else ''


def build_offline_plan(raw_text, context=None):
    """Build an editable 3-step Pomodoro plan locally without calling an external LLM."""
    ctx = context or {}
    text = _strip_polite(raw_text)
    cleaned = re.sub(
        r'^(?:请|帮我|请帮我)?(?:把我的学习目标|把这个学习目标|拆分(?:当前)?(?:任务|目标)|拆解(?:当前)?(?:任务|目标)|拆成可执行的小步骤)[：:，, ]*',
        '',
        text,
    ).strip()
    goal = cleaned if len(cleaned) >= 2 and '小步骤' not in cleaned else str(ctx.get('task') or '').strip()
    if not goal:
        goal = '当前学习目标'
    goal = goal[:42]
    total = int(ctx.get('planned_minutes') or 30)
    total = max(15, min(90, total))
    step1 = max(5, round(total * 0.25))
    step3 = max(5, round(total * 0.20))
    step2 = max(5, total - step1 - step3)
    return {
        'summary': f'已按离线番茄节奏把「{goal}」拆成 3 个容易上手的小步骤（可在下方直接修改名称和分钟数）：',
        'steps': [
            {'title': f'快速浏览「{goal}」范围并标出 1~2 个关键难点', 'minutes': step1},
            {'title': f'专注攻克「{goal}」的核心内容或例题练习', 'minutes': step2},
            {'title': f'合上资料，口述或写下「{goal}」的 3 个要点并复盘', 'minutes': step3},
        ],
    }


def _try_tool_command(text, now, tool_executor, local_command, context, today_stats, persona):
    """Parse unambiguous offline commands and execute them via the validated tool runner."""
    receipts = []
    prefix = _tone_prefix(persona)
    tail = _tone_tail(persona)

    if negated_reminder(text):
        return {'answer': '好的，这次没有新建提醒，已有的安排保持不变。', 'mood': 'idle',
                'receipts': [], 'plan': None}

    action = desk_command(text, now)
    if action and (local_command or (action['type'] == 'add_event' and tool_executor)):
        if local_command:
            outcome = local_command(action)
        else:
            args = {key: value for key, value in action.items() if key != 'type'}
            outcome = tool_executor('create_schedule', {'kind': 'event', **args})
        if isinstance(outcome, dict):
            msg = str(outcome.get('message', ''))
            if outcome.get('receipt'):
                receipts.append(outcome['receipt'])
        else:
            msg = str(outcome)
        return {'answer': msg, 'mood': 'encourage', 'receipts': receipts, 'plan': None}

    if not tool_executor:
        return None

    # Schedule / todo listing
    m_query = _SCHEDULE_QUERY.match(text)
    if m_query:
        token = m_query.group(1) or ''
        rng = {'今天': 'today', '今日': 'today', '明天': 'tomorrow', '明日': 'tomorrow',
               '这周': 'week', '本周': 'week', '接下来': 'week', '所有': 'all', '全部': 'all'}.get(token, 'all' if '待办' in text else 'today')
        outcome = tool_executor('list_schedules', {'range': rng})
        return {'answer': outcome.get('message') or '目前还没有未完成的安排。', 'mood': 'idle', 'receipts': [], 'plan': None}

    # Today's study progress query
    if _PROGRESS_QUERY.match(text):
        stats = today_stats or {}
        completed = int(stats.get('completed', 0))
        minutes = int(stats['seconds']) // 60 if 'seconds' in stats else int(stats.get('minutes', 0))
        ctx = context or {}
        state = str(ctx.get('state') or '未开始')
        task = str(ctx.get('task') or '').strip()
        rem = int(ctx.get('remaining_seconds') or 0)
        parts = [f'{prefix}今天已经完成 {completed} 轮专注，累计约 {minutes} 分钟啦。']
        if state == '进行中' and task:
            parts.append(f'当前正在专注「{task}」，还剩 {max(1, (rem + 59) // 60)} 分钟，继续保持！')
        elif task:
            parts.append(f'学习面板里写着「{task}」（{state}），想开始时随时点“开始专注”或直接跟我说“开始专注25分钟”。')
        else:
            parts.append('随时可以告诉我“开始专注25分钟 背单词”直接开计时～')
        return {'answer': '\n'.join(parts), 'mood': 'encourage' if completed > 0 else 'idle', 'receipts': [], 'plan': None}

    # Start focus session
    m_focus = _FOCUS_CMD_ALT.match(text) or _FOCUS_CMD.match(text)
    if m_focus:
        mins = _parse_int(m_focus.group('mins')) if m_focus.group('mins') else int((context or {}).get('planned_minutes') or 25)
        mins = max(1, min(120, mins if mins > 0 else 25))
        title = (m_focus.group('title') or '').strip() or str((context or {}).get('task') or '').strip() or '专注学习'
        outcome = tool_executor('start_focus', {'title': title[:80], 'minutes': mins})
        return {'answer': f'{prefix}{outcome.get("message", "已开始专注。")}{tail}', 'mood': 'encourage' if outcome.get('ok') else 'care', 'receipts': [], 'plan': None}

    # Add todo (flexible phrasing)
    m_todo = _TODO_ADD.match(text)
    if m_todo:
        title = m_todo.group(1).strip()
        outcome = tool_executor('create_schedule', {'kind': 'todo', 'title': title[:80]})
        if outcome.get('receipt'):
            receipts.append(outcome['receipt'])
        return {'answer': f'{prefix}{outcome.get("message", "已记入待办。")}{tail}', 'mood': 'encourage', 'receipts': receipts, 'plan': None}

    # Complete todo/event
    if any(k in text for k in ('完成了', '做完了', '标记完成', '标记为完成', '划掉', '勾掉')):
        m_done = _TODO_DONE.match(text)
        if m_done:
            target = m_done.group(1).strip().strip('：:，, ')
            if len(target) >= 2 and not re.search(r'今天|刚才|终于|全部', target):
                outcome = tool_executor('complete_schedule', {'target': target[:80]})
                if outcome.get('ok'):
                    if outcome.get('receipt'):
                        receipts.append(outcome['receipt'])
                    return {'answer': f'{prefix}太棒啦，{outcome.get("message", "已标记完成！")}{tail}', 'mood': 'encourage', 'receipts': receipts, 'plan': None}

    # Delete todo/event
    m_del = _TODO_DEL.match(text)
    if m_del:
        target = m_del.group(1).strip()
        if len(target) >= 2:
            outcome = tool_executor('delete_schedule', {'target': target[:80]})
            if outcome.get('ok'):
                if outcome.get('receipt'):
                    receipts.append(outcome['receipt'])
                return {'answer': f'{prefix}{outcome.get("message", "已删除。")}{tail}', 'mood': 'idle', 'receipts': receipts, 'plan': None}

    # Nickname update
    m_name = _NAME_CMD.match(text)
    if m_name:
        new_name = m_name.group(1).strip()
        outcome = tool_executor('update_persona', {'user_name': new_name})
        if outcome.get('receipt'):
            receipts.append(outcome['receipt'])
        return {'answer': f'记住啦，以后就叫你{new_name}！{tail}', 'mood': 'encourage', 'receipts': receipts, 'plan': None}

    return None


def respond_offline(
    raw_text,
    *,
    purpose='chat',
    context=None,
    today_stats=None,
    now=None,
    persona=None,
    tool_executor=None,
    local_command=None,
    recent=(),
    selected='',
    casual_turn=None,
):
    """Handle chat or task-planning locally with zero external API or LLM dependency."""
    now = now or datetime.now(LOCAL_ZONE)
    ctx = context or {}
    text = _strip_polite(raw_text)

    if purpose == 'plan':
        plan = build_offline_plan(text, ctx)
        return {
            'answer': json.dumps(plan, ensure_ascii=False),
            'mood': 'encourage',
            'receipts': [],
            'plan': plan,
        }

    cmd_result = _try_tool_command(text, now, tool_executor, local_command, ctx, today_stats, persona)
    if cmd_result is not None:
        return cmd_result

    prefix = _tone_prefix(persona)
    tail = _tone_tail(persona)
    concise = getattr(persona, 'style_preset', 'warm') == 'concise' if persona else False
    task = str(ctx.get('task') or '').strip()
    state = str(ctx.get('state') or '未开始')
    stats = today_stats or {}
    completed = int(stats.get('completed', 0))
    lower = text.lower()

    reply = support_reply(text, task, recent, selected)
    if reply:
        return {'answer': prefix + reply, 'mood': 'care', 'receipts': [], 'plan': None}

    # Help / capability guide
    if re.search(r'帮助|怎么用|你能干[嘛什么]|有什么功能|指令|口令|离线模式', text):
        return {
            'answer': (
                f'{prefix}我现在在「轻量离线陪伴模式」，不接 API 也能直接帮你做这些事：\n'
                '· 设提醒：「30分钟后提醒我喝水」「明天下午3点提醒我开组会」「每天早上8点提醒我背单词」\n'
                '· 管待办：「记个待办 刷一套高数」「今天有什么安排」「完成了 刷一套高数」\n'
                '· 开计时：「开始专注 25分钟 背单词」「今天学了多久」\n'
                '· 改称呼：「以后叫我阿伟」 · 聊心事 / 拆任务（点“拆分当前任务”也能离线出 3 步模板）\n'
                '想解锁自由解题和深度对话，点「模型配置」即可免 Key 一键连本机 Ollama，或填入自己的 API Key。'
            ),
            'mood': 'idle',
            'receipts': [],
            'plan': None,
        }

    # Tired / sleepy / burnt out
    if re.search(r'好累|很累|太累|累了|困了|好困|学不动|学不下去|不想学|没电|撑不住|歇一?会|休息一下', text):
        if concise:
            ans = f'{prefix}先停下来喝口水、闭眼歇 5 分钟，精力回一点再继续。'
        else:
            extra = f'今天已经完成 {completed} 轮啦，' if completed > 0 else ''
            ans = (
                f'{prefix}{extra}累了就别硬扛呀{tail}\n'
                '先离开屏幕远眺 30 秒、喝口水伸个懒腰；等缓过劲来，我们可以只开一个超轻的 10 分钟小起步。'
            )
        if state != '进行中':
            target_title = task or '轻松热身一小步'
            ans += f'\n<<ACTION {{"type":"start_focus","title":"{target_title[:30]}","minutes":10}}>>'
        return {'answer': ans, 'mood': 'care', 'receipts': [], 'plan': None}


    # Celebrating / progress
    if re.search(r'搞定|做完了|太棒|开心|考过|通过了|进步|加油|冲呀|冲鸭', text):
        ans = f'{prefix}太厉害啦，给你大大的赞！保持这个节奏，我一直在这儿陪你{tail}'
        return {'answer': ans, 'mood': 'encourage', 'receipts': [], 'plan': None}

    # Greetings / thanks / cat interaction
    if re.search(r'^(?:你好|您好|哈喽|嗨|hi|hello|在吗|在不在|喵+|摸摸头?|早安|早上好|午安|中午好|晚上好|晚安|谢谢|感谢|辛苦了)$', lower):
        if '晚安' in text:
            ans = f'{prefix}晚安呀，今天辛苦了，好好睡一觉，明天见{tail}'
            mood = 'rest'
        elif '早安' in text or '早上好' in text:
            ans = f'{prefix}早安！新的一天慢慢开始，今天想先搞定哪件小事呀？{tail}'
            mood = 'encourage'
        elif '谢谢' in text or '感谢' in text:
            ans = f'{prefix}不客气呀，能陪着你我就很开心啦{tail}'
            mood = 'pet'
        elif '摸摸' in text or '喵' in text:
            ans = f'喵～蹭蹭你{tail} 随时喊我帮你记待办、设提醒或开番茄钟！'
            mood = 'pet'
        else:
            status_note = f'（当前任务：{task} · {state}）' if task else ''
            ans = f'{prefix}我在呢！{status_note} 可以直接跟我说设提醒、记待办、开专注，或者随便聊两句{tail}'
            mood = 'idle'
        return {'answer': ans, 'mood': mood, 'receipts': [], 'plan': None}

    # A short invited exchange. Commands and study support above still take priority.
    if casual_turn is not None and not re.search(r'[?？]|怎么|什么是|为什么|帮我|如何|请问', text):
        if re.search(r'不想说|不想聊|没什么|没啥|不聊|没事', text):
            answer = '好呀，安静待一会儿也挺好。我在这儿。'
        elif casual_turn >= 2:
            answer = '谢谢你跟我讲这些。剩下的时间，我们慢慢过。'
        elif casual_turn == 1:
            answer = '嗯，这一小段我听到了。还想说的话，慢慢来。'
        elif re.search(r'朋友|同学|家人|室友|老师', text):
            answer = '你最想记住和对方在一起的哪个瞬间？'
        elif re.search(r'好吃|奶茶|咖啡|好香|甜点', text):
            answer = '你这么一说，我都想凑过去闻一闻了。最喜欢的是哪一口？'
        elif re.search(r'散步|阳光|晚霞|风景|下雨|天气|夕阳', text):
            answer = '像是从今天截下来的一小幅画。如果给它起个名字，你会选什么？'
        else:
            answer = '我在听。这里面哪一点最值得单独讲讲？'
        return {'answer': prefix + answer, 'mood': 'care', 'receipts': [], 'plan': None}

    # Open-ended fallback: warm, honest, and actionable
    ans = (
        f'{prefix}我收到啦！不过我现在处于**轻量离线陪伴模式**，没法像大模型那样自由解答开放问题{tail}\n'
        '你可以直接用下面两种方式：\n'
        '· **离线立即用**：跟我说「30分钟后提醒我喝水」「记个待办 复习第三章」「开始专注25分钟」「今天有什么安排」或倾诉学习状态；\n'
        '· **解锁完整 AI 聊天**：点上方「模型配置」，可**免 API Key 一键接入本机 Ollama / LM Studio**，或填入自己的 API Key。'
    )
    return {'answer': ans, 'mood': 'idle', 'receipts': [], 'plan': None}
