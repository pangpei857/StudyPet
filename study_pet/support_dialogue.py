"""Small, local study scaffolds shared by invitations, cards and offline replies.

Only an explicit task or the user's own words determine the topic. A detector
can propose a conversation, never the content the user is assumed to be seeing.
"""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Scaffold:
    invite: str
    hint: str
    check: str
    refocus: str
    probe: str


_TASKS = {
    'code': Scaffold(
        '找一个能复现问题的例子',
        '只留一个会出错的输入。写下你预期的输出和实际输出，先定位第一处不同。',
        '换一个能正常运行的输入，和出错的输入只保留一处差异。是哪一处改变了结果？',
        '回到刚才的函数，先只运行一个例子，看看输出是否符合预期。',
        '哪一个最小输入会得到和预期不同的结果？'),
    'writing': Scaffold(
        '理清这一段的主张',
        '先写一句你想让读者相信的话，暂时不润色。把最能支持它的证据放在下一行。',
        '假设读者不同意这句话，哪一处证据能回应对方最强的质疑？',
        '回到上一个小标题，写一句这段要说明什么，粗稿就够了。',
        '这段最想让读者记住的那句话是什么？'),
    'experiment': Scaffold(
        '理清这次比较',
        '写出你要比较的两种条件。先圈出唯一希望它们不同的地方。',
        '如果两组结果有差异，还有哪个因素也能解释它？',
        '回到实验记录，先补一项还没写清的对照条件。',
        '你想比较哪两种条件？'),
    'slides': Scaffold(
        '提炼这一页的重点',
        '把这页的标题改写成一句结论，先只挑一张能支持这句话的图。',
        '遮住正文，只看标题和图，听众能复述出哪一句话？',
        '回到没做完的那页，先把标题换成想让听众记住的观点。',
        '听众离开时，你最想让他们记住哪一句话？'),
    'proof': Scaffold(
        '找出两行之间缺的一步',
        '把最后看懂的一行和下一行并排写出。圈出新出现的那一项，先找它用了哪个条件。',
        '暂时拿掉一个已知条件。用一个简单例子试试看，结论还能成立吗？',
        '回到最后能独立推出的一行，只写下一步可以用的一个条件。',
        '能贴出最后看懂的一行和紧接着的那一行吗？'),
    'reading': Scaffold(
        '分清结论和证据',
        '在卡住的段落里，只找一句作者的主张。再找一句最直接支持它的证据。',
        '暂时合上原文。试着补完“作者用______说明______”，哪一格最难填？',
        '回到刚才那段，只读主题句，用自己的话写下它在回答什么问题。',
        '哪一句从证据跳到了结论？可以只贴这一句。'),
    'practice': Scaffold(
        '找出题目的切入点',
        '先写出题目最终要你求什么。对照已知条件，只找一个能和目标直接联系的量。',
        '把题目换成最简单的数字。你能预判答案的范围，或者排除一个不可能的结果吗？',
        '回到这道题，先只标出题目要你求的量。',
        '题目最终要你求什么？'),
    'recall': Scaffold(
        '试一次主动回忆',
        '遮住答案，从最不确定的一项开始，试着用自己的话解释它。',
        '找一个容易混淆的概念。它们在哪一种例子里会得出不同答案？',
        '先合上笔记，回想刚才那一页的一个关键词。',
        '最容易混淆的两个词是什么？'),
    'general': Scaffold(
        '拆出最小的一步',
        '写下“我已经能做到______，下一步想做到______”。先试这两格之间最小的一个动作。',
        '用一句话把当前思路讲给没学过的人听。哪一个词最难解释清楚？',
        '回到刚才做到的位置，给自己留一行接下来能直接动手做的事。',
        '从哪一步开始，你不确定该怎么继续了？'),
}

_TOPICS = (
    ('code', r'报错|调试|代码|编程|程序|单测|编译|堆栈|异常|bug|error\b|traceback|python|javascript|debug|c\+\+'),
    ('slides', r'汇报|讲稿|演示文稿|幻灯片|答辩|ppt|slides'),
    ('writing', r'写.{0,6}(?:作|论文|报告|综述|文章|摘要|引言|结论)|撰写|写作|润色|初稿|改稿|改论文|论点|起草'),
    ('proof', r'证明|推导|推理|定理|公式|等式|不等式|矩阵|微积分|求导|几何|积分'),
    ('experiment', r'实验设计|设计实验|对照组|自变量|因变量|消融|复现实验|跑实验|数据分析|假设检验|实验条件|比较组'),
    ('reading', r'论文|文献|这段|文章|阅读|精读|读书|读懂|原文|作者|段落|摘要|这一句|论证|paper\b'),
    ('recall', r'背诵|单词|词汇|记不住|复习|背书|记忆|概念|定义'),
    ('practice', r'这题|道题|做题|刷题|习题|真题|解题|题目|题干|练习|作业|计算'),
)


def topic_for(*texts):
    for text in texts:
        for topic, pattern in _TOPICS:
            if re.search(pattern, str(text or '')[:1000], re.I):
                return topic
    return 'general'


def scaffold(*texts):
    return _TASKS[topic_for(*texts)]


def short_topic(task, limit=18):
    text = ' '.join(str(task or '').split())
    return text[:limit] + '…' if len(text) > limit else text


def card_text(method, task, detail=''):
    if method == 'listen':
        return '可以只说刚才最让你难受的一刻。先不用想办法，也可以安静待一会儿。'
    return getattr(scaffold(detail, task), method)


def draft(method, task):
    topic = short_topic(task, 60)
    prefix = f'我在做“{topic}”。' if topic else ''
    if method == 'listen':
        return '我想说说刚才的感受，先听我说，不用给建议。'
    if method == 'refocus':
        return prefix + '我想回到任务，请帮我找一个现在就能开始的动作。'
    if method == 'check':
        return prefix + '请用一个自检问题帮我发现卡在哪里，先不直接给答案。'
    return prefix + '请先问我具体卡在哪里。我想要一个提示，先不直接给答案。'


def pause_request(text):
    """Strict, standalone controls. Quoting a phrase or asking how to use it has no side effects."""
    value = re.sub(r'\s+', '', str(text or '')).strip('。！!~～')
    if re.fullmatch(r'(?:请|麻烦你)?(?:现在|这会儿)?(?:先)?(?:别|不要|不用)(?:再)?(?:打扰我|提醒我|打扰|弹提醒)(?:了|啦|哈)?', value):
        return 'snooze'
    if re.fullmatch(r'(?:谢谢[，,]?)?(?:让)?我(?:想|要|决定)?(?:先|再|正在|在)?(?:自己)?(?:想想|想一想|想一会儿?|试试|思考|推一推)(?:吧|了|看)?', value):
        return 'thinking'
    if re.fullmatch(r'(?:谢谢[，,]?)?(?:让)?我(?:想|要|决定)?(?:现在|这次|暂时)?(?:先)?自己(?:来|试试看|做做看|做一下|推一下)(?:吧|了)?', value):
        return 'thinking'
    if re.fullmatch(r'(?:谢谢[，,]?)?(?:我)?(?:现在|这次|暂时)?(?:先)?(?:不想要|不需要|不用)(?:你的|你)?(?:帮忙|帮助|帮我|提示)(?:啦|了)?', value):
        return 'thinking'
    if re.fullmatch(r'(?:刚才)?我(?:只是|现在|刚刚|刚才)?(?:正)?在(?:用手机)?(?:查资料|对照资料|查文献|看参考资料)(?:呢)?', value):
        return 'research'
    return ''


_LISTEN = re.compile(r'听我说|想(?:聊聊|聊一聊|吐槽|倾诉|说说)|只想说|(?<!不是)(?:别|不要|不用|不想听|不需要).{0,5}(?:建议|方法|办法|道理|方案|分析|提示)|陪我一会')
_DOWN = re.compile(r'(?:我|自己)(?:是不是|就是|怎么|真的|真|也)?(?:太|这么|很|个|是个|真是个)?(?:笨|蠢|废物|没用|不行)|我什么都不会|我不配')
_END = re.compile(r'^(?:好[的吧]?[，,]?)?(?:谢谢[你啦]?[，,]?)?(?:我)?(?:已经|刚刚|现在|这次)?(?:搞懂了|明白了|解决了|懂了|会了|想通了|先自己来|自己来|去试试|先不聊了|不用了)(?:[，,]?(?:谢谢[你啦]?|先这样))?[。！!~～]*$')
_SWITCH = re.compile(r'换(?:一?个|种|一种)?(?:思路|办法|方法|方式|角度|提示|问法)|没帮到|(?:这个|这招|这一步|这样)没(?:什么)?用|还是不(?:会|懂|明白)|再(?:来|给)(?:我)?(?:一?个)?提示')
_EXPLAIN = re.compile(r'完整(?:推导|答案|解答)|(?:请|帮我|可以|想听).{0,6}(?:详细讲|讲解|解释一下)|直接给出答案')
_ASK = re.compile(r'(?:一个|点|给|想要|要|来|请|思路).{0,6}(?:提示|建议|思路|办法)|帮我(?:分析|拆|想)|自检|检查理解|怎么(?:做|办|入手|开始|解)|找一个.{0,6}动作')
_STUCK = re.compile(r'卡住|卡在|不会做|(?:题|一步|这行|这个)我?不会|好难|太难|看不懂|没弄懂|没看懂|不理解|没思路|不知(?:道)?怎么|拆解|报错|traceback|\b\w+error\b|求提示|^提示$', re.I)
_STRESS = re.compile(r'焦虑|烦死|头大|崩溃|委屈|好烦|很烦|沮丧|挫败|难受|很慌|想哭|压力好大')
_DISTRACTED = re.compile(r'走神|玩手机|刷手机|摸鱼|拖延|静不下心|刷视频|分心|想回到任务|拉我回来')

def intent(text):
    if _END.search(text) or pause_request(text) or re.fullmatch(r'(?:谢谢|感谢)(?:你|啦|了)?[!！。~～]*',text):
        return 'finish'
    if '先问我具体卡在哪里' in text:
        return 'clarify'
    if _EXPLAIN.search(text) and not re.search(r'(?:不要|别|不用).{0,4}(?:讲解|完整|答案)', text):
        return 'explain'
    if _LISTEN.search(text):
        return 'listen'
    if _DOWN.search(text) and not _ASK.search(text):
        return 'listen'
    if _SWITCH.search(text):
        return 'switch'
    if '自检' in text or '检查理解' in text:
        return 'check'
    if _DISTRACTED.search(text):
        return 'refocus'
    if _ASK.search(text):
        return 'hint'
    if _DOWN.search(text) or _STRESS.search(text):
        return 'listen'
    if _STUCK.search(text):
        return 'stuck'
    return ''


def recent_questions(turns, session_id):
    """Bound local continuity. Do not resume across tasks, plans or unfinished turns."""
    result = []
    for turn in reversed(turns[-3:]):
        if (turn.get('session_id') != session_id or turn.get('purpose') != 'chat'
                or turn.get('status') != 'complete'):
            break
        text = str(turn.get('user_text') or '').strip()[:600]
        if not text or intent(text) == 'finish':
            break
        result.append(text)
    return result


def requested_method(text, selected=''):
    """An explicit choice wins over inferred difficulty until the user changes direction."""
    kind = intent(text)
    if selected == 'listen' and kind in {'', 'stuck', 'refocus'} and not _ASK.search(text):
        return 'listen'
    if not kind and selected in {'hint', 'check', 'refocus'}:
        return selected
    return kind


def support_reply(text, task='', recent=(), selected=''):
    """Return one useful step, a listening response, or no match for the general responder."""
    kind = requested_method(text, selected)
    previous = intent(recent[0]) if recent else ''
    step = scaffold(text, *recent, task)
    if kind == 'finish':
        return '不客气，你按自己的节奏来。' if text.startswith(('谢谢','感谢')) else '好，你按自己的节奏来。我先不追问了。'
    if kind == 'explain':
        return '当前离线规则只能帮你定位思路，无法核实完整解答。' + step.probe
    if not kind and (not previous or len(text) > 240 or re.fullmatch(r'谢谢[你啦]?|你好|早安|晚安|再见|帮助', text)):
        return ''
    if kind == 'listen' or (not selected and previous == 'listen' and kind in {'', 'stuck'}):
        if _DOWN.search(text):
            return '这一步没弄明白，确实容易让人怀疑自己。一次卡住说明不了你的能力。你愿意说的话，我在听。'
        if '又' in text or '反复' in text or '好几次' in text:
            return '试了好几次还不顺，听起来挺挫败的。你慢慢说，我先听着。'
        if previous == 'listen':
            return '嗯，我在听。让你最在意的是刚才哪一部分？' if len(recent) < 2 else '我听着，你可以慢慢讲，也可以先歇一会儿。'
        return '我在听。愿意的话，从刚才最让你在意的那一刻说起就好。'
    if kind in {'hint', 'stuck'}:
        for error, hint in _ERROR_HINTS.items():
            if error in text.casefold():
                return hint
    if kind == 'switch':
        if previous in {'check', 'switch'}:
            return step.refocus if previous == 'switch' else step.hint
        return step.check
    if kind == 'check':
        return step.check
    if kind == 'refocus':
        return step.refocus
    if kind == 'clarify':
        return step.probe
    if kind == 'hint' or '给个提示' in text:
        return step.hint
    if kind == 'stuck' or previous in {'hint', 'clarify', 'stuck', 'check', 'switch', 'refocus'}:
        if kind == 'stuck' and step is _TASKS['general']:
            return '可以只说一个点。' + step.probe
        if kind == 'stuck' and previous == 'stuck' and scaffold(*recent, task) == step:
            return step.check
        if previous == 'hint':
            return step.probe
        if step is not _TASKS['general'] or previous:
            return step.hint
    return ''


_ERROR_HINTS = {
    'indexerror': '先在报错那一行对照下标和序列长度。长度为 n 时，最后一个非负下标是 n−1。看一下循环最后一次取到了几。',
    'keyerror': '先对照报错里缺失的键与字典实际的键，留意数字 1 和字符串 “1” 的区别。',
    'typeerror': '先看报错中提到的实际类型，在出错前一行核对这个值的类型和你预期的类型。',
    'nameerror': '先定位报错里未定义的名字，检查执行到这里之前，在哪个作用域为它赋了值。',
}


def model_guidance(text, selected=''):
    """Fixed instructions only. No extra sensor data or previous messages."""
    method = requested_method(text, selected)
    return (
        '学习支持遵循用户本条明确意愿，允许改口或退出。承认感受，独立核对事实。'
        '不要附和自我贬低或未经证实的结论，不声称看见题目、屏幕或识别出情绪。'
        '有材料就围绕具体步骤，缺必要信息只追问一处。明确要求完整解答时按要求解释。'
        '未经工具确认不能声称已执行。' +
        {'listen': '这一轮先倾听和复述感受，不布置任务，不推送计时或行动按钮。',
         'finish': '简短收尾，不追问、不派任务。',
         'refocus': '给一个能马上回到原任务的具体动作，允许对方自行继续。',
         'clarify': '这轮只问一个关于卡点的简短问题。收到细节后再给针对性提示。',
         'hint': '先给一个最小提示，留出自己尝试的空间。',
         'check': '让学习者用自己的话解释一个关键点，只问一个自检问题。',
         'switch': '换一种表示或选一个小例子，避免重复上一种解释。',
         'stuck': '先辨认最后理解的一步，给一个切入口或只问一个澄清问题。'}.get(method, '')
    )
