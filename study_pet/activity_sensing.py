"""Opt-in local foreground-category and input-idle sensing.

Only coarse categories, session-ephemeral salted window tokens, and idle seconds
are retained in bounded memory. Raw window titles, process paths, keystrokes,
and screen pixels are never stored or persisted.
"""
from collections import deque
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import re
import sys
import time

_SESSION_SALT = os.urandom(8)

STUDY_PROCESSES = frozenset({
    'code.exe', 'cursor.exe', 'windsurf.exe', 'pycharm64.exe', 'pycharm.exe',
    'idea64.exe', 'clion64.exe', 'goland64.exe', 'webstorm64.exe', 'rider64.exe',
    'devenv.exe', 'rstudio.exe', 'matlab.exe', 'octave-gui.exe',
    'obsidian.exe', 'notion.exe', 'typora.exe', 'logseq.exe', 'onenote.exe',
    'winword.exe', 'excel.exe', 'powerpnt.exe', 'wps.exe', 'wpp.exe', 'et.exe',
    'sumatrapdf.exe', 'acrord32.exe', 'acrobat.exe', 'foxitpdfreader.exe',
    'foxitreader.exe', 'cajvieweru.exe', 'cajviewer.exe', 'zotero.exe',
    'mendeley.exe', 'anki.exe', 'texstudio.exe', 'texworks.exe',
    'windowsterminal.exe', 'wt.exe', 'powershell.exe', 'pwsh.exe', 'cmd.exe',
    'mintty.exe', 'python.exe', 'pythonw.exe',
})

ENTERTAINMENT_PROCESSES = frozenset({
    'wechat.exe', 'weixin.exe', 'qq.exe', 'tim.exe', 'telegram.exe', 'discord.exe',
    'steam.exe', 'steamwebhelper.exe', 'epicgameslauncher.exe', 'wegame.exe',
    'riotclientservices.exe', 'leagueclient.exe', 'genshinimpact.exe',
    'yuanshen.exe', 'starrail.exe', 'valorant.exe', 'cs2.exe', 'dota2.exe',
    'douyin.exe', 'kuaishou.exe', 'potplayer64.exe', 'potplayermini64.exe',
    'vlc.exe', 'cloudmusic.exe', 'qqmusic.exe', 'kugou.exe', 'kuwomusic.exe',
    'spotify.exe',
})

BROWSER_PROCESSES = frozenset({
    'msedge.exe', 'chrome.exe', 'firefox.exe', 'brave.exe', 'opera.exe',
    'arc.exe', 'vivaldi.exe', 'qqbrowser.exe', '360chrome.exe', '360se.exe',
    'sogouexplorer.exe',
})

STUDY_KEYWORDS = (
    'leetcode', '力扣', '牛客', '洛谷', 'codeforces', 'atcoder', 'kaggle',
    'github', 'gitlab', 'stackoverflow', 'stack overflow', 'arxiv', 'scholar',
    'ieee', 'acm', 'springer', 'elsevier', '知网', 'cnki', '万方',
    'jupyter', 'colab', 'documentation', 'docs', 'api reference', 'manual',
    'tutorial', 'lecture', 'course', 'mooc', 'coursera', 'edx', '雨课堂',
    '学习通', '中国大学mooc', '学堂在线', '公开课', '网课', '教程', '课程',
    '讲义', '课件', '章节', '习题', '练习', '作业', '实验', '论文', '文献',
    '推导', '证明', '定理', '公式', '概率', '随机过程', '线性代数', '微积分',
    '算法', '数据结构', '机器学习', '深度学习', '神经网络', '大模型', 'python',
    'pytorch', 'tensorflow', 'numpy', 'pandas', '.py', '.ipynb', '.md', '.pdf',
    '.tex', '.cpp', '.java', 'deepseek', 'chatgpt', 'claude',
)

ENTERTAINMENT_KEYWORDS = (
    'bilibili', '哔哩哔哩', '抖音', 'douyin', '快手', '小红书', 'xiaohongshu',
    '微博', 'weibo', '贴吧', '虎扑', 'nga', '豆瓣', '知乎 - 有问题', '热榜',
    '热门视频', '番剧', '影视', '直播', '斗鱼', '虎牙', 'twitch', 'youtube',
    'netflix', '爱奇艺', '腾讯视频', '优酷', '芒果tv', '淘宝', '天猫', '京东',
    '拼多多', '闲鱼', 'steam', '游戏', '娱乐', '搞笑', '八卦', '微信',
)


@dataclass(frozen=True)
class ActivitySample:
    """Privacy-preserving snapshot of local desktop state."""
    timestamp: float
    category: str = 'unknown'  # 'study' | 'entertainment' | 'companion' | 'neutral' | 'unknown'
    window_token: str = ''
    idle_seconds: float = 0.0
    in_meeting: bool = False


@dataclass(frozen=True)
class ActivitySummary:
    timestamp: float
    category: str = 'unknown'
    idle_seconds: float = 0.0
    entertainment_seconds: float = 0.0
    study_stagnation_seconds: float = 0.0
    switch_count_60s: int = 0
    ping_pong_count_60s: int = 0
    actively_typing: bool = False
    input_paused: bool = True
    in_meeting: bool = False
    deep_thinking: bool = False
    natural_breakpoint: bool = False
    breakpoint_kind: str = ''
    typing_burst_seconds: float = 0.0
    pause_survival: float = 1.


class PauseRhythm:
    """Recent uninterrupted pauses following a burst, held for one round.

    Estimate whether a gap that already lasted t seconds will last another
    three. A gap is only added on renewed input. Four prior examples preserve
    the initial policy given little data. A long pause is not evidence of need.
    """
    def __init__(self):
        self._durations = deque(maxlen=24)
        self._gap = 0
        self._censored = False

    def censor(self):
        # A response to an assistant prompt is not a natural end of a pause.
        self._censored = True

    def observe(self, idle, *, burst, eligible, resumed):
        if not eligible:
            self.censor()
            return 1.
        if resumed:
            if self._gap and not self._censored:
                self._durations.append(self._gap)
            self._gap = 0
            self._censored = False
            return 1.
        if burst < 12 or self._censored or not 3 <= idle <= 15:
            if idle > 15 and self._gap:
                self._gap = 18  # ceiling for the 15 s + 3 s observation window
            return 1.
        self._gap = int(idle)
        at_risk = [d for d in self._durations if d >= self._gap]
        return (4 + sum(d >= self._gap + 3 for d in at_risk)) / (4 + len(at_risk))


def meeting_window(process_name, title=''):
    name = Path(process_name).stem.casefold()
    if name in {'wemeetapp', 'zoom', 'teams', 'ms-teams'}:
        return True
    return name in {'feishu', 'lark', 'dingtalk', 'wechat', 'weixin', 'qq', 'tim'} and any(
        token in title.casefold() for token in ('会议', '通话', '语音聊天', '视频聊天', 'meeting',
                                                'voice call', 'video call', 'in a call'))


def microphone_in_use(probe=None):
    """Read Windows privacy indicators only. Never open a capture device."""
    try:
        if probe is not None:
            return bool(probe())
        import winreg
        root = r'Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone'
        own = str(Path(sys.executable).resolve()).replace('\\', '#').casefold()
        for suffix in ('', r'\NonPackaged'):
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, root + suffix) as parent:
                for i in range(winreg.QueryInfoKey(parent)[0]):
                    name = winreg.EnumKey(parent, i)
                    if name.casefold() == own or name == 'NonPackaged':
                        continue
                    try:
                        with winreg.OpenKey(parent, name) as app:
                            if (winreg.QueryValueEx(app, 'LastUsedTimeStart')[0] > 0
                                    and winreg.QueryValueEx(app, 'LastUsedTimeStop')[0] == 0):
                                return True
                    except OSError:
                        continue
    except Exception:
        pass
    return False


def _salted_token(process_name: str, title: str, hwnd: int = 0) -> str:
    normalized = f'{process_name.strip().lower()}|{hwnd}|{title.strip()[:120]}'
    digest = hashlib.blake2b(normalized.encode('utf-8', errors='ignore'),
                             key=_SESSION_SALT, digest_size=6)
    return digest.hexdigest()


def classify_window(process_name: str, title: str = '', *,
                    is_self: bool = False,
                    goal: str = '',
                    allow_rules: tuple[str, ...] = (),
                    distraction_rules: tuple[str, ...] = (),
                    extra_study: tuple[str, ...] = (),
                    extra_entertainment: tuple[str, ...] = ()) -> str:
    """Classify a foreground window into a coarse study-relevance bucket."""
    if is_self:
        return 'companion'
    proc = Path(process_name.strip()).name.lower() if process_name else ''
    text = (title or '').strip().lower()
    if not proc and not text:
        return 'unknown'

    # Explicit user rules take precedence. A rule may name an executable or a
    # distinctive title fragment; empty and one-character fragments are ignored.
    window = f'{proc} {text}'
    def matches(rules):
        return any(rule.strip().lower() in window for rule in rules
                   if len(rule.strip()) >= 2)
    if matches(allow_rules):
        return 'study'
    if matches(distraction_rules):
        return 'entertainment'

    # Only a clear overlap with the current task can promote an otherwise
    # distracting window. Generic words such as "study" are too broad.
    goal_terms = [term for term in re.findall(r'[a-zA-Z0-9]{4,}|[\u4e00-\u9fff]{2,}', goal.lower())
                  if term not in {'study', 'learn', 'work', '学习', '任务', '作业'}]
    chinese_goal = ''.join(re.findall(r'[\u4e00-\u9fff]+', goal.lower()))
    chinese_overlap = any(chinese_goal[i:i+3] in text
                          for i in range(max(0, len(chinese_goal)-2))
                          if chinese_goal[i:i+3] not in {'正在学', '学习中', '完成作', '成作业'})
    if any(term in text for term in goal_terms) or chinese_overlap:
        return 'study'

    study_words = STUDY_KEYWORDS + tuple(w.lower() for w in extra_study if w)
    ent_words = ENTERTAINMENT_KEYWORDS + tuple(w.lower() for w in extra_entertainment if w)

    has_study_kw = any(word in text for word in study_words)
    has_ent_kw = any(word in text for word in ent_words)

    # Study courses/tutorials hosted on video platforms (e.g. Bilibili/YouTube)
    # should be treated as study rather than entertainment when study terms appear.
    if proc in STUDY_PROCESSES:
        return 'study'
    if proc in BROWSER_PROCESSES:
        if has_study_kw:
            return 'study'
        if has_ent_kw:
            return 'entertainment'
        return 'neutral'
    if proc in ENTERTAINMENT_PROCESSES:
        if has_study_kw and not any(p in proc for p in ('steam', 'genshin', 'yuanshen', 'starrail', 'valorant', 'league')):
            return 'study'
        return 'entertainment'
    if has_study_kw:
        return 'study'
    if has_ent_kw:
        return 'entertainment'
    return 'neutral'


_WIN32_APIS = None


def _get_win32_apis():
    global _WIN32_APIS
    if _WIN32_APIS is not None:
        return _WIN32_APIS
    import ctypes
    from ctypes import wintypes

    class LASTINPUTINFO(ctypes.Structure):
        _fields_ = [('cbSize', wintypes.UINT), ('dwTime', wintypes.DWORD)]

    user32 = ctypes.WinDLL('user32')
    kernel32 = ctypes.WinDLL('kernel32')

    user32.GetLastInputInfo.argtypes = [ctypes.POINTER(LASTINPUTINFO)]
    user32.GetLastInputInfo.restype = wintypes.BOOL
    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int

    kernel32.GetTickCount.argtypes = []
    kernel32.GetTickCount.restype = wintypes.DWORD
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    _WIN32_APIS = (ctypes, wintypes, LASTINPUTINFO, user32, kernel32)
    return _WIN32_APIS


def probe_desktop_activity(now: float | None = None, *, own_pid: int | None = None,
                           goal: str = '', allow_rules: tuple[str, ...] = (),
                           distraction_rules: tuple[str, ...] = (), microphone_probe=None) -> ActivitySample:
    """Sample Windows foreground window category and user input idle seconds."""
    stamp = time.monotonic() if now is None else float(now)
    busy = microphone_in_use(microphone_probe)
    if sys.platform != 'win32':
        return ActivitySample(stamp, 'unknown', '', 0.0, busy)
    try:
        ctypes, wintypes, LASTINPUTINFO, user32, kernel32 = _get_win32_apis()

        lii = LASTINPUTINFO()
        lii.cbSize = ctypes.sizeof(LASTINPUTINFO)
        idle_seconds = 0.0
        if user32.GetLastInputInfo(ctypes.byref(lii)):
            tick = kernel32.GetTickCount() & 0xFFFFFFFF
            elapsed_ms = (tick - lii.dwTime) & 0xFFFFFFFF
            idle_seconds = max(0.0, elapsed_ms / 1000.0)

        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ActivitySample(stamp, 'unknown', '', idle_seconds, busy)

        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        current_pid = os.getpid() if own_pid is None else own_pid
        if pid.value and pid.value == current_pid:
            return ActivitySample(stamp, 'companion', 'self', idle_seconds, busy)

        proc_name = ''
        if pid.value:
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
            if handle:
                try:
                    buf_len = wintypes.DWORD(512)
                    buf = ctypes.create_unicode_buffer(512)
                    if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(buf_len)):
                        proc_name = Path(buf.value).name.lower()
                finally:
                    kernel32.CloseHandle(handle)

        length = user32.GetWindowTextLengthW(hwnd)
        title = ''
        if length > 0:
            cap = min(256, length + 1)
            tbuf = ctypes.create_unicode_buffer(cap)
            if user32.GetWindowTextW(hwnd, tbuf, cap) > 0:
                title = tbuf.value

        category = classify_window(proc_name, title, goal=goal,
                                   allow_rules=allow_rules,
                                   distraction_rules=distraction_rules)
        token = _salted_token(proc_name, title, int(hwnd))
        return ActivitySample(stamp, category, token, idle_seconds, busy or meeting_window(proc_name, title))
    except Exception:
        return ActivitySample(stamp, 'unknown', '', 0.0, busy)


class DesktopActivityTracker:
    """Integrate bounded foreground samples without bridging sleep or pause gaps."""
    MAX_GAP_SECONDS = 5.0
    WINDOW_SECONDS = 60.0
    IDLE_STAGNATION_THRESHOLD = 8.0

    def __init__(self):
        self.reset()

    def reset(self):
        self.rhythm = PauseRhythm()
        self._burst_start = None
        self._burst_seconds = 0.
        self._last_entertainment = -math.inf
        self._last_time: float | None = None
        self._entertainment_seconds = 0.0
        self._non_ent_grace = 0.0
        self._stagnation_seconds = 0.0
        self._stagnation_token = ''
        self._transitions: deque[tuple[float, str, str]] = deque(maxlen=64)
        self._visited: deque[tuple[float, str, str]] = deque(maxlen=65)
        self._last_external_token = ''
        self._last_external_cat = 'unknown'
        self.latest = ActivitySummary(0.0)

    def update(self, sample: ActivitySample) -> ActivitySummary:
        now = sample.timestamp
        if not math.isfinite(now):
            self.reset()
            return self.latest
        prev = self._last_time
        if prev is not None and (now < prev or now - prev > self.MAX_GAP_SECONDS):
            self.reset()
            prev = None
        if prev is not None and now == prev:
            return self.latest

        dt = 0.0 if prev is None else now - prev
        self._last_time = now
        cat = sample.category
        idle = max(0.0, float(sample.idle_seconds)) if math.isfinite(sample.idle_seconds) else 0.0

        # Track foreground window transitions excluding the companion itself.
        switched = bool(self._last_external_token and sample.window_token != self._last_external_token)
        if cat not in {'companion', 'unknown'} and sample.window_token:
            if not self._last_external_token:
                self._visited.append((now, sample.window_token, cat))
            elif sample.window_token != self._last_external_token:
                self._transitions.append((now, sample.window_token, cat))
                self._visited.append((now, sample.window_token, cat))
            self._last_external_token = sample.window_token
            self._last_external_cat = cat

        while self._transitions and now - self._transitions[0][0] > self.WINDOW_SECONDS:
            self._transitions.popleft()
        while len(self._visited) > 1 and now - self._visited[0][0] > self.WINDOW_SECONDS:
            self._visited.popleft()

        # Entertainment dwell with brief tolerance for transient popups.
        if cat == 'entertainment':
            self._entertainment_seconds += dt
            self._non_ent_grace = 0.0
        elif cat == 'companion':
            # Interacting with the pet neither adds entertainment time nor erases it immediately.
            pass
        else:
            self._non_ent_grace += dt
            if self._non_ent_grace >= 2.5:
                self._entertainment_seconds = 0.0

        # Study stagnation: user stays on the same study/neutral window with sustained input idle.
        if cat == 'study':
            if sample.window_token and sample.window_token != self._stagnation_token:
                self._stagnation_token = sample.window_token
                # Switching windows resets single-page stagnation (ping-pong is counted separately).
                self._stagnation_seconds = max(0.0, self._stagnation_seconds - 6.0)
            if idle >= self.IDLE_STAGNATION_THRESHOLD:
                self._stagnation_seconds += dt
            elif idle < 2.0:
                # Active typing or mouse work clears stagnation rapidly.
                self._stagnation_seconds = max(0.0, self._stagnation_seconds - dt * 4.0)
        elif cat == 'entertainment':
            self._stagnation_seconds = 0.0
            self._stagnation_token = ''
        elif cat in {'unknown', 'neutral'}:
            self._stagnation_seconds = max(0.0, self._stagnation_seconds - dt)

        switch_count = len(self._transitions)
        ping_pong = self._count_ping_pong()
        actively_typing = (
            cat in {'study', 'neutral'}
            and idle < 2.5
            and switch_count < 6
        )
        if cat == 'entertainment':
            self._last_entertainment = now
        if actively_typing:
            if self._burst_start is None:
                self._burst_start = now
            self._burst_seconds = max(0., now - idle - self._burst_start)
        else:
            self._burst_start = None
            if idle > 15 or cat not in {'study', 'neutral'}:
                self._burst_seconds = 0.
        breakpoint = ''
        if self._burst_seconds >= 12 and 4 <= idle <= 15:
            breakpoint = 'typing_pause'
        elif (not actively_typing and 0 < switch_count < 5 and ping_pong < 3
              and 2 <= now - self._transitions[-1][0] <= 10 and cat not in {'unknown', 'companion'}):
            breakpoint = 'window_switch'
        input_paused = idle >= 3.0 or cat == 'companion'
        survival = self.rhythm.observe(idle, burst=self._burst_seconds,
            eligible=cat in {'study', 'neutral'} and not sample.in_meeting and
                     not switched and ping_pong < 3 and dt <= 2.,
            resumed=idle < 2.5)

        self.latest = ActivitySummary(
            timestamp=now,
            category=cat,
            idle_seconds=round(idle, 2),
            entertainment_seconds=round(self._entertainment_seconds, 2),
            study_stagnation_seconds=round(self._stagnation_seconds, 2),
            switch_count_60s=switch_count,
            ping_pong_count_60s=ping_pong,
            actively_typing=actively_typing,
            input_paused=input_paused,
            in_meeting=sample.in_meeting,
            deep_thinking=(cat == 'study' and idle >= 8 and switch_count <= 1
                           and not ping_pong and now - self._last_entertainment > 60),
            natural_breakpoint=bool(breakpoint),
            breakpoint_kind=breakpoint,
            typing_burst_seconds=round(self._burst_seconds, 2),
            pause_survival=survival,
        )
        return self.latest

    def _count_ping_pong(self) -> int:
        """Count A -> B -> A alternations across non-entertainment windows."""
        tokens = [token for _, token, cat in self._visited if cat != 'entertainment']
        alternations = 0
        for index in range(2, len(tokens)):
            if tokens[index] == tokens[index - 2] and tokens[index] != tokens[index - 1]:
                alternations += 1
        return alternations
