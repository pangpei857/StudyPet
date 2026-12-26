"""Controls for local sensing, delivery and explicitly enabled memory."""

from datetime import timezone, timedelta

from PySide6.QtCore import Qt, Signal, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFormLayout, QFrame, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QSpinBox, QScrollArea, QVBoxLayout, QWidget)

from .persona_profile import ROLE_PRESETS
from .care_strategy import MODE_LABELS
from .support_policy import MOMENTS, STRATEGIES, TIMING_RATINGS
from .history import KIND_LABELS, RESPONSE_LABELS


class CompanionSettings(QDialog):
    directory_requested = Signal()
    directory_reset = Signal()
    research_changed = Signal(bool)
    export_requested = Signal()
    clear_requested = Signal()
    delivery_changed = Signal(str, str)
    memory_stopped = Signal()
    role_changed = Signal(str)
    privacy_changed = Signal(str)
    ollama_requested = Signal()
    mode_changed = Signal(str)
    cue_changed = Signal(str, bool)
    audio_changed = Signal(bool)
    activity_changed = Signal(bool)
    activity_rules_changed = Signal(str, str)
    reading_changed = Signal(bool)
    audio_focus_only_changed = Signal(bool)
    sigh_sensitivity_changed = Signal(str)
    personal_sigh_requested = Signal()
    personal_sigh_record_requested = Signal()
    personal_sigh_clear_requested = Signal()
    personal_sigh_recorded = Signal(object, str)
    recording_progress = Signal(str)
    microphone_changed = Signal(str)

    def __init__(self, memory, *, mode, audio, reading, learning_mode, activity=False,
                 activity_allow='', activity_distraction='',
                 audio_focus_only=True,sigh_sensitivity='balanced',parent=None):
        super().__init__(parent)
        self.memory = memory
        self.learning_mode = learning_mode
        self.setObjectName('panel')
        self.setWindowTitle('猫咪 · 陪伴设置')
        self.resize(580, 680)
        self.setMinimumSize(460, 480)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 16, 18, 14)
        outer.setSpacing(12)

        header = QLabel('陪伴设置')
        header.setObjectName('title')
        outer.addWidget(header)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        body.setObjectName('panel')
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 6, 4)
        layout.setSpacing(12)

        # Card 1: Companion Mode & Reading
        mode_card = QFrame()
        mode_card.setObjectName('card')
        mode_box = QVBoxLayout(mode_card)
        mode_box.setContentsMargins(16, 14, 16, 14)
        mode_box.setSpacing(8)
        mode_title = QLabel('陪伴风格与朗读')
        mode_title.setObjectName('sectionTitle')
        mode_box.addWidget(mode_title)
        form = QFormLayout()
        form.setContentsMargins(0, 2, 0, 0)
        form.setSpacing(8)
        self.role = QComboBox()
        for key, (label, *_) in ROLE_PRESETS.items():
            self.role.addItem(label, key)
        self.role.activated.connect(lambda _:self.role_changed.emit(self.role.currentData()))
        form.addRow('一键角色', self.role)
        self.mode = QComboBox()
        for key, label in MODE_LABELS.items():
            self.mode.addItem(label, key)
        self.mode.setCurrentIndex(max(0, self.mode.findData(mode)))
        form.addRow('陪伴模式', self.mode)
        mode_box.addLayout(form)
        guide = QLabel('安静陪伴仅保留小动作。效率管家在打字时略过普通提醒，其他角色会等空隙。可在长期记忆中单独调整语气。')
        guide.setObjectName('muted')
        guide.setWordWrap(True)
        mode_box.addWidget(guide)
        self.timing_note = QLabel()
        self.timing_note.setObjectName('statusBox')
        self.timing_note.setWordWrap(True)
        mode_box.addWidget(self.timing_note)
        self.timing_note.hide()
        self.reading = QCheckBox('朗读主动关怀')
        self.reading.setChecked(reading)
        mode_box.addWidget(self.reading)
        water = QHBoxLayout()
        self.hydrate = QCheckBox('温和喝水提醒')
        self.hydrate_minutes = QSpinBox()
        self.hydrate_minutes.setRange(5, 180)
        self.hydrate_minutes.setValue(45)
        self.hydrate_minutes.setSuffix(' 分钟')
        water.addWidget(self.hydrate)
        water.addWidget(self.hydrate_minutes)
        mode_box.addLayout(water)
        layout.addWidget(mode_card)
        privacy = QFrame()
        privacy.setObjectName('card')
        models = QVBoxLayout(privacy)
        models.addWidget(QLabel('模型与隐私'))
        self.privacy = QComboBox()
        self.privacy.addItem('纯本地规则 · 不调用语言模型','rules')
        self.privacy.addItem('本地 Ollama · 127.0.0.1:11434','ollama')
        self.privacy.addItem('云端 DeepSeek · 需 API Key','deepseek')
        self.privacy.activated.connect(lambda _:self.privacy_changed.emit(self.privacy.currentData()))
        models.addWidget(self.privacy)
        self.privacy_hint = QLabel()
        self.privacy_hint.setWordWrap(True)
        models.addWidget(self.privacy_hint)
        self.ollama_test = QPushButton('切换到本地 Ollama 并测试连接')
        self.ollama_test.clicked.connect(self.ollama_requested)
        models.addWidget(self.ollama_test)
        layout.addWidget(privacy)
        layout.addWidget(QLabel('本地 Markdown 总结目录'))
        self.summary_path = QLabel()
        self.summary_path.setWordWrap(True)
        self.summary_path.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.summary_path)
        paths = QHBoxLayout()
        for text, signal in [('选择目录', self.directory_requested), ('使用默认目录', self.directory_reset)]:
            button = QPushButton(text)
            button.clicked.connect(signal)
            paths.addWidget(button)
        layout.addLayout(paths)

        # Card 2: Local Sigh Detection & Personal Samples
        audio_card = QFrame()
        audio_card.setObjectName('card')
        audio_box = QVBoxLayout(audio_card)
        audio_box.setContentsMargins(16, 14, 16, 14)
        audio_box.setSpacing(9)
        audio_title = QLabel('本地声音线索与个人样本')
        audio_title.setObjectName('sectionTitle')
        audio_box.addWidget(audio_title)
        self.audio = QCheckBox('开启本地麦克风声音检测')
        self.audio.setChecked(audio)
        self.audio.setToolTip('本地分析；原始音频只在内存短暂保留，不保存、不上传。')
        self.audio_focus_only = QCheckBox('仅在专注计时中检测声音')
        self.audio_focus_only.setChecked(audio_focus_only)
        audio_box.addWidget(self.audio)
        audio_box.addWidget(self.audio_focus_only)
        self.audio_cues = {}
        for key, title in [('audio_sigh_enabled', '叹气'), ('audio_sneeze_cough_enabled', '喷嚏与连续咳嗽'),
                           ('audio_laughter_enabled', '笑声（仅作上下文，不主动提醒）')]:
            check = QCheckBox(title)
            check.setChecked(True)
            check.toggled.connect(lambda value, k=key: self.cue_changed.emit(k, value))
            self.audio_cues[key] = check
            setattr(self, key, check)
            audio_box.addWidget(check)
        self.sigh_sensitivity = QComboBox()
        for key, label in [('conservative', '保守'), ('balanced', '均衡'), ('sensitive', '灵敏')]:
            self.sigh_sensitivity.addItem(label, key)
        self.sigh_sensitivity.setCurrentIndex(max(0, self.sigh_sensitivity.findData(sigh_sensitivity)))
        self.microphone_choice = QComboBox()
        sensitivity_row = QFormLayout()
        sensitivity_row.setContentsMargins(0, 2, 0, 2)
        sensitivity_row.setSpacing(8)
        sensitivity_row.addRow('检测灵敏度', self.sigh_sensitivity)
        sensitivity_row.addRow('录制与检测麦克风', self.microphone_choice)
        audio_box.addLayout(sensitivity_row)

        self.personal_sigh_record_button = QPushButton('录制我的叹气（4 秒）')
        self.personal_sigh_record_button.setObjectName('primary')
        self.personal_sigh_record_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.personal_sigh_button = QPushButton('导入 WAV 样本')
        self.personal_sigh_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.personal_sigh_clear_button = QPushButton('清除样本')
        self.personal_sigh_clear_button.setCursor(Qt.CursorShape.PointingHandCursor)
        sample_row = QHBoxLayout()
        sample_row.setSpacing(8)
        sample_row.addWidget(self.personal_sigh_record_button, 2)
        sample_row.addWidget(self.personal_sigh_button, 1)
        sample_row.addWidget(self.personal_sigh_clear_button, 1)
        audio_box.addLayout(sample_row)

        inputs = QPushButton('打开 Windows 声音输入设置（聊天听写使用系统默认）')
        inputs.setObjectName('textButton')
        inputs.setCursor(Qt.CursorShape.PointingHandCursor)
        inputs.clicked.connect(lambda: QDesktopServices.openUrl(QUrl('ms-settings:sound')))
        audio_box.addWidget(inputs, 0, Qt.AlignmentFlag.AlignLeft)

        self.personal_sigh_status = QLabel('')
        self.personal_sigh_status.setObjectName('statusBox')
        self.personal_sigh_status.setWordWrap(True)
        self.audio_status = QLabel('')
        self.audio_status.setObjectName('muted')
        self.audio_status.setWordWrap(True)
        self.recording_progress.connect(self.personal_sigh_status.setText)
        self.microphone_choice.currentIndexChanged.connect(
            lambda _: self.microphone_changed.emit(self.microphone_choice.currentData() or ''))
        audio_box.addWidget(self.personal_sigh_status)
        audio_box.addWidget(self.audio_status)
        layout.addWidget(audio_card)

        # Card 3: Desktop Activity Sensing
        activity_card = QFrame()
        activity_card.setObjectName('card')
        activity_box = QVBoxLayout(activity_card)
        activity_box.setContentsMargins(16, 14, 16, 14)
        activity_box.setSpacing(8)
        activity_title = QLabel('桌面窗口与键鼠感知')
        activity_title.setObjectName('sectionTitle')
        activity_box.addWidget(activity_title)
        self.activity = QCheckBox('学习中感知前台窗口类别与键鼠停顿（辅助困惑/分心判断）')
        self.activity.setChecked(activity)
        self.activity.setToolTip('仅在本机内存中归类学习/休闲窗口与空闲秒数；不记录按键内容、不保存窗口标题。')
        activity_box.addWidget(self.activity)
        self.activity_allow = QLineEdit(activity_allow)
        self.activity_allow.setPlaceholderText('例如：code.exe, 中国大学MOOC')
        self.activity_distraction = QLineEdit(activity_distraction)
        self.activity_distraction.setPlaceholderText('例如：steam.exe, 游戏直播')
        rules_form = QFormLayout()
        rules_form.setContentsMargins(0, 2, 0, 2)
        rules_form.setSpacing(8)
        rules_form.addRow('学习相关', self.activity_allow)
        rules_form.addRow('明确分心', self.activity_distraction)
        activity_box.addLayout(rules_form)
        rules_hint = QLabel('按当前学习任务与窗口标题判断；多个应用名或标题片段用逗号分隔。允许规则优先；无法判断时不因窗口类别提醒。')
        rules_hint.setObjectName('muted')
        rules_hint.setWordWrap(True)
        activity_box.addWidget(rules_hint)
        self.activity_status = QLabel('')
        self.activity_status.setObjectName('muted')
        self.activity_status.setWordWrap(True)
        activity_box.addWidget(self.activity_status)
        layout.addWidget(activity_card)

        # Card 4: Feedback Memory
        mem_card = QFrame()
        mem_card.setObjectName('card')
        mem_box = QVBoxLayout(mem_card)
        mem_box.setContentsMargins(16, 14, 16, 14)
        mem_box.setSpacing(8)
        mem_title = QLabel('陪伴反馈记忆')
        mem_title.setObjectName('sectionTitle')
        mem_box.addWidget(mem_title)
        self.remember = QCheckBox('在本机记住我的陪伴反馈')
        mem_box.addWidget(self.remember)
        note = QLabel('轮末可选填最近一次提醒来得早还是晚，下次在相似情境调整等待。“有用”和“没帮上”会影响先给哪种提示。'
                      '未回应只在一小时内减少打扰。关闭后暂停记录和使用，已有反馈可在此查看或清除。')
        note.setObjectName('muted')
        note.setWordWrap(True)
        mem_box.addWidget(note)
        self.preferences = QLabel('')
        self.preferences.setObjectName('statusBox')
        self.preferences.setWordWrap(True)
        mem_box.addWidget(self.preferences)
        self.records = QPlainTextEdit()
        self.records.setReadOnly(True)
        self.records.setMinimumHeight(96)
        self.records.setMaximumHeight(140)
        mem_box.addWidget(self.records)
        self.delivery_kind = QComboBox()
        for kind, label in KIND_LABELS.items():
            self.delivery_kind.addItem(label, kind)
        row = QHBoxLayout()
        row.addWidget(self.delivery_kind)
        for key, label in [('bubble', '恢复气泡'), ('ambient_only', '仅动作'), ('off', '关闭此类')]:
            action = QPushButton(label)
            action.clicked.connect(lambda _, tier=key: self.delivery_changed.emit(self.delivery_kind.currentData(), tier))
            row.addWidget(action)
        mem_box.addLayout(row)
        mem_box.addWidget(QLabel('恢复气泡会重置当前学习方式下此类反馈偏好。'))
        layout.addWidget(mem_card)
        self.research = QCheckBox('本地保存脱敏科研日志（默认关闭，不自动上传）')
        self.research.toggled.connect(self.research_changed)
        layout.addWidget(self.research)
        actions_log = QHBoxLayout()
        for label, signal in [('导出科研日志', self.export_requested), ('清空科研日志', self.clear_requested)]:
            button = QPushButton(label)
            button.clicked.connect(signal)
            actions_log.addWidget(button)
        layout.addLayout(actions_log)
        layout.addStretch()

        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        clear = QPushButton('清除陪伴记忆')
        refresh = QPushButton('刷新')
        close = QPushButton('完成')
        close.setObjectName('primary')
        close.setMinimumWidth(88)
        for button in (clear, refresh, close):
            button.setCursor(Qt.CursorShape.PointingHandCursor)
        actions.addWidget(clear)
        actions.addWidget(refresh)
        actions.addStretch()
        actions.addWidget(close)
        outer.addLayout(actions)
        self.mode.currentIndexChanged.connect(lambda _: self.mode_changed.emit(self.mode.currentData()))
        self.audio.toggled.connect(self.audio_changed)
        self.audio_focus_only.toggled.connect(self.audio_focus_only_changed)
        self.sigh_sensitivity.currentIndexChanged.connect(
            lambda _:self.sigh_sensitivity_changed.emit(self.sigh_sensitivity.currentData()))
        self.personal_sigh_button.clicked.connect(self.personal_sigh_requested)
        self.personal_sigh_record_button.clicked.connect(self.personal_sigh_record_requested)
        self.personal_sigh_clear_button.clicked.connect(self.personal_sigh_clear_requested)
        self.activity.toggled.connect(self.activity_changed)
        self.activity_allow.editingFinished.connect(self.emit_activity_rules)
        self.activity_distraction.editingFinished.connect(self.emit_activity_rules)
        self.reading.toggled.connect(self.reading_changed)
        self.remember.toggled.connect(self.set_memory_enabled)
        clear.clicked.connect(self.clear_memory)
        refresh.clicked.connect(self.refresh_memory)
        close.clicked.connect(self.hide)
        self.refresh_memory()

    def emit_activity_rules(self):
        self.activity_rules_changed.emit(self.activity_allow.text(), self.activity_distraction.text())

    def set_memory_enabled(self, enabled):
        error = '' if self.memory.set_enabled(enabled) else self.memory.error
        if not error and not enabled:
            self.memory_stopped.emit()
        self.refresh_memory()
        if error:
            self.records.setPlainText(error)

    def refresh_memory(self):
        self.remember.blockSignals(True)
        self.remember.setChecked(self.memory.enabled)
        self.remember.blockSignals(False)
        reduced = [KIND_LABELS[kind] for kind, preference in self.memory.preferences(self.learning_mode()).items()
                   if kind in KIND_LABELS and kind!='break_due' and preference.reduce_interruptions]
        self.preferences.setText('按反馈减少部分时机的打扰 · '+'、'.join(reduced) if reduced else '')
        self.preferences.setVisible(bool(reduced))
        zone = timezone(timedelta(hours=8))
        rows = []
        for row in self.memory.recent(limit=30):
            parts = [KIND_LABELS.get(row.kind, row.kind), MOMENTS.get(row.moment),
                     RESPONSE_LABELS.get(row.response, '' if row.response=='timing_only' else row.response),
                     TIMING_RATINGS.get(row.timing)]
            for method, rating in row.ratings.items():
                parts.append(STRATEGIES[method] + ('有用' if rating=='helpful' else '没帮上'))
            rows.append(f'{row.observed_at.astimezone(zone):%m-%d %H:%M}  ' + ' · '.join(filter(None, parts)))
        self.records.setPlainText(self.memory.error or '\n'.join(rows) or '还没有保存陪伴反馈。')

    def clear_memory(self):
        confirm = QMessageBox.question(self, '清除陪伴记忆', '清除用于调整关怀的反馈记忆？学习记录和对话仍会保留。')
        if confirm == QMessageBox.StandardButton.Yes:
            error = '' if self.memory.clear() else self.memory.error
            if not error:
                self.memory_stopped.emit()
            self.refresh_memory()
            if error:
                self.records.setPlainText(error)
