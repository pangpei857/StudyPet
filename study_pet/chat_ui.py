"""DeepSeek learning chat, local conversation history and editable task plans."""
import html
import json
import re
from datetime import datetime

from PySide6.QtCore import Qt,QTimer,Signal
from PySide6.QtGui import QKeySequence,QShortcut,QTextCursor
from PySide6.QtWidgets import (QAbstractItemView,QCheckBox,QComboBox,QFormLayout,QFrame,QHBoxLayout,QLabel,QMessageBox,
    QLineEdit,QListWidget,QListWidgetItem,QPlainTextEdit,QPushButton,QScrollArea,QTableWidget,
    QTableWidgetItem,QTabWidget,QTextBrowser,QVBoxLayout,QWidget,QHeaderView)

from .chat_core import (CHAT_TOOLS,ChatConfig,MAX_INPUT,PROVIDER_PRESETS,build_messages,detect_provider_preset,
    endpoint_label,is_local_endpoint,redact_context,parse_plan,plan_text,parse_actions,action_label,explicit_reminder_request)
from .history import LOCAL_ZONE
from .desk_commands import desk_command, negated_reminder
from .chat_network import ChatClient,LocalModelProbe
from .chat_store import ChatStore
from .secrets import KeyVault
from .camera_ui import TimeSpinBox
from .speech import LocalSpeech
from .support_dialogue import draft, pause_request, requested_method
from .support_ui import SupportCard


class ChatComposer(QPlainTextEdit):
    """Hide the hint while an IME is composing uncommitted text; Enter sends."""
    send_requested=Signal()

    def __init__(self,placeholder):
        super().__init__()
        self._hint=placeholder
        self._composing=False
        self.setPlaceholderText(placeholder)

    def inputMethodEvent(self,event):
        self._composing=bool(event.preeditString())
        self.setPlaceholderText('' if self._composing else self._hint)
        super().inputMethodEvent(event)

    def keyPressEvent(self,event):
        if event.key() in (Qt.Key.Key_Return,Qt.Key.Key_Enter) and not self._composing:
            mods=event.modifiers()
            if mods & (Qt.KeyboardModifier.ShiftModifier|Qt.KeyboardModifier.AltModifier):
                super().keyPressEvent(event);return
            if not (mods & Qt.KeyboardModifier.ControlModifier):
                self.send_requested.emit();event.accept();return
        super().keyPressEvent(event)


class ChatPanel(QWidget):
    reply_for_pet=Signal(str)
    task_selected=Signal(str,int)
    action_requested=Signal(object)
    sent=Signal()
    state_changed=Signal()
    turn_completed=Signal(str,str,str,bool)
    local_turn_started=Signal(str)
    local_turn_finished=Signal(object)
    conversation_reset=Signal()

    def __init__(self,store,context=None,can_apply=None,*,speech=None,memory_context=None,
                 long_memory_context=None,schedule_context=None,persona_context=None,auto_schedule=None,
                 local_command=None,local_responder=None,tool_executor=None,undo_executor=None,clock=None):
        super().__init__();self.store=store;self.context=context or (lambda:{})
        self.can_apply=can_apply or (lambda:True)
        self.auto_schedule=auto_schedule
        self.local_command=local_command
        self.local_responder=local_responder
        self.tool_executor=tool_executor
        self.undo_executor=undo_executor
        self.schedule_context=schedule_context or (lambda:'')
        self.persona_context=persona_context or (lambda:'')
        self.clock=clock or (lambda:datetime.now(LOCAL_ZONE))
        self.memory_context=memory_context or (lambda:'')
        self._memory_preview=''
        self.long_memory_context=long_memory_context or (lambda query,task:'')
        self._long_memory_preview='';self._used_actions=set()
        self._turn_receipts={};self._tool_messages=[];self._tool_round=0;self._active_key='';self._turn_tool_names=[]
        self._memory_user_override=False
        self._support_memory_user_override=False
        self.speech=speech if speech is not None else LocalSpeech(self)
        self._speech_action=None
        self.config=ChatConfig.from_dict(store.get('chat',{}))
        self.vault=KeyVault(store.path.parent);self.chats=ChatStore(store.path.parent)
        self._has_key_cache=None
        self.client=ChatClient(self);self.local_probe=LocalModelProbe(self)
        self.local_probe.discovered.connect(self._on_local_models_found)
        self.conversation_id=None;self._turns=[];self._turn_id=None
        self._answer='';self._testing=False;self._purpose='chat';self._plan_id=None;self._plan=None
        self.setObjectName('panel');self.setWindowTitle('猫咪 · 学习对话');self.resize(1040,750);self.setMinimumSize(760,520)
        outer=QVBoxLayout(self);outer.setContentsMargins(18,14,18,14);outer.setSpacing(10)
        header=QHBoxLayout();title=QLabel('和猫咪聊聊');title.setObjectName('title');header.addWidget(title);header.addStretch()
        self.model_badge=QLabel('');self.model_badge.setObjectName('pillBadge');self.model_badge.setTextFormat(Qt.TextFormat.PlainText);header.addWidget(self.model_badge);outer.addLayout(header)
        self.tabs=QTabWidget();outer.addWidget(self.tabs,1)
        self._build_chat();self._build_plan();self._build_config()
        self.status=QLabel('未配置 API 时离线陪伴与指令可直接用；接入本地 Ollama 或云端 Key 可解锁完整 AI。')
        self.status.setObjectName('muted')
        self.status.setWordWrap(True);self.status.setTextFormat(Qt.TextFormat.PlainText);outer.addWidget(self.status)
        self.speech.state_changed.connect(self.on_speech_state)
        self.speech.recognized.connect(self.insert_recognized_text)
        self.speech.failed.connect(self.on_speech_error)
        if hasattr(self.speech,'download_progress'):
            self.speech.download_progress.connect(self.on_speech_download_progress)
        if hasattr(self.speech,'model_ready'):
            self.speech.model_ready.connect(self.on_speech_model_ready)
        self.tabs.currentChanged.connect(self.on_tab_changed)
        self.render_timer=QTimer(self);self.render_timer.setSingleShot(True);self.render_timer.timeout.connect(self.render)
        self.save_timer=QTimer(self);self.save_timer.setInterval(1000);self.save_timer.timeout.connect(self.save_partial)
        self._context_debounce=QTimer(self);self._context_debounce.setSingleShot(True);self._context_debounce.setInterval(350)
        self._context_debounce.timeout.connect(self.update_context_label)
        self.client.chunk.connect(self.on_chunk);self.client.thinking.connect(self._on_thinking)
        self.client.tool_calls_ready.connect(self.on_tool_calls)
        self.client.completed.connect(self.on_complete);self.client.failed.connect(self.on_error);self.client.stopped.connect(self.on_stopped)
        self.refresh_conversations()
        conversations=self.chats.conversations()
        if conversations:self.load_conversation(conversations[0]['id'])
        else:self.render()
        self.update_config_status();self.update_buttons()
        self.context_timer=QTimer(self);self.context_timer.setInterval(2000);self.context_timer.timeout.connect(self.update_context_label)

    def _build_chat(self):
        page=QWidget();layout=QHBoxLayout(page);layout.setContentsMargins(6,10,6,6);layout.setSpacing(12)
        sidebar_card=QFrame();sidebar_card.setObjectName('card');sidebar_card.setMaximumWidth(214);sidebar_card.setMinimumWidth(168)
        sidebar=QVBoxLayout(sidebar_card);sidebar.setContentsMargins(10,10,10,10);sidebar.setSpacing(8)
        self.new_button=QPushButton('＋ 新对话');self.new_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.new_button.clicked.connect(self.new_conversation);sidebar.addWidget(self.new_button)
        self.conversations=QListWidget()
        self.conversations.setStyleSheet('QListWidget{border:0;background:transparent;padding:0;}')
        self.conversations.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.conversations.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.conversations.currentItemChanged.connect(self.select_conversation);sidebar.addWidget(self.conversations,1);layout.addWidget(sidebar_card)
        main=QVBoxLayout();main.setSpacing(8)
        self.transcript=QTextBrowser();self.transcript.setOpenLinks(False);self.transcript.setOpenExternalLinks(False)
        self.transcript.setMinimumHeight(140);main.addWidget(self.transcript,1)
        self.context_check=QCheckBox('附带当前学习任务和计时状态');self.context_check.setChecked(self.config.include_context)
        self.context_check.toggled.connect(self.save_context_choice)
        self.context_toggle=QPushButton('随消息附带的内容 ▸')
        self.context_toggle.setObjectName('textButton')
        self.context_toggle.setCheckable(True)
        self.context_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.context_toggle.setToolTip('查看或调整本次发给 DeepSeek 的任务、偏好和记忆')
        main.addWidget(self.context_toggle,0,Qt.AlignmentFlag.AlignLeft)
        details=QFrame();details.setObjectName('softCard');details_layout=QVBoxLayout(details)
        details_layout.setContentsMargins(12,8,12,8);details_layout.setSpacing(6)
        context_row=QHBoxLayout();context_row.addWidget(self.context_check)
        self.memory_check=QCheckBox('本次附带陪伴偏好')
        self.memory_check.setEnabled(False)
        self.memory_check.clicked.connect(self.on_support_memory_override)
        context_row.addWidget(self.memory_check)
        self.long_memory_check=QCheckBox('本次附带长期学习记忆');self.long_memory_check.setEnabled(False)
        self.long_memory_check.clicked.connect(self.on_memory_override)
        context_row.addWidget(self.long_memory_check);context_row.addStretch();details_layout.addLayout(context_row)
        self.memory_auto_check=QCheckBox('以后聊天自动向 DeepSeek 附带相关学习记忆')
        self.memory_auto_check.setChecked(self.store.get('chat_memory_auto',True) is True)
        self.memory_auto_check.toggled.connect(self.save_memory_auto_choice)
        self.memory_auto_check.setToolTip('只附带与本次问题相关的少量本地记忆；发送前可取消上方本次勾选。')
        details_layout.addWidget(self.memory_auto_check)
        main.addWidget(details)
        details.hide()
        self.context_toggle.toggled.connect(details.setVisible)
        self.context_toggle.toggled.connect(lambda _:self.update_context_label())
        self.receipt_area=QWidget();self.receipt_layout=QVBoxLayout(self.receipt_area)
        self.receipt_layout.setContentsMargins(0,0,0,0);self.receipt_layout.setSpacing(4)
        self.receipt_area.hide();main.addWidget(self.receipt_area)
        self.action_area=QWidget();self.action_layout=QHBoxLayout(self.action_area)
        self.action_layout.setContentsMargins(0,0,0,0);self.action_area.hide();main.addWidget(self.action_area)
        self.context_label=QLabel('');self.context_label.setObjectName('muted');self.context_label.setWordWrap(True);details_layout.addWidget(self.context_label)
        quick=QHBoxLayout();quick.setSpacing(8);self.quick_buttons=[]
        for title,prompt,purpose in [('拆分当前任务','请把我的学习目标拆成可执行的小步骤。','plan'),
            ('给我一个提示','我在当前学习任务上卡住了，请先给我一个思路提示。','chat'),
            ('我有点累了','我有点学不下去了，请结合当前任务帮我找到一个更轻松的下一步。','chat')]:
            button=QPushButton(title);button.setObjectName('chip');button.setCursor(Qt.CursorShape.PointingHandCursor)
            if title=='给我一个提示':
                button.clicked.connect(lambda:self.open_support('hint'))
            else:
                button.clicked.connect(lambda checked=False,t=prompt,p=purpose:self.prepare_prompt(t,p))
            quick.addWidget(button);self.quick_buttons.append(button)
        quick.addStretch()
        main.addLayout(quick)
        self._support_draft=''
        self._listening_since=None
        self.support_card=SupportCard()
        self.support_card.changed.connect(self.prepare_support_draft)
        self.support_card.closed.connect(self.finish_support)
        self.sent.connect(self.finish_support_turn)
        main.addWidget(self.support_card)
        self.composer=ChatComposer('聊两句，或说“明天下午三点提醒我开组会”。Enter 发送，Shift+Enter 换行。')
        self.composer.setMinimumHeight(74);self.composer.setMaximumHeight(112);self.composer.textChanged.connect(self._on_composer_changed)
        self.composer.send_requested.connect(self.send)
        main.addWidget(self.composer)
        voice_row=QHBoxLayout();voice_row.setSpacing(8)
        self.dictate_button=QPushButton('开始语音输入')
        self.dictate_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.dictate_button.setToolTip('点击开始录音，再点击结束。使用本机离线 SenseVoice-Small 模型精准识别中英文并自动加标点（首次使用自动下载约 228 MB）。')
        self.dictate_button.clicked.connect(self.toggle_dictation);voice_row.addWidget(self.dictate_button)
        self.cancel_dictation_button=QPushButton('放弃语音')
        self.cancel_dictation_button.clicked.connect(self.cancel_dictation);self.cancel_dictation_button.hide()
        voice_row.addWidget(self.cancel_dictation_button)
        self.read_button=QPushButton('朗读回复')
        self.read_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.read_button.setToolTip('使用 Windows 本机语音朗读当前对话中最近一条完整回复。')
        self.read_button.clicked.connect(self.toggle_read_aloud);voice_row.addWidget(self.read_button)
        self.auto_read=QCheckBox('自动朗读回复')
        self.auto_read.setChecked(self.store.get('chat_auto_read',False) is True)
        self.auto_read.toggled.connect(self.save_auto_read_choice);voice_row.addWidget(self.auto_read)
        voice_row.addStretch();main.addLayout(voice_row)
        send_row=QHBoxLayout();send_row.setSpacing(8);self.purpose=QComboBox();self.purpose.addItem('学习交流','chat');self.purpose.addItem('拆解任务','plan')
        send_row.addWidget(self.purpose);self.counter=QLabel('0 / 6000');self.counter.setObjectName('muted');send_row.addWidget(self.counter);send_row.addStretch()
        self.stop_button=QPushButton('停止生成');self.stop_button.clicked.connect(self.client.stop);send_row.addWidget(self.stop_button)
        self.send_button=QPushButton('发送');self.send_button.setObjectName('primary');self.send_button.setMinimumWidth(84);self.send_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.send_button.clicked.connect(self.send);send_row.addWidget(self.send_button)
        main.addLayout(send_row);layout.addLayout(main,1);self.tabs.addTab(page,'对话')
        self.send_shortcut=QShortcut(QKeySequence('Ctrl+Return'),self.composer)
        self.send_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.send_shortcut.activated.connect(self.send)

    def _build_plan(self):
        page=QWidget();layout=QVBoxLayout(page);layout.setContentsMargins(6,10,6,6);layout.setSpacing(10)
        self.plan_summary=QLabel('在聊天中选择“拆解任务”，把学习目标变成可执行的小步骤。')
        self.plan_summary.setObjectName('statusBox')
        self.plan_summary.setWordWrap(True);self.plan_summary.setTextFormat(Qt.TextFormat.PlainText);layout.addWidget(self.plan_summary)
        self.steps=QTableWidget(0,2);self.steps.setHorizontalHeaderLabels(['学习步骤（可修改）','预计分钟'])
        self.steps.horizontalHeader().setSectionResizeMode(0,QHeaderView.ResizeMode.Stretch)
        self.steps.verticalHeader().hide()
        self.steps.setAlternatingRowColors(True)
        self.steps.setColumnWidth(1,130);self.steps.verticalHeader().setDefaultSectionSize(46)
        self.steps.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.steps.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.steps.itemSelectionChanged.connect(self.update_buttons);layout.addWidget(self.steps,1)
        buttons=QHBoxLayout();self.save_steps=QPushButton('保存步骤修改');self.save_steps.clicked.connect(self.save_edited_plan);buttons.addWidget(self.save_steps)
        buttons.addStretch();self.apply_step=QPushButton('放到学习面板');self.apply_step.setObjectName('primary');self.apply_step.clicked.connect(self.apply_selected_step)
        buttons.addWidget(self.apply_step);layout.addLayout(buttons)
        hint=QLabel('选中一步后可放到学习面板。开始计时由你点击；当前一轮未结束时，不覆盖正在学习的任务。')
        hint.setWordWrap(True);hint.setObjectName('muted');layout.addWidget(hint);self.tabs.addTab(page,'学习步骤')

    def _build_config(self):
        scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        page=QWidget();page.setObjectName('panel');layout=QVBoxLayout(page);layout.setContentsMargins(8,12,8,12);layout.setSpacing(14)
        card=QFrame();card.setObjectName('card');card_layout=QVBoxLayout(card);card_layout.setContentsMargins(20,18,20,18);card_layout.setSpacing(12)
        info=QLabel('可在陪伴设置切换纯规则、本地 Ollama 或云端模型。保存本页配置会启用所选模型。云端接收你本次输入和勾选的学习摘要，不发送历史问答原文。')
        info.setObjectName('muted');info.setWordWrap(True);card_layout.addWidget(info)
        self.config_fields=QWidget();form=QFormLayout(self.config_fields);form.setContentsMargins(0,4,0,4);form.setSpacing(12)
        self.provider_combo=QComboBox();self.provider_combo.setMinimumHeight(36)
        for pid,label,*_ in PROVIDER_PRESETS:
            self.provider_combo.addItem(label,pid)
        self.base_edit=QLineEdit(self.config.base_url);self.base_edit.setMinimumHeight(38);self.base_edit.setMaxLength(1000)
        self.model_edit=QComboBox();self.model_edit.setEditable(True);self.model_edit.addItems(['deepseek-chat','deepseek-flash','deepseek-v4-pro'])
        self.model_edit.setCurrentText(self.config.model);self.model_edit.setMinimumHeight(36)
        self.model_edit.lineEdit().setMaxLength(120)
        self.key_edit=QLineEdit();self.key_edit.setEchoMode(QLineEdit.EchoMode.Password);self.key_edit.setMinimumHeight(38);self.key_edit.setMaxLength(1000)
        self.key_edit.setPlaceholderText('填写你自己的 API Key（本机 Ollama 留空即可）')
        self.show_key=QCheckBox('显示本次输入的密钥');self.show_key.toggled.connect(lambda checked:self.key_edit.setEchoMode(QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password))
        self.thinking_check=QCheckBox('启用深度思考');self.thinking_check.setChecked(self.config.thinking)
        form.addRow('服务预设',self.provider_combo)
        form.addRow('服务地址',self.base_edit);form.addRow('模型名称',self.model_edit);form.addRow('API Key',self.key_edit)
        form.addRow('',self.show_key);form.addRow('',self.thinking_check);card_layout.addWidget(self.config_fields)
        self.key_status=QLabel('');self.key_status.setObjectName('statusBox');self.key_status.setWordWrap(True);card_layout.addWidget(self.key_status)
        buttons=QHBoxLayout();buttons.setSpacing(8)
        self.detect_local_button=QPushButton('检测本机 Ollama / 本地模型');self.detect_local_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.detect_local_button.clicked.connect(self.detect_local_models)
        self.save_config_button=QPushButton('保存配置');self.save_config_button.clicked.connect(self.save_config)
        self.test_button=QPushButton('保存并测试连接');self.test_button.setObjectName('primary');self.test_button.clicked.connect(self.test_connection)
        self.remove_key=QPushButton('移除已保存密钥');self.remove_key.clicked.connect(self.remove_saved_key)
        buttons.addWidget(self.detect_local_button);buttons.addWidget(self.save_config_button);buttons.addWidget(self.test_button);buttons.addWidget(self.remove_key);buttons.addStretch();card_layout.addLayout(buttons)
        note=QLabel('密钥使用 Windows 本机加密保存，换电脑后需要重新填写；使用本机 Ollama / LM Studio 时无需填写密钥且对话完全留在本地。')
        note.setWordWrap(True);note.setObjectName('muted');card_layout.addWidget(note)
        links=QHBoxLayout();links.setSpacing(16)
        link1=QLabel('<a href="https://platform.deepseek.com/api_keys">DeepSeek 控制台 →</a>');link1.setOpenExternalLinks(True)
        link2=QLabel('<a href="https://ollama.com/download">下载 Ollama（免 Key 本地小模型）→</a>');link2.setOpenExternalLinks(True)
        links.addWidget(link1);links.addWidget(link2);links.addStretch();card_layout.addLayout(links)
        layout.addWidget(card);layout.addStretch();scroll.setWidget(page);self.tabs.addTab(scroll,'模型配置')
        self._sync_provider_combo(self.config.base_url)
        self.provider_combo.currentIndexChanged.connect(self._on_provider_preset_changed)
        self.base_edit.textChanged.connect(self.update_config_status)

    def _sync_provider_combo(self,base_url):
        pid=detect_provider_preset(base_url)
        idx=self.provider_combo.findData(pid)
        if idx>=0:
            self.provider_combo.blockSignals(True)
            self.provider_combo.setCurrentIndex(idx)
            self.provider_combo.blockSignals(False)

    def _on_provider_preset_changed(self,*args):
        pid=self.provider_combo.currentData()
        preset=next((p for p in PROVIDER_PRESETS if p[0]==pid),None)
        if not preset or pid=='custom':
            self.update_config_status();return
        _, _, base_url, default_model, models, _ = preset
        if base_url:
            self.base_edit.setText(base_url)
        if models:
            self.model_edit.clear()
            self.model_edit.addItems(list(models))
        if default_model:
            self.model_edit.setCurrentText(default_model)
        self.update_config_status()

    def detect_local_models(self):
        if self.client.busy or self.local_probe.busy:return False
        self.detect_local_button.setEnabled(False)
        self.status.setText('正在扫描本机 Ollama / LM Studio / llama.cpp…')
        self.local_probe.scan(self.base_edit.text())
        return True

    def _on_local_models_found(self,results):
        self.detect_local_button.setEnabled(not self.client.busy)
        if not results:
            self.status.setText('未检测到运行中的本地模型（Ollama / LM Studio / llama.cpp）。装好 Ollama 后运行 ollama run qwen2.5:3b 再点检测即可免 Key 使用。')
            self.state_changed.emit();return
        first=results[0]
        self.base_edit.setText(first['base_url'])
        self._sync_provider_combo(first['base_url'])
        self.model_edit.clear()
        self.model_edit.addItems(first['models'])
        self.model_edit.setCurrentText(first['models'][0])
        self.update_config_status()
        self.status.setText(f'已发现本机 {first["label"]}（共 {len(first["models"])} 个模型，已填入 {first["models"][0]}），点击“保存并测试连接”即可免 Key 使用！')
        self.state_changed.emit()

    def save_context_choice(self,checked):
        self.config.include_context=checked;self.store.save(chat=self.config.as_dict());self.update_context_label()
        if self.support_card.method and self._support_draft:
            self.prepare_support_draft(self.support_card.method)

    def update_context_label(self):
        context=self.context() if self.context_check.isChecked() else {}
        self.context_label.setText(('当前任务：'+str(context.get('task') or '尚未设置')+' · '+str(context.get('state') or '未开始'))
            if context else '不附带当前学习状态。')
        self.update_memory_choice()
        self.update_long_memory_choice()
        selected=[]
        if context and context.get('task'):selected.append('任务')
        if self.memory_check.isChecked() and self._memory_preview:selected.append('陪伴偏好')
        if self.long_memory_check.isChecked() and self._long_memory_preview:selected.append('长期记忆')
        self.context_toggle.setText('发送选项 · '+('、'.join(selected) if selected else '查看上下文')+
                                    ('  收起' if self.context_toggle.isChecked() else '  展开'))

    def read_long_memory(self):
        context=self.context();query=self.composer.toPlainText().strip();task=str(context.get('task') or '')
        value=self.long_memory_context(query,task)
        return value.strip() if isinstance(value,str) else ''

    def update_long_memory_choice(self):
        memory=self.read_long_memory()
        if memory!=self._long_memory_preview:
            self._long_memory_preview=memory
        if not self._memory_user_override:
            self.long_memory_check.setChecked(self.memory_auto_check.isChecked())
        self.long_memory_check.setEnabled(not self.client.busy)
        hint=('本次发送附带：\n'+memory) if memory else '暂时没有相关的长期学习记忆，本次不会附带。'
        self.long_memory_check.setToolTip(hint)

    def on_memory_override(self,checked):
        self._memory_user_override=True

    def on_support_memory_override(self,checked):
        self._support_memory_user_override=True

    def save_memory_auto_choice(self,enabled):
        if enabled:
            answer=QMessageBox.question(self,'自动使用学习记忆',
                '以后每次聊天会自动选取相关的本地学习记忆，并随消息发送给 DeepSeek。可随时关闭，发送前也能取消本次附带。要开启吗？',
                QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)
            if answer!=QMessageBox.StandardButton.Yes:
                self.memory_auto_check.blockSignals(True);self.memory_auto_check.setChecked(False)
                self.memory_auto_check.blockSignals(False);return
        self.store.save(chat_memory_auto=bool(enabled))
        self._memory_user_override=False;self.update_long_memory_choice()

    def read_support_memory(self):
        value=self.memory_context()
        return value.strip() if isinstance(value,str) else ''

    def update_memory_choice(self):
        memory=self.read_support_memory()
        if memory!=self._memory_preview:
            self._memory_preview=memory
        if not self._support_memory_user_override:
            self.memory_check.setChecked(True)
        self.memory_check.setEnabled(not self.client.busy)
        hint=('发送时附带以下陪伴偏好，仅用于本次请求。\n'+memory) if memory else '暂时没有可附带的陪伴偏好，本次不会附带。'
        self.memory_check.setToolTip(hint)
        self.memory_check.setAccessibleDescription(hint)

    def save_auto_read_choice(self,enabled):
        self.store.save(chat_auto_read=enabled)
        if not enabled and self._speech_action=='speech':
            self.speech.cancel()

    def latest_speakable_reply(self):
        for turn in reversed(self._turns):
            if turn.get('status')!='complete' or not turn.get('answer'):
                continue
            if turn.get('purpose')=='plan':
                try:return plan_text(parse_plan(turn['answer']))
                except ValueError:continue
            return parse_actions(turn['answer'])[0]
        return ''

    def toggle_dictation(self):
        if self._speech_action=='capture':
            if self.speech.state=='downloading':
                self.cancel_dictation()
            else:
                self.speech.stop_recognition()
        elif not self.speech.busy and not self.client.busy:
            self._speech_action='capture'
            if not self.speech.start_recognition():
                self._speech_action=None
                self.update_buttons()

    def cancel_dictation(self):
        if self._speech_action=='capture':
            was_downloading=self.speech.state=='downloading'
            self.speech.cancel()
            self.status.setText('已取消语音模型下载。' if was_downloading else '已放弃本次语音输入。')

    def on_speech_download_progress(self,percent,message):
        if self._speech_action=='capture':
            self.status.setText(message)

    def on_speech_model_ready(self):
        if self._speech_action=='capture':
            self.status.setText('离线语音模型（SenseVoice-Small）下载完成！现在点击“开始语音输入”即可说话。')

    def read_aloud(self,text):
        if not text or self.speech.busy:
            return False
        self._speech_action='speech'
        if self.speech.speak(text):
            return True
        self._speech_action=None
        self.update_buttons()
        return False

    def toggle_read_aloud(self):
        if self._speech_action=='speech':
            self.speech.cancel()
            self.status.setText('已停止朗读。')
        else:
            self.read_aloud(self.latest_speakable_reply())

    def on_speech_state(self,state):
        if self._speech_action:
            messages={'downloading':'正在下载离线语音模型（SenseVoice-Small）…',
                'starting':'正在打开麦克风…',
                'listening':'正在听（本机 SenseVoice 离线识别）。说完后点击“结束语音输入”。',
                'finishing':'正在高速识别文字…','speaking':'正在使用 Windows 本地语音朗读…'}
            if state in messages:self.status.setText(messages[state])
            if state=='idle':
                if self._speech_action=='speech' and self.status.text()==messages['speaking']:
                    self.status.setText('朗读已结束。')
                self._speech_action=None
        self.update_buttons()

    def on_speech_error(self,message):
        if self._speech_action:
            self.status.setText(message)

    def insert_recognized_text(self,text):
        if self._speech_action!='capture' or not self.isVisible() or self.tabs.currentIndex()!=0:
            return
        draft=self.composer.toPlainText()
        separator='\n' if draft and not draft.endswith('\n') else ''
        available=MAX_INPUT-len(draft)-len(separator)
        if available<=0:
            self.status.setText('输入框已满，删减原有文字后可以再试。')
            return
        self.composer.setPlainText(draft+separator+text[:available])
        self.composer.moveCursor(QTextCursor.MoveOperation.End)
        self.composer.setFocus()
        self.status.setText('识别文字已加入输入框。检查文字后可点击发送。' if len(text)<=available else '已加入部分识别文字，输入达到长度上限。')

    def on_tab_changed(self,index):
        if index!=0:self.cancel_dictation()

    def _on_thinking(self):
        self.status.setText('DeepSeek正在思考…');self.state_changed.emit()

    def has_api_key(self):
        url=self.config.base_url
        if self._has_key_cache is not None and self._has_key_cache[0]==url:
            return self._has_key_cache[1]
        try:present=bool(self.vault.load(url))
        except ValueError:present=False
        self._has_key_cache=(url,present)
        return present

    def has_model_ready(self):
        if self.store.get('model_privacy')=='rules':return False
        return is_local_endpoint(self.config.base_url) or self.has_api_key()

    def _update_model_badge(self):
        if self.store.get('model_privacy')=='rules':
            self.model_badge.setText('纯规则 · 离线陪伴')
        elif is_local_endpoint(self.config.base_url):
            self.model_badge.setText('本地离线模型 · '+self.config.model)
        elif self.has_api_key():
            self.model_badge.setText(endpoint_label(self.config.base_url)+' · '+self.config.model)
        elif self.local_responder is not None:
            self.model_badge.setText('轻量离线陪伴（免 API）')
        else:
            self.model_badge.setText(endpoint_label(self.config.base_url)+' · '+self.config.model)

    def update_config_status(self,*args):
        self._has_key_cache=None
        url=self.base_edit.text().strip()
        if is_local_endpoint(url):
            self.key_status.setText('当前为本机离线模型地址，无需 API Key，可直接保存并测试连接。')
            self.key_edit.setPlaceholderText('本机服务无需填写 API Key（留空即可）')
        else:
            try:present=bool(self.vault.load(url))
            except ValueError:present=False
            self.key_status.setText(self.vault.error or ('已保存此服务的加密密钥；留空则保留。' if present else '尚未保存此服务的 API Key（不填写也可使用轻量离线陪伴模式）。'))
            self.key_edit.setPlaceholderText('已保存，留空则保留原密钥' if present else '填写你自己的 API Key（支持 DeepSeek / 硅基流动 / 智谱等）')
        self._update_model_badge()

    def save_config(self):
        try:
            config=ChatConfig(self.base_edit.text().strip(),self.model_edit.currentText().strip(),self.thinking_check.isChecked(),self.context_check.isChecked())
            config.validate()
            if self.key_edit.text().strip():self.vault.save(self.key_edit.text(),config.base_url)
            self.config=config;self._has_key_cache=None
            self.store.save(chat=config.as_dict(),model_privacy='ollama' if is_local_endpoint(config.base_url) else 'deepseek');self.key_edit.clear();self.show_key.setChecked(False)
            self._sync_provider_combo(config.base_url)
            self.update_config_status()
            self.status.setText('模型配置已保存。');self.state_changed.emit();return True
        except (OSError,ValueError):
            self.status.setText('配置无法保存，请检查服务地址、模型名称、密钥与本地目录权限。');self.state_changed.emit();return False

    def remove_saved_key(self):
        try:self.vault.remove();self._has_key_cache=None;self.key_edit.clear();self.update_config_status();self.status.setText('已移除本机保存的密钥。');self.state_changed.emit()
        except OSError:self.status.setText('无法移除密钥，请检查本地目录权限。')

    def test_connection(self):
        if self.client.busy or not self.save_config():return False
        key=self.vault.load(self.config.base_url)
        if not key and not is_local_endpoint(self.config.base_url):
            self.status.setText(self.vault.error or '请先填写并保存 API Key，或选择本机 Ollama / LM Studio。');return False
        self._testing=True
        try:self.client.start(self.config,key,[{'role':'user','content':'请只回复：连接成功'}],probe=True)
        except ValueError as error:self._testing=False;self.status.setText(str(error));return False
        self.status.setText('正在测试模型连接…');self.update_buttons();return True

    def refresh_conversations(self):
        self.conversations.blockSignals(True);self.conversations.clear()
        for conversation in self.chats.conversations():
            item=QListWidgetItem(conversation['title']);item.setToolTip(conversation['title']);item.setData(Qt.ItemDataRole.UserRole,conversation['id']);self.conversations.addItem(item)
            if conversation['id']==self.conversation_id:self.conversations.setCurrentItem(item)
        self.conversations.blockSignals(False)

    def select_conversation(self,item,previous=None):
        if item and not self.client.busy:self.load_conversation(item.data(Qt.ItemDataRole.UserRole))

    def load_conversation(self,identifier):
        self._listening_since=None
        self.support_card.finish()
        self.memory_check.setChecked(False)
        self.long_memory_check.setChecked(False)
        self._memory_user_override=False
        self._support_memory_user_override=False
        self.conversation_id=identifier;self._turns=self.chats.turns(identifier);self._turn_id=None
        latest=self.chats.latest_plan(identifier)
        self.load_plan(*latest) if latest else self.load_plan(None,None)
        self.refresh_conversations();self.render();self.update_buttons()

    def new_conversation(self):
        if self.client.busy or self._speech_action=='capture':return
        self._listening_since=None
        self.support_card.finish()
        self.conversation_reset.emit()
        self.memory_check.setChecked(False)
        self.long_memory_check.setChecked(False)
        self._memory_user_override=False
        self._support_memory_user_override=False
        self.conversation_id=None;self._turns=[];self._turn_id=None;self.composer.clear();self.load_plan(None,None)
        self.refresh_conversations();self.render();self.status.setText('新对话准备好了。')

    def open_support(self,method,event_id='',*,task=None):
        self.support_card.finish()
        self.tabs.setCurrentIndex(0)
        for button in self.quick_buttons:button.hide()
        self.support_card.start(method,str(self.context().get('task') or '') if task is None else task,event_id)
        self.render()
        self.composer.setFocus()

    def active_support_method(self):
        if self.support_card.method:
            return self.support_card.method
        if self._listening_since:
            when,round_id=self._listening_since
            if round_id==self.context().get('session_id') and 0<=(self.clock()-when).total_seconds()<=600:
                return 'listen'
        return ''

    def finish_support_turn(self):
        turn=self._turns[-1] if self._turns else {}
        method=requested_method(turn.get('user_text',''),self.active_support_method())
        if turn.get('purpose')=='chat' and method=='listen':
            self._listening_since=(self.clock(),turn.get('session_id'))
        else:self._listening_since=None
        self.support_card.finish()

    def prepare_support_draft(self,method):
        # Never overwrite a draft the learner typed or edited.
        current=self.composer.toPlainText()
        if (self.client.busy or self._speech_action=='capture' or
                (current and current!=self._support_draft)):
            self._support_draft=''
            return
        self._support_draft=draft(method,self.support_card.task if self.context_check.isChecked() else '')
        self.purpose.setCurrentIndex(0)
        self.composer.setPlainText(self._support_draft)
        self.composer.moveCursor(QTextCursor.MoveOperation.End)

    def finish_support(self):
        if self._support_draft and self.composer.toPlainText()==self._support_draft:
            self.composer.clear()
        self._support_draft=''
        for button in self.quick_buttons:button.show()
        self.render()

    def prepare_prompt(self,text,purpose):
        if self.client.busy or self._speech_action=='capture':return
        context=self.context();task=str(context.get('task') or '')
        if purpose=='plan' and task:text='请帮我拆分这个学习目标：'+task
        self.composer.setPlainText(text);self.purpose.setCurrentIndex(1 if purpose=='plan' else 0);self.composer.setFocus()

    def send(self):
        return self.send_text(self.composer.toPlainText(),purpose=self.purpose.currentData(),from_quick=False)

    def send_text(self,raw_text,*,purpose='chat',from_quick=False):
        if self.client.busy or self._speech_action=='capture':return False
        text=str(raw_text).strip();purpose=purpose or 'chat'
        if not text:return False
        if purpose=='chat' and self.local_responder and (pause_request(text) or negated_reminder(text)):
            return self.run_local_responder(text,clear_composer=not from_quick)
        if purpose=='chat' and self.local_command:
            action=desk_command(text,self.clock())
            # A single clear reminder uses the send time even with a model connected.
            if action and (action['type']=='add_event' or not (self.tool_executor and self.has_model_ready())):
                return self.run_local_command(text,action,clear_composer=not from_quick)
        if self.store.get('model_privacy')=='rules':
            if self.local_responder is not None:
                return self.run_local_responder(text,purpose=purpose,clear_composer=not from_quick)
            self.status.setText('纯规则模式不调用语言模型。')
            return False
        try:
            self.config.validate();key=self.vault.load(self.config.base_url)
            if not key and not is_local_endpoint(self.config.base_url):
                if self.local_responder is not None:
                    return self.run_local_responder(text,purpose=purpose,clear_composer=not from_quick)
                if not from_quick:self.tabs.setCurrentIndex(2)
                self.status.setText(self.vault.error or '请先在“模型配置”填写并保存 API Key，或切换到本地模型。')
                self.state_changed.emit();return False
            local_context=dict(self.context())
            support_memory=''
            long_memory=''
            if from_quick:
                support_memory=self.read_support_memory()
                if self.memory_auto_check.isChecked():
                    long_memory=self.long_memory_context(text,str(local_context.get('task') or ''))
                    long_memory=long_memory.strip() if isinstance(long_memory,str) else ''
            else:
                if self.memory_check.isChecked():
                    support_memory=self.read_support_memory()
                    self.memory_check.setChecked(False)
                    if support_memory and support_memory!=self._memory_preview:
                        self._support_memory_user_override=True
                        self.update_memory_choice();self.status.setText('陪伴偏好已更新，确认后可重新勾选。');return False
                if self.long_memory_check.isChecked():
                    long_memory=self.read_long_memory();self.long_memory_check.setChecked(False)
                    if long_memory and long_memory!=self._long_memory_preview and not self.memory_auto_check.isChecked():
                        self.update_long_memory_choice();self.status.setText('长期记忆已更新，请重新勾选。');return False
            include_ctx=self.config.include_context if from_quick else self.context_check.isChecked()
            use_tools=bool(self.tool_executor and purpose=='chat')
            sched_ctx=self.schedule_context() if purpose=='chat' else ''
            sched_ctx=sched_ctx.strip() if isinstance(sched_ctx,str) else ''
            persona_ctx=self.persona_context() if purpose=='chat' else ''
            persona_ctx=persona_ctx.strip() if isinstance(persona_ctx,str) else ''
            local=is_local_endpoint(self.config.base_url)
            if not local:
                # Cloud chat receives this explicit prompt and coarse context only.
                # No history replay, tool results, schedules or personal profile.
                local_context['task']=redact_context(local_context.get('task',''))[:120]
                local_context.pop('implicit_cues',None)
                if from_quick:
                    # Quick chat has no preference preview or per-message override.
                    support_memory=''
                sched_ctx=long_memory=persona_ctx=''
                use_tools=False
            messages=build_messages(self._turns if local else [],text,local_context if include_ctx else None,purpose,
                support_memory=support_memory or None,long_memory=long_memory or None,
                support_method=self.active_support_method() if local else self.support_card.method,
                schedule_context=sched_ctx or None,persona_prompt=persona_ctx or None,
                current_time=self.clock(),use_tools=use_tools)
        except ValueError as error:self.status.setText(str(error));self.state_changed.emit();return False
        if not self.conversation_id:self.conversation_id=self.chats.new_conversation(text)
        if not self.conversation_id:self.status.setText(self.chats.error);self.state_changed.emit();return False
        identifier=self.chats.start_turn(self.conversation_id,text,purpose,self.config.model,
            session_id=local_context.get('session_id'),context_snapshot=local_context)
        if not identifier:self.status.setText(self.chats.error);self.state_changed.emit();return False
        self.local_turn_started.emit(identifier)
        self._turn_id=identifier;self._answer='';self._purpose=purpose;self._testing=False
        self._tool_messages=list(messages);self._tool_round=0;self._active_key=key;self._turn_tool_names=[]
        self._turns=self.chats.turns(self.conversation_id)
        try:
            if use_tools:self.client.start(self.config,key,messages,purpose,tools=CHAT_TOOLS)
            else:self.client.start(self.config,key,messages,purpose)
        except ValueError as error:self.on_error(str(error));return False
        if not from_quick:self.composer.clear()
        self.save_timer.start();self.status.setText('正在整理学习步骤…' if purpose=='plan' else f'{endpoint_label(self.config.base_url)}正在回答…')
        self._memory_user_override=False
        self._support_memory_user_override=False
        self.refresh_conversations();self.render();self.update_buttons();self.sent.emit();return True

    def run_local_responder(self,text,*,purpose='chat',clear_composer=True):
        context=self.context() or {}
        if not self.conversation_id:
            self.conversation_id=self.chats.new_conversation(text)
        if not self.conversation_id:
            self.status.setText(self.chats.error);self.state_changed.emit();return False
        turn=self.chats.start_turn(self.conversation_id,text,purpose,'离线陪伴',
                                   session_id=context.get('session_id'),context_snapshot=context)
        if not turn:
            self.status.setText(self.chats.error);self.state_changed.emit();return False
        self.local_turn_started.emit(turn)
        outcome=self.local_responder(text,purpose=purpose) or {}
        answer=str(outcome.get('answer') or '我在这里陪着你呀。')
        receipts=list(outcome.get('receipts') or [])
        plan=outcome.get('plan')
        if receipts:
            self._turn_receipts.setdefault(turn,[]).extend(receipts)
        self._turn_id=turn
        if clear_composer:self.composer.clear()
        if purpose=='plan' and isinstance(plan,dict):
            if not self.chats.save_plan(turn,plan):
                self.finish_turn('error','',self.chats.error);return False
            self.finish_turn('complete',answer)
            self.load_plan(turn,plan);self.tabs.setCurrentIndex(1)
            self.reply_for_pet.emit(f'已离线拆好 {len(plan["steps"])} 个学习步骤，\n可以先从第一步轻松开始。')
            self.status.setText('离线学习步骤已保存，可直接修改并放到学习面板。')
            self.sent.emit();self.state_changed.emit()
            return True
        self.finish_turn('complete',answer)
        clean=parse_actions(answer)[0]
        brief=re.sub(r'^[\s#*\-\d.]+','',clean.strip()).split('\n')[0][:85]
        receipt_note='；'.join(r['label'] for r in receipts if not r.get('undone'))
        self.status.setText(receipt_note or '离线陪伴回复（可在“模型配置”接入本地 Ollama 或云端 API Key 解锁完整 AI）')
        self.reply_for_pet.emit(brief or receipt_note[:85] or '我一直陪着你呀。')
        self.sent.emit();self.state_changed.emit()
        if self.auto_read.isChecked() and self.isVisible():self.read_aloud(clean or receipt_note)
        return True

    def run_local_command(self,text,action,*,clear_composer=True):
        context=self.context() or {}
        if not self.conversation_id:
            self.conversation_id=self.chats.new_conversation(text)
        if not self.conversation_id:
            self.status.setText(self.chats.error);self.state_changed.emit();return False
        turn=self.chats.start_turn(self.conversation_id,text,'chat','本地桌宠',
                                   session_id=context.get('session_id'),context_snapshot=context)
        if not turn:
            self.status.setText(self.chats.error);self.state_changed.emit();return False
        self.local_turn_started.emit(turn)
        outcome=self.local_command(action)
        if isinstance(outcome,dict):
            result=str(outcome.get('message',''))
            if outcome.get('receipt'):
                self._turn_receipts.setdefault(turn,[]).append(outcome['receipt'])
        else:
            result=str(outcome)
        self._turn_id=turn
        if clear_composer:self.composer.clear()
        self.finish_turn('complete',result)
        self.status.setText(result)
        self.reply_for_pet.emit(result)
        self.sent.emit()
        self.state_changed.emit()
        return True

    def _on_composer_changed(self):
        if not hasattr(self,'send_button'):return
        busy=self.client.busy;length=len(self.composer.toPlainText().strip())
        capturing=self._speech_action=='capture'
        self.counter.setText(f'{length} / {MAX_INPUT}')
        self.send_button.setEnabled(not busy and not capturing and 0<length<=MAX_INPUT)
        if not self._memory_user_override:
            self.long_memory_check.setChecked(self.memory_auto_check.isChecked())
        if not self._support_memory_user_override:
            self.memory_check.setChecked(True)
        if self.isVisible():
            self._context_debounce.start()

    def update_buttons(self):
        if not hasattr(self,'send_button'):return
        busy=self.client.busy;length=len(self.composer.toPlainText().strip())
        capturing=self._speech_action=='capture'
        self.counter.setText(f'{length} / {MAX_INPUT}');self.send_button.setEnabled(not busy and not capturing and 0<length<=MAX_INPUT)
        self.stop_button.setEnabled(busy);self.new_button.setEnabled(not busy and not capturing)
        self.conversations.setEnabled(not busy and not capturing)
        state=self.speech.state
        self.dictate_button.setText({'downloading':'取消下载','starting':'正在启动…','listening':'结束语音输入',
            'finishing':'正在识别…'}.get(state,'开始语音输入') if capturing else '开始语音输入')
        self.dictate_button.setEnabled(not busy and (not self.speech.busy or (capturing and state in {'listening','downloading'})))
        self.cancel_dictation_button.setVisible(capturing and state!='downloading')
        self.read_button.setText('停止朗读' if self._speech_action=='speech' else '朗读回复')
        self.read_button.setEnabled(self._speech_action=='speech' or (not busy and not self.speech.busy and bool(self.latest_speakable_reply())))
        self.composer.setReadOnly(busy);self.purpose.setEnabled(not busy)
        for button in self.quick_buttons:button.setEnabled(not busy and not capturing)
        if hasattr(self,'config_fields'):
            for widget in (self.config_fields,self.detect_local_button,self.save_config_button,self.test_button,self.remove_key):widget.setEnabled(not busy)
        if hasattr(self,'save_steps'):
            self.save_steps.setEnabled(not busy and bool(self._plan_id))
            self.apply_step.setEnabled(not busy and bool(self._plan_id) and self.steps.currentRow()>=0)
        self.update_context_label()

    def on_chunk(self,part):
        if self._testing:return
        self._answer+=part
        if not self.render_timer.isActive():self.render_timer.start(70)

    def save_partial(self):
        if self._turn_id:self.chats.update_turn(self._turn_id,self._answer,'pending')

    def finish_turn(self,status,answer,error=''):
        self.save_timer.stop();self.render_timer.stop()
        finished_id=self._turn_id
        if self._turn_id:self.chats.update_turn(self._turn_id,answer,status,error)
        self._answer=answer;self._turn_id=None
        if self.conversation_id:self._turns=self.chats.turns(self.conversation_id)
        if finished_id:
            turn=next((t for t in reversed(self._turns) if t['id']==finished_id),None)
            if turn:self.local_turn_finished.emit(turn)
        self.render();self.refresh_conversations();self.update_buttons()

    def on_tool_calls(self,partial_answer,calls,reasoning_text):
        if self._testing or not self._turn_id or not self.tool_executor:
            self.on_complete(partial_answer or '已完成。','stop');return
        self._tool_round+=1
        tool_messages=[]
        summaries=[]
        round_tools=[]
        user_text=next((turn['user_text'] for turn in self._turns if turn['id']==self._turn_id),'')
        for call in calls[:6]:
            fn=call.get('function') or {}
            tool_name=fn.get('name','')
            round_tools.append(tool_name)
            self._turn_tool_names.append(tool_name)
            if str(tool_name).strip() in {'create_schedule','update_schedule'} and negated_reminder(user_text):
                outcome={'ok':False,'message':'用户没有要求新建或修改提醒。'}
            else:
                outcome=self.tool_executor(tool_name,fn.get('arguments','{}'))
            if outcome.get('receipt'):
                self._turn_receipts.setdefault(self._turn_id,[]).append(outcome['receipt'])
            summaries.append(outcome.get('message',''))
            payload={'ok':bool(outcome.get('ok')),'message':outcome.get('message','')}
            if 'data' in outcome and outcome['data'] is not None:payload['data']=outcome['data']
            tool_messages.append({
                'role':'tool',
                'tool_call_id':call.get('id','call_0'),
                'content':json.dumps(payload,ensure_ascii=False),
            })
        if 'update_persona' in round_tools and self._tool_messages:
            updated_persona=self.persona_context()
            if isinstance(updated_persona,str) and updated_persona.strip():
                self._tool_messages[0]['content']=(
                    self._tool_messages[0]['content']
                    +'\n【已更新为最新说话风格与画像，请立刻按此回复】\n'+updated_persona.strip()[:1000]
                )
        assistant_msg={'role':'assistant','content':partial_answer or '','tool_calls':calls[:6]}
        if self.config.thinking and reasoning_text:
            assistant_msg['reasoning_content']=reasoning_text
        self._tool_messages.append(assistant_msg)
        self._tool_messages.extend(tool_messages)
        if self._tool_round>2:
            fallback='\n'.join(s for s in summaries if s) or '已处理完毕。'
            self.on_complete(fallback,'stop');return
        self._answer=''
        self.status.setText('已执行桌宠操作，正在整理回复…')
        try:
            next_tools=CHAT_TOOLS if self._tool_round<2 else None
            self.client.start(self.config,self._active_key,self._tool_messages,'chat',tools=next_tools)
        except ValueError as error:
            self.on_error(str(error));return
        self.render();self.update_buttons()

    def on_complete(self,answer,reason):
        if self._testing:
            self._testing=False;self.status.setText('模型连接成功，可以开始聊天了。');self.update_buttons();return
        if self._purpose=='plan':
            try:plan=parse_plan(answer)
            except ValueError as error:self.on_error(str(error));return
            if not self.chats.save_plan(self._turn_id,plan):self.on_error(self.chats.error);return
            identifier=self._turn_id;self.finish_turn('complete',answer);self.load_plan(identifier,plan);self.tabs.setCurrentIndex(1)
            self.reply_for_pet.emit(f'已整理好{len(plan["steps"])}个学习步骤，\n可以先从一个小目标开始。')
            self.status.setText('步骤已保存，可以修改后选择一项放到学习面板。')
            if self.auto_read.isChecked() and self.isVisible():self.read_aloud(plan_text(plan))
        else:
            turn_id=self._turn_id
            user_text=next((turn['user_text'] for turn in self._turns if turn['id']==turn_id),'')
            clean,actions=parse_actions(answer)
            schedule_results=[]
            if self.auto_schedule and explicit_reminder_request(user_text):
                timed=[(index,action) for index,action in enumerate(actions)
                       if action['type']=='add_event' or (action['type']=='add_todo' and action.get('due_at'))]
                for index,action in timed:
                    target=action.get('start_at') or action.get('due_at')
                    if ' ' not in target:
                        target=target+' 09:00'
                        action={**action,'due_at':target} if action['type']=='add_todo' else {**action,'start_at':target}
                    try:
                        parsed_target = datetime.fromisoformat(target).replace(tzinfo=LOCAL_ZONE)
                    except (ValueError, TypeError):
                        continue
                    if parsed_target > self.clock():
                        outcome=self.auto_schedule(action)
                        if isinstance(outcome,dict):
                            msg=str(outcome.get('message',''))
                            if outcome.get('receipt'):
                                self._turn_receipts.setdefault(turn_id,[]).append(outcome['receipt'])
                        else:
                            msg=str(outcome)
                        if msg.startswith('已加入'):
                            self.chats.mark_action_applied(turn_id,index)
                            self._used_actions.add((turn_id,index))
                            schedule_results.append(msg)
                    else:
                        schedule_results.append('提醒时间已过，尚未设置。')
                if schedule_results and any(r.startswith('已加入') for r in schedule_results):
                    confirmed='；'.join(r for r in schedule_results if r.startswith('已加入'))
                    answer+='\n\n［桌宠已确认：'+confirmed+'］'
            receipts=self._turn_receipts.get(turn_id,[])
            schedule_result='；'.join(schedule_results) if schedule_results else ('；'.join(r['label'] for r in receipts if not r.get('undone')) if receipts else '')
            skip_extract=bool(self._turn_tool_names and set(self._turn_tool_names)<={'create_schedule','update_schedule','complete_schedule','delete_schedule','list_schedules','start_focus','update_persona','remember_preference'})
            self.finish_turn('complete',answer)
            brief=re.sub(r'^[\s#*\-\d.]+','',clean.strip()).split('\n')[0][:85]
            self.reply_for_pet.emit(brief or schedule_result[:85] or '我把建议写在聊天面板里啦。')
            self.status.setText(schedule_result or ('回答已达到本次长度上限，可以继续追问。' if reason=='length' else '回答已保存。'))
            self.state_changed.emit()
            if turn_id and user_text:
                self.turn_completed.emit(turn_id,user_text,clean,skip_extract)
            if self.auto_read.isChecked() and self.isVisible():self.read_aloud(clean or schedule_result)

    def on_error(self,message):
        if self._testing:self._testing=False;self.update_buttons()
        else:
            receipts=self._turn_receipts.get(self._turn_id,[])
            fallback=self._answer or ('\n'.join(r['label'] for r in receipts) if receipts else '')
            self.finish_turn('error',fallback,message)
        self.status.setText(message);self.state_changed.emit()

    def on_stopped(self,answer):
        if self._testing:self._testing=False;self.update_buttons()
        else:
            receipts=self._turn_receipts.get(self._turn_id,[])
            fallback=answer or ('\n'.join(r['label'] for r in receipts) if receipts else '')
            self.finish_turn('stopped',fallback)
        self.status.setText('已停止生成，收到的文字已保留。');self.state_changed.emit()

    def transcript_html(self,*,compact=False):
        pieces=[]
        pad='9' if compact else '12'
        font_sz='13px' if compact else '13.5px'
        for turn in self._turns:
            if not turn['user_text'] and not turn['answer'] and turn['id']!=self._turn_id:
                pieces.append('<p>本轮问答仅保留时间与完成状态，未保存对话原文。</p>')
                continue
            answer=self._answer if turn['id']==self._turn_id else turn['answer'];state='pending' if turn['id']==self._turn_id else turn['status']
            if turn['purpose']=='plan':
                if state=='complete':
                    try:answer=plan_text(parse_plan(answer))
                    except ValueError:answer='已保存的步骤无法解析。'
                else:answer='正在整理可执行的学习步骤…' if state=='pending' else '步骤未完整生成。'
            else:answer=parse_actions(answer)[0]
            if not answer:answer='正在等待回答…' if state=='pending' else '没有收到回答。'
            if state=='stopped':answer+='\n［已停止］'
            elif state=='error':answer+='\n［'+turn.get('error','生成失败')+'］'
            for role,text,bg,accent,role_color,text_color in [
                ('你',turn['user_text'],'#FDF4DA','#E4B337','#8A641E','#3D2E14'),
                ('猫咪',answer,'#F1F7F4','#4E8B73','#396D59','#25332D'),
            ]:
                escaped=html.escape(text).replace('\n','<br>')
                pieces.append(
                    f'<table width="100%" cellspacing="0" cellpadding="0" style="margin-bottom:10px;">'
                    f'<tr><td width="4" bgcolor="{accent}"></td>'
                    f'<td bgcolor="{bg}" style="padding:{pad}px {int(pad)+2}px;color:{text_color};font-size:{font_sz};line-height:1.55;">'
                    f'<div style="color:{role_color};font-size:11px;font-weight:700;margin-bottom:4px;">{role}</div>'
                    f'<div>{escaped}</div></td></tr></table>'
                )
        if not pieces:
            if not compact and self.support_card.method:
                return ('<p style="color:#5B4117;font-size:15px;font-weight:700;">按自己的节奏来</p>'
                        '<p style="color:#5E5C54;font-size:13px;">可以直接试试下面这一步。收起提示后，自己写的草稿会保留。</p>'
                        '<p style="color:#5E5C54;font-size:13px;">想接着聊，就在输入框里补充具体情况。点发送后才会开始对话。</p>')
            if compact:
                return (
                    '<div style="padding:12px 10px;">'
                    '<p style="color:#5B4117;font-size:14px;font-weight:700;margin:0 0 8px 0;">想聊点什么？</p>'
                    '<p style="color:#6F6C62;font-size:12.5px;line-height:1.7;margin:0;">不填 API 也能直接聊，试试这样说：<br>'
                    '· 30分钟后提醒我喝水 / 明天下午3点开组会<br>'
                    '· 开始专注25分钟 背单词 / 今天学了多久<br>'
                    '· 好累呀 / 卡住了（随时点“接入 AI”连本地 Ollama 或填 Key）</p></div>'
                )
            return (
                '<div style="padding:20px 18px;">'
                '<p style="color:#5B4117;font-size:15px;font-weight:700;margin:0 0 8px 0;">随时可以和猫咪聊聊</p>'
                '<p style="color:#6F6C62;font-size:13px;line-height:1.8;margin:0;">'
                '即使暂未配置大模型 API，离线陪伴与本地口令也能直接使用：<br>'
                '· 「30分钟后提醒我喝水」「每天早上8点提醒我背单词」 — 自动设好日程提醒<br>'
                '· 「记个待办 复习第三章」「开始专注25分钟 背单词」「今天学了多久」 — 一句话控面板<br>'
                '· 切到「模型配置」可免 API Key 一键接入本机 Ollama / LM Studio，或填入自己的 API Key 解锁深度解题</p></div>'
            )
        return ''.join(pieces)

    def latest_actions(self):
        latest=next((t for t in reversed(self._turns) if t.get('status')=='complete' and t.get('purpose')!='plan'),None)
        if self.client.busy or not latest:return None,[]
        actions=parse_actions(latest.get('answer',''))[1]
        applied=self.chats.applied_actions(latest['id'])
        return latest['id'],[(index,action,(latest['id'],index) in self._used_actions or index in applied)
                             for index,action in enumerate(actions)]

    def latest_receipts(self):
        latest=self._turns[-1] if self._turns else None
        if not latest:return None,[]
        return latest['id'],list(self._turn_receipts.get(latest['id'],[]))

    def attach_receipt(self,turn_id,receipt,status_text=''):
        target=turn_id or (self._turns[-1]['id'] if self._turns else None)
        if not target or not receipt:return
        self._turn_receipts.setdefault(target,[]).append(receipt)
        if status_text:self.status.setText(status_text)
        self.refresh_receipts();self.state_changed.emit()

    def undo_receipt(self,receipt):
        if not self.undo_executor or not receipt or receipt.get('undone'):return False
        ok,message=self.undo_executor(receipt)
        self.status.setText(message)
        self.refresh_receipts()
        self.state_changed.emit()
        return ok

    def render(self):
        scroll=self.transcript.verticalScrollBar();previous_scroll=scroll.value();near_bottom=previous_scroll>=scroll.maximum()-30
        self.transcript.setHtml(self.transcript_html())
        if near_bottom:scroll.setValue(scroll.maximum())
        else:scroll.setValue(previous_scroll)
        self.refresh_receipts()
        self.refresh_actions()
        self.state_changed.emit()

    def refresh_receipts(self):
        while self.receipt_layout.count():
            child=self.receipt_layout.takeAt(0).widget()
            if child:child.deleteLater()
        _,receipts=self.latest_receipts()
        if not receipts:
            self.receipt_area.hide();return
        for receipt in receipts:
            row=QFrame(self.receipt_area)
            undone=bool(receipt.get('undone'))
            row.setStyleSheet(
                'QFrame{background:#F0F2EC;border:1px solid #D8DDD3;border-radius:8px;}' if undone
                else 'QFrame{background:#EAF5EC;border:1px solid #BEDBC4;border-radius:8px;}')
            hl=QHBoxLayout(row);hl.setContentsMargins(9,4,6,4);hl.setSpacing(8)
            lbl=QLabel(('↩ 已撤销：' if undone else '✓ ')+receipt['label'])
            lbl.setTextFormat(Qt.TextFormat.PlainText);lbl.setWordWrap(True)
            lbl.setStyleSheet('border:0;background:transparent;color:' + ('#7A8580;' if undone else '#2F5C3B;'))
            hl.addWidget(lbl,1)
            if self.undo_executor:
                btn=QPushButton('已撤销' if undone else '撤销')
                btn.setEnabled(not undone)
                btn.setStyleSheet('QPushButton{padding:3px 10px;font-size:12px;border-radius:6px;}')
                btn.clicked.connect(lambda checked=False,r=receipt:self.undo_receipt(r))
                hl.addWidget(btn)
            self.receipt_layout.addWidget(row)
        self.receipt_area.show()

    def refresh_actions(self):
        while self.action_layout.count():
            child=self.action_layout.takeAt(0).widget()
            if child:child.deleteLater()
        turn_id,items=self.latest_actions()
        if not turn_id or not items:
            self.action_area.hide();return
        for index,action,used in items:
            button=QPushButton(action_label(action));key=(turn_id,index)
            button.setEnabled(not used)
            button.clicked.connect(lambda checked=False,a=action,k=key,b=button:self.request_action(a,k,b))
            self.action_layout.addWidget(button)
        self.action_area.setVisible(bool(items))

    def request_action(self,action,key,button=None):
        if key in self._used_actions:return
        self._used_actions.add(key)
        if self.conversation_id and any(t['id']==key[0] for t in self.chats.turns(self.conversation_id)):
            self.chats.mark_action_applied(key[0],key[1])
        if button is not None:button.setEnabled(False)
        else:self.refresh_actions()
        self.action_requested.emit(action)
        self.state_changed.emit()

    def load_plan(self,identifier,plan):
        self._plan_id=identifier;self._plan=plan;self.steps.setRowCount(0)
        if not plan:self.plan_summary.setText('在聊天中选择“拆解任务”，把学习目标变成可执行的小步骤。');return
        self.plan_summary.setText(plan['summary']);self.steps.setRowCount(len(plan['steps']))
        for index,step in enumerate(plan['steps']):
            self.steps.setItem(index,0,QTableWidgetItem(step['title']))
            spin=TimeSpinBox();spin.setRange(1,120);spin.setValue(step['minutes']);spin.setMinimumHeight(38)
            spin.setStyleSheet('QSpinBox{padding:0;border:1px solid #DCE4DD;background:white;} QSpinBox QLineEdit{padding:0;border:0;}')
            self.steps.setCellWidget(index,1,spin)
        self.steps.selectRow(0);self.update_buttons()

    def edited_plan(self):
        steps=[]
        for row in range(self.steps.rowCount()):
            item=self.steps.item(row,0)
            widget=self.steps.cellWidget(row,1)
            steps.append({'title':item.text().strip() if item else '',
                'minutes':widget.value() if widget is not None else 25})
        return parse_plan(json.dumps({'summary':self._plan['summary'],'steps':steps},ensure_ascii=False))

    def save_edited_plan(self):
        if not self._plan_id:return False
        try:plan=self.edited_plan()
        except ValueError as error:self.status.setText(str(error));return False
        if not self.chats.save_plan(self._plan_id,plan):self.status.setText(self.chats.error);return False
        self._plan=plan;self.status.setText('步骤修改已保存。');return True

    def apply_selected_step(self):
        if not self.can_apply():self.status.setText('请先完成或结束当前一轮，再选择下一项学习任务。');return
        row=self.steps.currentRow()
        if row<0 or not self.save_edited_plan():return
        step=self._plan['steps'][row];self.task_selected.emit(step['title'],step['minutes'])
        self.update_context_label()
        self.status.setText('已放到学习面板，准备好后点击“开始专注”。')

    def shutdown(self):
        if self._speech_action=='capture':
            self.status.setText('已放弃本次语音输入。')
        if self._speech_action:self.speech.shutdown()
        self.memory_check.setChecked(False)
        self.local_probe.cancel()
        self.client.stop();self.save_timer.stop();self.render_timer.stop();self._context_debounce.stop()
        if self._turn_id:self.finish_turn('stopped',self._answer)

    def showEvent(self,event):
        self.update_context_label();self.update_config_status();self.context_timer.start()
    def hideEvent(self,event):
        self.context_timer.stop();self._context_debounce.stop()
        if self._speech_action=='capture':self.cancel_dictation()
        elif self._speech_action=='speech':self.speech.cancel()
    def closeEvent(self,event):self.shutdown();self.hide();event.ignore()
