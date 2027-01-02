"""Learning rounds and reminder responses, without attention scores."""
from datetime import date,timedelta

from PySide6.QtCore import Qt,QTimer,Signal,QDate,QSignalBlocker
from PySide6.QtWidgets import (QApplication,QDialog,QLineEdit,QListWidget,QListWidgetItem,QTextEdit,QAbstractItemView,QCheckBox,QComboBox,QDateEdit,QGridLayout,QHBoxLayout,QHeaderView,QLabel,QMenu,
    QPlainTextEdit,QPushButton,QTableWidget,QTableWidgetItem,QTabWidget,QVBoxLayout,QWidget)

from .summary_core import render_session_markdown
from .support_policy import TIMING_RATINGS
from .history import parse,BEHAVIOR_LABELS,KIND_LABELS,RESPONSE_LABELS,STATE_LABELS,display_time,local_day,response_allowed


WORKSTATION_KINDS = {'presence', 'away', 'unknown'}


def duration_text(seconds):
    seconds=max(0,int(seconds));minutes,seconds=divmod(seconds,60);hours,minutes=divmod(minutes,60)
    return f'{hours}时 {minutes}分 {seconds}秒' if hours else f'{minutes}分 {seconds}秒'


class HistoryPanel(QWidget):
    response_requested=Signal(str,str)
    sample_requested=Signal(str)

    def __init__(self,history,before_refresh=None,can_control=None,*,store=None,summary_service=None):
        super().__init__();self.history=history
        self.summary_service=summary_service
        if self.summary_service is None and store is not None:
            from .summary_service import SummaryService
            self.summary_service=SummaryService(store,self)
        self._summary_target=None;self._behaviors=[]
        self.before_refresh=before_refresh or (lambda:None)
        self.can_control=can_control or (lambda event:True)
        self._sessions=[];self._reminders=[]
        self.setWindowTitle('猫咪 · 学习记录');self.setObjectName('panel')
        self.resize(1000,700);self.setMinimumSize(680,480)
        outer=QVBoxLayout(self);outer.setContentsMargins(18,16,18,14);outer.setSpacing(12)
        header=QHBoxLayout();header.setSpacing(8);title=QLabel('学习记录');title.setObjectName('title');header.addWidget(title);header.addStretch()
        self.period=QComboBox()
        for label,key in [('今天','today'),('近 7 天','week'),('全部记录','all')]:self.period.addItem(label,key)
        self.period.currentIndexChanged.connect(self.refresh_data);header.addWidget(self.period)
        self.refresh_button=QPushButton('刷新');self.refresh_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.refresh_button.clicked.connect(self.refresh_data);header.addWidget(self.refresh_button)
        self.example_button=QPushButton('发送示例提醒');self.example_button.setCursor(Qt.CursorShape.PointingHandCursor)
        menu=QMenu(self)
        menu.addAction('示例：手机提醒',lambda:self.sample_requested.emit('phone'))
        menu.addAction('示例：眉部关怀',lambda:self.sample_requested.emit('care'))
        menu.addAction('示例：困惑关怀',lambda:self.sample_requested.emit('confused'))
        menu.addAction('示例：分心提醒',lambda:self.sample_requested.emit('distracted'))
        self.example_button.setMenu(menu);header.addWidget(self.example_button);outer.addLayout(header)
        cards=QHBoxLayout();cards.setSpacing(12)
        self.time_card=QLabel();self.round_card=QLabel();self.reminder_card=QLabel()
        for card,accent in ((self.time_card,'#EBB93E'),(self.round_card,'#4E8B73'),(self.reminder_card,'#D69E4E')):
            card.setTextFormat(Qt.TextFormat.RichText)
            card.setStyleSheet(
                f'background:#FFFFFF;color:#3E2D12;border:1px solid #E8E1D1;border-left:4px solid {accent};'
                f'border-radius:12px;padding:12px 16px;'
            )
            card.setWordWrap(True);cards.addWidget(card,1)
        outer.addLayout(cards)
        self.tabs=QTabWidget();outer.addWidget(self.tabs,1)
        self.detail_tabs=QTabWidget()
        sessions_page=QWidget();sessions_layout=QVBoxLayout(sessions_page);sessions_layout.setContentsMargins(6,10,6,6);sessions_layout.setSpacing(10)
        self.sessions_table=self.table(['开始时间','任务','类型','计划时长','实际投入','状态','真实提醒'])
        self.sessions_table.horizontalHeader().setSectionResizeMode(1,QHeaderView.ResizeMode.Stretch)
        self.sessions_table.itemSelectionChanged.connect(self.select_session)
        sessions_layout.addWidget(self.sessions_table,3)
        self.details=QPlainTextEdit();self.details.setReadOnly(True);self.details.setMinimumHeight(115)
        self.details.setPlaceholderText('选择一轮学习，查看用时和相关提醒。')
        sessions_layout.addWidget(self.details,1);self.detail_tabs.addTab(sessions_page,'每轮学习')
        reminders_page=QWidget();reminders_layout=QVBoxLayout(reminders_page);reminders_layout.setContentsMargins(6,10,6,6);reminders_layout.setSpacing(10)
        self.reminders_table=self.table(['提醒时间','类型','来源','所属任务','你的回应'])
        self.reminders_table.horizontalHeader().setSectionResizeMode(3,QHeaderView.ResizeMode.Stretch)
        self.reminders_table.itemSelectionChanged.connect(self.select_reminder);reminders_layout.addWidget(self.reminders_table,1)
        self.reminder_detail=QLabel('选择一条提醒，可以补充反馈。');self.reminder_detail.setObjectName('statusBox');self.reminder_detail.setWordWrap(True)
        self.reminder_detail.setTextFormat(Qt.TextFormat.PlainText);reminders_layout.addWidget(self.reminder_detail)
        responses=QGridLayout();responses.setSpacing(8);self.response_layout=responses;self.response_buttons={}
        for key,text in RESPONSE_LABELS.items():
            button=QPushButton(text);button.setEnabled(False)
            button.clicked.connect(lambda checked=False,k=key:self.respond_selected(k))
            index=len(self.response_buttons);responses.addWidget(button,index//4,index%4);self.response_buttons[key]=button
        reminders_layout.addLayout(responses);self.detail_tabs.addTab(reminders_page,'提醒与反馈')
        self._build_summaries();self._build_behaviors()
        self.tabs.addTab(self.detail_tabs,'原始明细与数据校正')
        self.note=QLabel('示例提醒不计入真实提醒数量；提醒次数不代表不专注次数。')
        self.note.setObjectName('muted');self.note.setWordWrap(True);outer.addWidget(self.note)
        self.message=QLabel('');self.message.setWordWrap(True);self.message.setTextFormat(Qt.TextFormat.PlainText);outer.addWidget(self.message)
        self.timer=QTimer(self);self.timer.timeout.connect(self.refresh_data);self.timer.setInterval(5000)
        if self.summary_service is not None:
            self.summary_service.updated.connect(lambda *_:self.refresh_summary())
            self.summary_service.status_changed.connect(self.message.setText)

    def _build_summaries(self):
        page=QWidget()
        columns=QHBoxLayout(page)
        self.report_list=QListWidget()
        self.report_list.setMinimumWidth(146)
        self.report_list.setMaximumWidth(216)
        self.report_list.setWordWrap(True)
        self.report_list.setSpacing(3)
        self.report_list.currentItemChanged.connect(self.select_report)
        columns.addWidget(self.report_list,1)
        layout=QVBoxLayout()
        columns.addLayout(layout,3)
        row=QHBoxLayout()
        self.summary_scope=QComboBox()
        self.summary_scope.addItem('按轮次','session')
        self.summary_scope.addItem('按日期','day')
        row.addWidget(self.summary_scope)
        self.summary_date=QDateEdit()
        self.summary_date.setCalendarPopup(True)
        self.summary_date.setDisplayFormat('yyyy-MM-dd')
        self.summary_date.setDate(QDate.fromString(local_day(self.history.clock()),'yyyy-MM-dd'))
        row.addWidget(self.summary_date)
        self.summary_local=QPushButton('刷新')
        self.summary_local.clicked.connect(self.refresh_summary)
        row.addWidget(self.summary_local)
        self.summary_ai=QPushButton('生成 AI 复盘')
        self.summary_ai.setObjectName('primary')
        self.summary_ai.clicked.connect(self.generate_ai_summary)
        row.addWidget(self.summary_ai)
        layout.addLayout(row)
        self.ai_consent=QCheckBox('本次允许所选模型处理任务、自评与学习摘要')
        self.ai_consent.setToolTip('本地模型还可参考本次运行中的完整问答。云端仅附问答目录，不提供原文。')
        self.ai_consent.toggled.connect(self.update_summary_buttons)
        layout.addWidget(self.ai_consent)
        self.summary_text=QTextEdit()
        self.summary_text.setReadOnly(True)
        self.summary_sources=QPlainTextEdit()
        self.summary_sources.setReadOnly(True)
        self.summary_views=self.detail_tabs
        self.detail_tabs.addTab(self.summary_sources,'问答目录与依据')
        layout.addWidget(self.summary_text,1)
        buttons=QHBoxLayout()
        self.open_file=QPushButton('打开本地文件')
        self.open_folder=QPushButton('打开总结文件夹')
        self.copy_markdown=QPushButton('复制 Markdown')
        self.open_file.clicked.connect(lambda:self.open_summary(False))
        self.open_folder.clicked.connect(lambda:self.open_summary(True))
        self.copy_markdown.clicked.connect(self.copy_report)
        for button in (self.open_file,self.open_folder,self.copy_markdown):buttons.addWidget(button)
        layout.addLayout(buttons)
        self._markdown=''
        note_row=QHBoxLayout();note_row.setSpacing(8)
        self.self_note=QPlainTextEdit();self.self_note.setMaximumHeight(68)
        self.self_note.setPlaceholderText('可选：这轮／这一天完成了什么？还有哪里没弄懂？');note_row.addWidget(self.self_note,1)
        self.save_note_button=QPushButton('保存我的补充');self.save_note_button.setMinimumHeight(40)
        self.save_note_button.clicked.connect(self.save_summary_note);note_row.addWidget(self.save_note_button,0,Qt.AlignmentFlag.AlignBottom)
        layout.addLayout(note_row)
        self.summary_scope.currentIndexChanged.connect(self.refresh_summary)
        self.summary_date.dateChanged.connect(self.refresh_summary)
        self.tabs.addTab(page,'学习总结')

    def open_summary(self,folder):
        scope,target=self.summary_selection()
        if self.summary_service and target and scope=='session':
            self.summary_service.open_report(target,folder)

    def copy_report(self):
        if self._markdown:
            QApplication.clipboard().setText(self._markdown)
            self.message.setText('已复制 Markdown。')

    def select_report(self,item,previous=None):
        if not item:return
        index=item.data(Qt.ItemDataRole.UserRole)
        if isinstance(index,int):
            self.sessions_table.selectRow(index)
            self.summary_scope.setCurrentIndex(0)
        else:
            self.summary_date.setDate(QDate.fromString(index,'yyyy-MM-dd'))
            self.summary_scope.setCurrentIndex(1)

    def refresh_report_list(self):
        with QSignalBlocker(self.report_list):
            selected=self.sessions_table.currentRow()
            self.report_list.clear()
            days=set()
            for index,session in enumerate(self._sessions):
                if session['kind']!='focus':continue
                day=local_day(parse(session['started_at']))
                if day not in days:
                    item=QListWidgetItem(day+' · 日报',self.report_list)
                    item.setData(Qt.ItemDataRole.UserRole,day)
                    days.add(day)
                    if self.summary_scope.currentIndex()==1 and day==self.summary_date.date().toString('yyyy-MM-dd'):
                        self.report_list.setCurrentItem(item)
                item=QListWidgetItem(display_time(session['started_at'])[-8:-3]+'  '+session['task'][:24],self.report_list)
                item.setData(Qt.ItemDataRole.UserRole,index)
                if selected==index and self.summary_scope.currentIndex()==0:self.report_list.setCurrentItem(item)

    def _build_behaviors(self):
        page=QWidget();layout=QVBoxLayout(page);layout.setContentsMargins(6,10,6,6);layout.setSpacing(10)
        filters = QHBoxLayout()
        self.behavior_filter = QComboBox()
        self.behavior_filter.addItem('全部行为', 'all')
        self.behavior_filter.addItem('工位状态', 'workstation')
        filters.addWidget(self.behavior_filter)
        self.behavior_hint = QLabel()
        self.behavior_hint.setObjectName('muted')
        self.behavior_hint.setWordWrap(True)
        filters.addWidget(self.behavior_hint, 1)
        layout.addLayout(filters)
        self.behavior_table=self.table(['开始','结束','行为','有效时长','状态','你的标记'])
        self.behavior_table.horizontalHeader().setSectionResizeMode(2,QHeaderView.ResizeMode.Stretch)
        self.behavior_table.itemSelectionChanged.connect(self.select_behavior);layout.addWidget(self.behavior_table,1)
        self.behavior_detail = QLabel()
        self.behavior_detail.setObjectName('statusBox')
        self.behavior_detail.setTextFormat(Qt.TextFormat.PlainText)
        self.behavior_detail.setWordWrap(True)
        layout.addWidget(self.behavior_detail)
        row=QHBoxLayout();row.setSpacing(8);self.behavior_buttons={}
        for key,label in [('false_positive','标记误报'),('research','用于查资料'),('thinking','正在思考'),('paper','看书写字'),(None,'恢复未确认')]:
            button=QPushButton(label);button.clicked.connect(lambda checked=False,k=key:self.correct_selected_behavior(k))
            row.addWidget(button);self.behavior_buttons[key]=button
        layout.addLayout(row);self.detail_tabs.addTab(page,'行为时间线')
        self.behavior_filter.currentIndexChanged.connect(self.refresh_behaviors)

    @staticmethod
    def table(headers):
        table=QTableWidget(0,len(headers));table.setHorizontalHeaderLabels(headers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setAlternatingRowColors(True);table.verticalHeader().hide();table.verticalHeader().setDefaultSectionSize(36)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        return table

    def range(self):
        today=date.fromisoformat(local_day(self.history.clock()))
        key=self.period.currentData()
        return (None,None) if key=='all' else ((today-timedelta(days=6)).isoformat() if key=='week' else today.isoformat(),today.isoformat())

    @staticmethod
    def selected(table,rows):
        index=table.currentRow()
        return rows[index] if 0<=index<len(rows) else None

    @staticmethod
    def fill(table,rows,values,selected_id=None):
        with QSignalBlocker(table):
            if table.rowCount()!=len(rows):
                table.setRowCount(len(rows))
            selection=0
            for row,record in enumerate(rows):
                for column,value in enumerate(values(record)):
                    text=str(value)
                    item=table.item(row,column)
                    if item is None:
                        item=QTableWidgetItem(text)
                        item.setToolTip(text)
                        table.setItem(row,column,item)
                    elif item.text()!=text:
                        item.setText(text)
                        item.setToolTip(text)
                if record['id']==selected_id:
                    selection=row
            if rows and table.currentRow()!=selection:
                table.selectRow(selection)

    @staticmethod
    def _set_plain_text_if_changed(widget, text):
        if widget.toPlainText() != text:
            widget.setPlainText(text)

    def refresh_data(self,*args):
        self.before_refresh()
        selected=self.selected(self.sessions_table,self._sessions);selected_event=self.selected(self.reminders_table,self._reminders)
        start,end=self.range();summary=self.history.summary(start,end)
        self.time_card.setText(
            f"<div style='color:#7E796D;font-size:12px;font-weight:600;'>学习投入</div>"
            f"<div style='color:#4E3610;font-size:20px;font-weight:700;margin-top:4px;'>{duration_text(summary['seconds'])}</div>"
        )
        self.round_card.setText(
            f"<div style='color:#7E796D;font-size:12px;font-weight:600;'>完成学习</div>"
            f"<div style='color:#2D6550;font-size:20px;font-weight:700;margin-top:4px;'>{summary['completed']} 轮</div>"
        )
        self.reminder_card.setText(
            f"<div style='color:#7E796D;font-size:12px;font-weight:600;'>真实提醒 · 误报校正</div>"
            f"<div style='color:#5A4119;font-size:20px;font-weight:700;margin-top:4px;'>{summary['reminders']} 次"
            f"<span style='color:#857E71;font-size:12px;font-weight:500;'>　已标误报 {summary['corrections']} 次</span></div>"
        )
        self._sessions=self.history.sessions(start,end)
        self.fill(self.sessions_table,self._sessions,lambda s:[display_time(s['started_at']),s['task'],
            '学习' if s['kind']=='focus' else '休息',duration_text(s['planned_seconds']),duration_text(s['elapsed']),
            STATE_LABELS.get(s['status'],s['status']),f"{s['reminder_count']} 次 · 误报 {s['correction_count']}"],selected['id'] if selected else None)
        if not selected and self._sessions and self._sessions[0]['kind']!='focus':
            for index,row in enumerate(self._sessions):
                if row['kind']=='focus':
                    self.sessions_table.selectRow(index)
                    break
        self.refresh_report_list()
        self._reminders=self.history.reminders(start,end)
        self.fill(self.reminders_table,self._reminders,lambda r:[display_time(r['created_at']),KIND_LABELS.get(r['kind'],r['kind']),
            {'example':'示例','coach':'学习计时','audio':'本地音频','multimodal':'多模态感知','activity':'桌面感知'}.get(r['source'],'视觉识别'),r['task'] or ('示例体验' if r['source']=='example' else '未关联学习轮次'),
            RESPONSE_LABELS.get(r['response'],'尚未回应')],selected_event['id'] if selected_event else None)
        self.select_session();self.select_reminder()
        legacy='旧版当日汇总已保留；旧版轮次没有详细记录。' if summary['legacy_seconds'] or summary['legacy_completed'] else ''
        self.note.setText('示例不计入真实提醒；提醒次数不代表不专注次数。列表显示最近500轮、1000条提醒，汇总包含所选范围全部记录。'+legacy)
        if self.history.error:self.message.setText(self.history.error)

    def select_session(self):
        s=self.selected(self.sessions_table,self._sessions)
        if not s:
            self._set_plain_text_if_changed(self.details,'这个范围内还没有学习记录。开始一轮专注后，会自动保存。')
            self.refresh_summary();self.refresh_behaviors();return
        lines=[s['task'],f"开始：{display_time(s['started_at'])}    结束：{display_time(s['ended_at'])}",
            f"实际投入：{duration_text(s['elapsed'])}    暂停：{s['pause_count']} 次    状态：{STATE_LABELS.get(s['status'],s['status'])}"]
        events=self.history.reminders(session_id=s['id'])
        if not events:lines.append('本轮没有视觉提醒记录。')
        for event in reversed(events):
            lines.append(f"{display_time(event['created_at'])}  {KIND_LABELS.get(event['kind'],event['kind'])} · {RESPONSE_LABELS.get(event['response'],'尚未回应')}")
        if s['status']=='interrupted':lines.append('上次运行意外中断，用时保留到最后一次自动保存。')
        self._set_plain_text_if_changed(self.details,'\n'.join(lines))
        self.refresh_summary();self.refresh_behaviors()

    def select_reminder(self):
        event=self.selected(self.reminders_table,self._reminders)
        visible_index=0
        for key,button in self.response_buttons.items():
            allowed=bool(event and response_allowed(event['kind'],key))
            button.setVisible(allowed)
            self.response_layout.removeWidget(button)
            if allowed:
                self.response_layout.addWidget(button,visible_index//4,visible_index%4);visible_index+=1
            button.setEnabled(bool(event and event['response'] is None and
                allowed and (key=='false_positive' or self.can_control(event))))
        if event:
            prefix='示例体验，回应不会改变真实提醒设置。\n' if event['source']=='example' else ''
            self.reminder_detail.setText(prefix+event['text']+'\n'+RESPONSE_LABELS.get(event['response'],'尚未回应'))
        else:self.reminder_detail.setText('这个范围内还没有提醒。可以发送示例提醒体验。')

    def respond_selected(self,response):
        event=self.selected(self.reminders_table,self._reminders)
        if event:self.response_requested.emit(event['id'],response)

    def summary_selection(self):
        scope=self.summary_scope.currentData()
        if scope=='day':return scope,self.summary_date.date().toString('yyyy-MM-dd')
        session=self.selected(self.sessions_table,self._sessions)
        return scope,session['id'] if session and session['kind']=='focus' else None

    def update_summary_buttons(self,*args):
        _,target=self.summary_selection()
        available=self.summary_service is not None and target is not None
        self.open_file.setEnabled(available and self.summary_scope.currentData()=='session')
        self.open_folder.setEnabled(self.open_file.isEnabled())
        self.copy_markdown.setEnabled(available)
        self.summary_ai.setEnabled(bool(available and self.ai_consent.isChecked() and not self.summary_service.client.busy))
        self.save_note_button.setEnabled(available);self.summary_local.setEnabled(available)

    def refresh_summary(self,*args):
        if not hasattr(self,'summary_text'):return
        scope,target=self.summary_selection();self.summary_date.setEnabled(scope=='day');self.update_summary_buttons()
        if self.summary_service is None:
            self._set_plain_text_if_changed(self.summary_text,'学习小结将在应用的学习记录入口中提供。');return
        if target is None:
            self._markdown=''
            self._set_plain_text_if_changed(self.summary_text,'从左侧选择一轮学习，或切换为按日期汇总。')
            self._set_plain_text_if_changed(self.summary_sources,'');return
        record=self.summary_service.ensure(scope,target)
        if not record:return
        if self._summary_target!=(scope,target):
            self.self_note.setPlainText(self.history.note(scope,target));self._summary_target=(scope,target)
            self.ai_consent.setChecked(False)
        if scope=='session':
            markdown=render_session_markdown(record)
        else:
            markdown=record['local_text'].replace('\n','\n\n')
            if record['ai_status']=='complete':markdown+='\n\n'+record['ai_text']
        if record['ai_status'] in {'pending','stale','failed'}:
            markdown+='\n\n'+{'pending':'正在生成复盘…','stale':'统计已更新，可重新生成复盘。',
                                'failed':'AI 复盘未生成，请检查模型配置。'}[record['ai_status']]
        if self._markdown!=markdown:
            self._markdown=markdown
            if scope=='session':self.summary_text.setMarkdown(markdown.split('---\n',2)[-1])
            else:self.summary_text.setPlainText(markdown)
        sources=['关联问答（中断回答仅保留记录，不作为复盘依据）：']
        for index,turn in enumerate(record['facts']['chats'],1):
            state={'complete':'已完整回答','pending':'正在回答','stopped':'回答中断','error':'生成失败'}.get(turn['status'],'未完整回答')
            sources.extend(['',f"问答 {index} · {display_time(turn['created_at'])} · {state}",turn['question']+' · 不保存问答原文'])
        if not record['facts']['chats']:sources.append('这个范围没有关联对话。')
        sources.extend(['',f"统计依据：{len(record['facts']['source_behavior_ids'])} 个行为片段，具体起止时间见“行为时间线”。",
            '数字来自本地统计；事件不等于情绪或专注程度。'])
        self._set_plain_text_if_changed(self.summary_sources,'\n'.join(sources));self.update_summary_buttons()

    def generate_ai_summary(self):
        scope,target=self.summary_selection()
        if self.summary_service is not None and target:
            self.summary_service.request_ai(scope,target,consent=self.ai_consent.isChecked())
            self.ai_consent.setChecked(False)
            self.update_summary_buttons()

    def save_summary_note(self):
        scope,target=self.summary_selection()
        if target and self.history.save_note(scope,target,self.self_note.toPlainText()):
            if scope=='session' and self.summary_service is not None:self.summary_service.consolidate(target)
            self.refresh_summary();self.message.setText('补充已保存，本地小结已更新。')

    def refresh_behaviors(self):
        if not hasattr(self,'behavior_table'):return
        current=self.selected(self.behavior_table,self._behaviors);session=self.selected(self.sessions_table,self._sessions)
        events=self.history.behaviors(session_id=session['id']) if session else []
        self._behaviors = [event for event in events if event['kind'] not in WORKSTATION_KINDS or event['duration'] > 0]
        if self.behavior_filter.currentData() == 'workstation':
            self._behaviors = [event for event in self._behaviors if event['kind'] in WORKSTATION_KINDS]
            self.behavior_hint.setText('显示所选轮次的在位、离位和无法判断时段。未观测时长可在学习小结查看。')
        else:
            self.behavior_hint.setText('显示所选轮次的行为片段，包括工位状态与其他行为。')
        self.fill(self.behavior_table,self._behaviors,lambda b:[display_time(b['started_at']),display_time(b['ended_at']),
            BEHAVIOR_LABELS['unknown'] if b['kind']=='away' and b['feedback']=='false_positive' else BEHAVIOR_LABELS.get(b['kind'],b['kind']),
            duration_text(b['duration']),
            '进行中' if b['status']=='ongoing' else '已结束',RESPONSE_LABELS.get(b['feedback'],'未确认')],current['id'] if current else None)
        self.select_behavior()

    def select_behavior(self):
        event=self.selected(self.behavior_table,self._behaviors)
        if not self._behaviors:
            self.behavior_detail.setText('所选轮次暂无记录。')
        else:
            evidence = event['evidence'] if event else None
            reason = ''
            if isinstance(evidence, dict):
                if event['kind'] in WORKSTATION_KINDS:
                    reason = evidence.get('reason', '')
                elif event['kind'] in {'confused', 'distracted'}:
                    cues = '、'.join(evidence.get('reasons') or ())
                    basis = evidence.get('basis', '')
                    reason = f'线索：{cues}（{basis}）' if cues and basis else (cues or basis)
            if event and event['kind'] == 'away' and event['feedback'] == 'false_positive':
                reason = '原判定为离位，已标记为误报。'
            self.behavior_detail.setText(reason)
        for key,button in self.behavior_buttons.items():
            valid=bool(event and event['kind'] not in {'presence','unknown'})
            if key=='research':valid=bool(event and event['kind'] in {'phone','distracted'})
            elif key=='thinking':valid=bool(event and event['kind'] in {'care','confused'})
            elif key=='paper':valid=bool(event and event['kind']=='head_down')
            button.setEnabled(valid)

    def correct_selected_behavior(self,feedback):
        event=self.selected(self.behavior_table,self._behaviors)
        if event and self.history.correct_behavior(event['id'],feedback):
            self.refresh_behaviors();self.refresh_summary();self.message.setText('行为标记已保存，小结统计已更新。')

    def reveal_reminder(self,event_id):
        self.period.setCurrentIndex(0);self.refresh_data();self.tabs.setCurrentIndex(1);self.detail_tabs.setCurrentIndex(1)
        for index,event in enumerate(self._reminders):
            if event['id']==event_id:self.reminders_table.selectRow(index);break

    def showEvent(self,event):self.refresh_data();self.timer.start()
    def hideEvent(self,event):self.timer.stop()
    def closeEvent(self,event):self.hide();event.ignore()


class SessionCard(QDialog):
    """Modeless end-of-round note, bound to a specific completed session."""
    timing_submitted = Signal(str)

    def __init__(self, service, record, parent=None, *, encouragement=''):
        super().__init__(parent, Qt.WindowType.Tool | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle('本轮学习总结')
        self.setObjectName('panel')
        self.service, self.target = service, record['target']
        facts = record['facts']
        self.tag = facts.get('self_tag','')
        layout = QVBoxLayout(self)
        title = QLabel(f"{facts['tasks'][0]['task']} · {duration_text(facts['study_seconds'])}")
        title.setTextFormat(Qt.TextFormat.PlainText)
        title.setWordWrap(True)
        title.setObjectName('sectionTitle')
        layout.addWidget(title)
        if encouragement:
            line = QLabel(encouragement)
            line.setObjectName('muted')
            line.setWordWrap(True)
            layout.addWidget(line)
        visual = facts['visual']
        rhythm = ('可观测在位 ' + duration_text(visual['presence']) if visual['known_seconds']
                  else '本轮按计时记录，未使用在位估算。')
        layout.addWidget(QLabel(rhythm))
        tags = QHBoxLayout()
        self.tags = {}
        for label in ('推进顺利','有卡点待续','有点累了'):
            button = QPushButton(label)
            button.setCheckable(True)
            button.setChecked(label==self.tag)
            button.clicked.connect(lambda _, tag=label:self.choose(tag))
            tags.addWidget(button)
            self.tags[label] = button
        layout.addLayout(tags)
        self.note = QLineEdit(service.history.note('session',self.target))
        self.note.setMaxLength(500)
        self.note.setPlaceholderText('可选，记下进展或下次要解决的卡点')
        self.note.returnPressed.connect(self.save_and_close)
        layout.addWidget(self.note)
        self.timing_row = QWidget()
        review = QHBoxLayout(self.timing_row)
        review.setContentsMargins(0, 0, 0, 0)
        self.timing_title = QLabel()
        review.addWidget(self.timing_title, 1)
        self.timing = QComboBox()
        self.timing.addItem('暂不评价', '')
        for code, label in TIMING_RATINGS.items():
            self.timing.addItem(label, code)
        self.timing.setMinimumWidth(135)
        review.addWidget(self.timing)
        layout.addWidget(self.timing_row)
        self.timing_row.hide()
        self.consent = QCheckBox('允许所选模型处理本轮任务、自评与摘要')
        self.consent.setToolTip('本地模型还可读取本次运行的问答。云端仅附问答目录。')
        layout.addWidget(self.consent)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        service.status_changed.connect(self.status.setText)
        actions = QHBoxLayout()
        self.ai = QPushButton('生成 AI 复盘')
        self.ai.setEnabled(False)
        self.consent.toggled.connect(self.ai.setEnabled)
        self.ai.clicked.connect(self.generate)
        self.open_file = QPushButton('打开本地总结')
        self.open_file.clicked.connect(self.open_report)
        self.skip = QPushButton('跳过')
        self.skip.clicked.connect(self.close)
        self.save = QPushButton('保存')
        self.save.setObjectName('primary')
        self.save.clicked.connect(self.save_and_close)
        for button in (self.open_file,self.ai,self.skip,self.save):
            button.setAutoDefault(False)
            actions.addWidget(button)
        layout.addLayout(actions)
        self.resize(460,230)

    def ask_timing(self, label, destination):
        self.timing_title.setText(label + '的时机')
        self.timing.setAccessibleName(self.timing_title.text())
        self.timing_row.setToolTip('选填，点击“保存”后写入' + destination + '。不会发给复盘模型。')
        self.timing_row.show()

    def choose(self,tag):
        self.tag = tag
        for label,button in self.tags.items():
            button.setChecked(tag==label)

    def persist(self):
        return self.service.save_assessment(self.target,self.tag,self.note.text())

    def open_report(self):
        if self.persist():
            self.service.open_report(self.target)

    def generate(self):
        if self.consent.isChecked() and self.persist():
            self.consent.setChecked(False)
            self.service.request_ai('session',self.target,consent=True)

    def save_and_close(self):
        if self.persist():
            if not self.timing_row.isHidden() and self.timing.currentData():
                self.timing_submitted.emit(self.timing.currentData())
            self.close()
