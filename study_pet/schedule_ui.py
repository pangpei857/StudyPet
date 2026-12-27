"""Compact local schedule editor inside Companion Center."""
from datetime import datetime
from PySide6.QtCore import Qt,QDateTime,QTime,Signal
from PySide6.QtWidgets import (QCheckBox,QComboBox,QDateTimeEdit,QDialog,QDialogButtonBox,
    QFormLayout,QFrame,QHBoxLayout,QLabel,QLineEdit,QMessageBox,QPushButton,
    QVBoxLayout,QWidget)
from .history import LOCAL_ZONE
from .todo_list import TodoList
from .camera_ui import TimeSpinBox


def _next_hour():
    value = QDateTime.currentDateTime().addSecs(3600)
    value.setTime(QTime(value.time().hour(), value.time().minute()))
    return value


def _edited_time(editor, original):
    value = editor.dateTime().toPython().replace(tzinfo=LOCAL_ZONE, microsecond=0)
    if original:
        # A title-only edit must not truncate the original subsecond deadline.
        previous = datetime.fromisoformat(original).astimezone(LOCAL_ZONE)
        if previous.replace(microsecond=0) == value:
            return previous
    return value


class SchedulePanel(QWidget):
    focus_requested=Signal(str,int)
    reminders_changed=Signal(bool)
    schedule_changed=Signal(str,str)

    def __init__(self,schedule,reminders_enabled=True):
        super().__init__();self.schedule=schedule;self.setWindowTitle('待办与日程');self.setObjectName('panel')
        layout=QVBoxLayout(self);layout.setContentsMargins(16,14,16,14);layout.setSpacing(12)
        top=QHBoxLayout();top.setSpacing(10)
        title = QLabel('待办清单')
        title.setObjectName('title')
        top.addWidget(title)
        self.filter=QComboBox()
        for text,key in [('全部事项','all'),('今天','today'),('近 7 天','week'),('无日期待办','undated'),('已完成','done')]:self.filter.addItem(text,key)
        self.filter.currentIndexChanged.connect(self.refresh_data);top.addWidget(self.filter);top.addStretch()
        self.reminders=QCheckBox('允许日程到点提醒');self.reminders.setChecked(reminders_enabled)
        self.reminders.toggled.connect(self.reminders_changed);top.addWidget(self.reminders)
        refresh=QPushButton('刷新');refresh.setCursor(Qt.CursorShape.PointingHandCursor);refresh.clicked.connect(self.refresh_data);top.addWidget(refresh);layout.addLayout(top)
        add_card=QFrame();add_card.setObjectName('card')
        add_box=QVBoxLayout(add_card);add_box.setContentsMargins(14,12,14,12);add_box.setSpacing(10)
        row1=QHBoxLayout();row1.setSpacing(8)
        self.kind=QComboBox();self.kind.addItems(['待办','日程']);self.kind.setMinimumWidth(86);row1.addWidget(self.kind)
        self.title_edit=QLineEdit();self.title_edit.setPlaceholderText('要做什么？输入后按回车或点击添加…');row1.addWidget(self.title_edit,1)
        button=QPushButton('添加');button.setObjectName('primary');button.setMinimumWidth(82);button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.clicked.connect(self.add_item);row1.addWidget(button)
        add_box.addLayout(row1)
        row2=QHBoxLayout();row2.setSpacing(10)
        self.timed=QCheckBox('设置时间');self.timed.setChecked(False);row2.addWidget(self.timed)
        self.when=QDateTimeEdit();self.when.setCalendarPopup(True);self.when.setDisplayFormat('yyyy-MM-dd HH:mm')
        self.when.setDateTime(_next_hour());self.when.setEnabled(False)
        self.timed.toggled.connect(self.when.setEnabled);row2.addWidget(self.when)
        self.minutes=TimeSpinBox();self.minutes.setRange(0,1440);self.minutes.setSuffix(' 分钟前');self.minutes.setMinimumWidth(138);row2.addWidget(self.minutes)
        self.kind.currentIndexChanged.connect(lambda i:self.minutes.setValue(15 if i else 0))
        self.repeat=QComboBox()
        for label,rule in [('不重复','none'),('每天','daily'),('每周','weekly')]:self.repeat.addItem(label,rule)
        row2.addWidget(self.repeat);row2.addStretch()
        add_box.addLayout(row2)
        layout.addWidget(add_card)
        self.checklist = TodoList()
        self.checklist.toggle_requested.connect(self.set_completed)
        self.checklist.edit_requested.connect(self.edit_item)
        self.checklist.delete_requested.connect(self.delete_item)
        self.checklist.focus_requested.connect(lambda title: self.focus_requested.emit(title, 25))
        layout.addWidget(self.checklist, 1)
        self.title_edit.returnPressed.connect(self.add_item)
        self.refresh_data()

    def refresh_data(self, *args):
        key = self.filter.currentData()
        self.checklist.set_items(self.schedule.checklist_items(key), self.schedule.clock(), done_only=key == 'done')

    def add_item(self):
        kind='event' if self.kind.currentIndex() else 'todo'
        when=self.when.dateTime().toPython().replace(tzinfo=LOCAL_ZONE) if self.timed.isChecked() else None
        title=self.title_edit.text().strip()
        key=self.schedule.add(kind,title,start_at=when if kind=='event' else None,
            due_at=when if kind=='todo' else None,remind_before_minutes=self.minutes.value(),
            repeat_rule=self.repeat.currentData())
        if not key:QMessageBox.warning(self,'无法添加','请填写标题；日程还需要勾选并设置时间。');return
        if self.filter.currentData() == 'done':
            self.filter.setCurrentIndex(0)
        self.title_edit.clear();self.refresh_data();self.schedule_changed.emit('add',title)

    def set_completed(self, key, title, checked):
        saved = self.schedule.complete(key) if checked else self.schedule.reopen(key)
        self.refresh_data()
        if saved:
            self.schedule_changed.emit('complete' if checked else 'reopen', title)

    def edit_item(self, key):
        r=self.schedule.item(key)
        if not r:return
        dialog=QDialog(self);dialog.setWindowTitle('编辑安排');dialog.setObjectName('panel');dialog.setMinimumWidth(420)
        form=QFormLayout(dialog);form.setContentsMargins(18,16,18,16);form.setSpacing(10)
        title=QLineEdit(r['title']);title.setMaxLength(80);form.addRow('标题',title)
        notes=QLineEdit(r['notes']);notes.setMaxLength(300);form.addRow('备注',notes)
        timed=QCheckBox('设置时间');timed.setChecked(bool(r['start_at'] or r['due_at']));form.addRow('',timed)
        when=QDateTimeEdit();when.setCalendarPopup(True);when.setDisplayFormat('yyyy-MM-dd HH:mm:ss')
        if r['start_at'] or r['due_at']:
            when.setDateTime(datetime.fromisoformat(r['start_at'] or r['due_at']).astimezone(LOCAL_ZONE).replace(tzinfo=None))
        else:when.setDateTime(_next_hour())
        when.setEnabled(timed.isChecked());timed.toggled.connect(when.setEnabled);form.addRow('开始 / 截止',when)
        end_timed=QCheckBox('设置结束时间');end_timed.setChecked(bool(r['end_at']))
        form.addRow('',end_timed)
        end=QDateTimeEdit();end.setCalendarPopup(True);end.setDisplayFormat('yyyy-MM-dd HH:mm:ss')
        end.setDateTime(datetime.fromisoformat(r['end_at']).astimezone(LOCAL_ZONE).replace(tzinfo=None)
                        if r['end_at'] else when.dateTime().addSecs(3600))
        end.setEnabled(end_timed.isChecked())
        end_timed.toggled.connect(end.setEnabled);form.addRow('结束',end)
        is_event = r['kind']=='event'
        form.setRowVisible(end_timed, is_event)
        form.setRowVisible(end, is_event)
        minutes=TimeSpinBox();minutes.setRange(0,1440);minutes.setValue(r['remind_before_minutes']);minutes.setSuffix(' 分钟前')
        form.addRow('提前提醒',minutes)
        repeat=QComboBox()
        for label,rule in [('不重复','none'),('每天','daily'),('每周','weekly')]:repeat.addItem(label,rule)
        repeat.setCurrentIndex({'none':0,'daily':1,'weekly':2}.get(r['repeat_rule'],0));form.addRow('重复',repeat)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept);buttons.rejected.connect(dialog.reject);form.addRow(buttons)
        if dialog.exec()!=QDialog.DialogCode.Accepted:return
        value=_edited_time(when,r['start_at'] or r['due_at']) if timed.isChecked() else None
        fields={'title':title.text(),'notes':notes.text(),'remind_before_minutes':minutes.value(),
                'repeat_rule':repeat.currentData(),
                'start_at':value if r['kind']=='event' else None,
                'end_at':_edited_time(end,r['end_at']) if r['kind']=='event' and end_timed.isChecked() else None,
                'due_at':value if r['kind']=='todo' else None}
        if not self.schedule.update(r['id'],**fields):QMessageBox.warning(self,'无法保存','标题或时间无效。')
        else:self.schedule_changed.emit('edit',title.text().strip())
        self.refresh_data()

    def delete_item(self, key, title):
        if QMessageBox.question(self, '删除安排', f'删除“{title}”？',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes:
            if self.schedule.delete(key):
                self.refresh_data()
                self.schedule_changed.emit('delete', title)
