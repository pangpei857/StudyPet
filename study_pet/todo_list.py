"""Grouped task checklist shared by the companion center and the quick popup."""
from datetime import datetime
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QCheckBox, QFrame, QHBoxLayout, QLabel, QMenu, QPushButton,
    QScrollArea, QSizePolicy, QVBoxLayout, QWidget)

from .history import LOCAL_ZONE
from .schedule import clock_label


class _TodoCheckBox(QCheckBox):
    """Draw a visible indicator on the translucent popup across Windows themes."""

    def __init__(self, title, done, parent):
        super().__init__(parent)
        self.setFixedSize(28, 28)
        action = '恢复为未完成' if done else '标记完成'
        self.setChecked(done)
        self.setAccessibleName(f'{action}：{title}')
        self.setToolTip(action)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def hitButton(self, pos):
        return self.rect().contains(pos)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        accent = QColor('#81958A' if self.isChecked() else '#507662')
        painter.setPen(QPen(accent, 2))
        painter.setBrush(accent if self.isChecked() else QColor('#FFFFFF'))
        painter.drawRoundedRect(5, 5, 18, 18, 3, 3)
        if self.isChecked():
            painter.setPen(QPen(QColor('#FFFFFF'), 2))
            painter.drawLine(9, 14, 13, 18)
            painter.drawLine(13, 18, 20, 10)
        if self.hasFocus():
            painter.setPen(QPen(accent, 1, Qt.PenStyle.DotLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(1, 1, 26, 26, 4, 4)



class TodoList(QScrollArea):
    toggle_requested = Signal(str, str, bool)
    focus_requested = Signal(str)
    edit_requested = Signal(str)
    delete_requested = Signal(str, str)

    def __init__(self, compact=False):
        super().__init__()
        self.compact = compact
        self.expanded = True
        self.limits = {'open': 40, 'done': 40}
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setObjectName('taskList')
        self.setStyleSheet("""
            QScrollArea#taskList, QWidget#listBody { background: transparent; border: 0; }
            QFrame#taskGroup { background: #FFFFFF; border: 1px solid #E8E1D1; border-radius: 14px; }
            QLabel#section, QPushButton#section { color: #5C4319; font-size: 13.5px; font-weight: 700;
                text-align: left; background: transparent; border: 0; padding: 6px 2px; }
            QPushButton#section:hover { color: #3D735D; }
            QLabel#taskTitle { color: #2B2A26; font-size: 14px; font-weight: 600; }
            QLabel#doneTitle { color: #8A867C; font-size: 13.5px; text-decoration: line-through; }
            QLabel#detail, QLabel#empty { color: #7C786E; font-size: 12px; }
            QLabel#late { color: #B44835; font-size: 12px; font-weight: 600; }
            QPushButton#taskAction { border: 0; border-radius: 7px; background: transparent; padding: 4px 8px; color: #6B5D45; font-size: 12px; font-weight: 600; }
            QPushButton#taskAction:hover { background: #F5EDDA; color: #4A330F; }
            QScrollBar:vertical { background: transparent; width: 7px; margin: 4px 1px; }
            QScrollBar::handle:vertical { background: #D9D1C0; border-radius: 3px; min-height: 24px; }
            QScrollBar::handle:vertical:hover { background: #BFB59F; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { height: 0; background: transparent; }
        """)
        body = QWidget()
        body.setObjectName('listBody')
        self.groups = QVBoxLayout(body)
        self.groups.setContentsMargins(6, 6, 6, 6)
        self.groups.setSpacing(8)
        self.groups.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.setWidget(body)

    def set_items(self, rows, now, *, done_only=False):
        self.rows = rows
        self.now = now.astimezone(LOCAL_ZONE)
        self.done_only = done_only
        self.render()

    def render(self):
        while self.groups.count():
            old = self.groups.takeAt(0).widget()
            old.hide()
            old.deleteLater()
        if not self.done_only:
            self.add_group('open', '未完成')
        self.add_group('done', '已完成')

    def add_group(self, status, caption):
        rows = [r for r in self.rows if r['status'] == status]
        group = QFrame()
        group.setObjectName('taskGroup')
        group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        layout = QVBoxLayout(group)
        layout.setContentsMargins(12, 6, 12, 8)
        layout.setSpacing(0)
        done = status == 'done'
        heading = f'{caption}  ·  {len(rows)}'
        if done:
            header = QPushButton()
            header.setCheckable(True)
            header.setChecked(self.expanded)
            header.setText(('▾  ' if self.expanded else '▸  ') + heading)
            header.setAccessibleName(heading)
            header.clicked.connect(self.toggle_section)
        else:
            header = QLabel(heading)
        header.setObjectName('section')
        layout.addWidget(header)
        self.groups.addWidget(group)
        if done and not self.expanded:
            return
        if not rows:
            label = QLabel('暂无已完成事项' if done else '当前没有待完成事项')
            label.setObjectName('empty')
            label.setContentsMargins(2, 4, 0, 6)
            layout.addWidget(label)
        for row in rows[:self.limits[status]]:
            layout.addWidget(self.make_row(row, done))
        if len(rows) > self.limits[status]:
            more = QPushButton(f'再显示 {min(40, len(rows) - self.limits[status])} 项')
            more.setObjectName('taskAction')
            more.clicked.connect(lambda: self.show_more(status))
            layout.addWidget(more)

    def toggle_section(self, expanded):
        self.expanded = expanded
        self.render()

    def show_more(self, status):
        self.limits[status] += 40
        self.render()

    def make_row(self, row, done):
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(5)
        title, key = row['title'], row['id']
        check = _TodoCheckBox(title, done, widget)
        check.clicked.connect(lambda checked: self.toggle_requested.emit(key, title, checked))
        layout.addWidget(check)
        label = QLabel(title)
        label.setObjectName('doneTitle' if done else 'taskTitle')
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        label.setToolTip(title)
        text = QVBoxLayout()
        text.setSpacing(2)
        text.addWidget(label)
        layout.addLayout(text, 1)

        raw = row['start_at'] or row['due_at']
        when = datetime.fromisoformat(raw).astimezone(LOCAL_ZONE) if raw else None
        details = []
        if when:
            day = '今天' if when.date() == self.now.date() else when.strftime('%m-%d')
            details.append(('日程 ' if row['kind'] == 'event' else '截止 ') + day + ' ' + clock_label(when))
            if not self.compact:
                minutes = row['remind_before_minutes']
                details.append(f'提前 {minutes} 分钟提醒' if minutes else '到点提醒')
        if row['repeat_rule'] != 'none':
            repeat_label = {'daily': '每天', 'weekly': '每周'}.get(row['repeat_rule'])
            if repeat_label:
                details.append(repeat_label)
        if details:
            meta = QLabel(' · '.join(details))
            meta.setObjectName('late' if when and when < self.now and not done else 'detail')
            (text if self.compact else layout).addWidget(meta)
        if self.compact and not done:
            focus = QPushButton('专注')
            focus.setObjectName('taskAction')
            focus.clicked.connect(lambda: self.focus_requested.emit(title))
            layout.addWidget(focus)
        more = QPushButton('×' if self.compact else '···')
        more.setObjectName('taskAction')
        more.setAccessibleName(('删除' if self.compact else '操作') + '：' + title)
        if self.compact:
            more.clicked.connect(lambda: self.delete_requested.emit(key, title))
        else:
            menu = QMenu(more)
            menu.addAction('编辑', lambda: self.edit_requested.emit(key))
            if not done:
                menu.addAction('送到专注面板', lambda: self.focus_requested.emit(title))
            menu.addAction('删除', lambda: self.delete_requested.emit(key, title))
            more.clicked.connect(lambda: menu.popup(more.mapToGlobal(more.rect().bottomLeft())))
        layout.addWidget(more)
        return widget
