"""Lightweight floating quick-chat and quick-todo popups anchored beside the desktop pet."""


from PySide6.QtCore import QPoint, QSize, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .cat_animation import pet_icon
from .chat_core import MAX_INPUT, action_label
from .chat_ui import ChatComposer
from .todo_list import TodoList


_CARD_STYLE = """
QFrame#quickCard {
    background: #FAF6EC;
    border: 1.5px solid #DECAA0;
    border-radius: 16px;
}
QLabel#quickTitle {
    font-size: 14px;
    font-weight: 700;
    color: #563D14;
    background: transparent;
}
QLabel#quickCount {
    background: #FCEBBE;
    color: #6B4B14;
    border-radius: 9px;
    padding: 1px 8px;
    font-size: 11px;
    font-weight: 700;
}
QLabel#quickHint {
    color: #77756B;
    font-size: 11.5px;
    background: transparent;
}
QFrame#quickBanner {
    background: #FDF3D4;
    border: 1px solid #E7D29A;
    border-radius: 10px;
}
QFrame#todoRow {
    background: #FFFFFF;
    border: 1px solid #E8E1D1;
    border-radius: 10px;
}
QFrame#todoRow:hover {
    border-color: #D4BA7B;
    background: #FFFDF8;
}
QPushButton#quickIconBtn {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 4px 8px;
    color: #6D5E43;
    font-size: 12px;
    font-weight: 500;
}
QPushButton#quickIconBtn:hover {
    background: #F1E7CF;
    border-color: #DFCFA6;
    color: #4A3410;
}
QPushButton#quickChip {
    background: #FBF0CE;
    color: #5E4519;
    border: 1px solid #E2CA88;
    border-radius: 8px;
    padding: 4px 9px;
    font-size: 12px;
    font-weight: 500;
}
QPushButton#quickChip:hover {
    background: #FCE39A;
    border-color: #D6B152;
}
QPushButton#quickChip:disabled {
    background: #EFECE2;
    color: #9E9B91;
    border-color: #DFDCD2;
}
QTextBrowser#quickTranscript {
    background: #FFFFFF;
    border: 1px solid #E7DFCE;
    border-radius: 12px;
    padding: 6px;
}
QPlainTextEdit#quickComposer {
    background: #FFFFFF;
    border: 1px solid #DDD6C5;
    border-radius: 10px;
    padding: 7px 9px;
}
QPlainTextEdit#quickComposer:focus {
    border-color: #4E8B73;
}
QScrollBar:vertical {
    background: transparent;
    width: 7px;
    margin: 4px 1px;
}
QScrollBar::handle:vertical {
    background: #D9D1C0;
    border-radius: 3px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover {
    background: #BFB59F;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    height: 0;
    background: transparent;
}
"""


class _FloatingCard(QWidget):
    """Draggable, Escape-dismissible floating card that positions cleanly next to the pet."""

    def __init__(self, title, width, height):
        super().__init__()
        self.setWindowTitle(title)
        self.setWindowIcon(pet_icon())
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.resize(width, height)
        self._drag_origin = None
        self._window_origin = None

        shell = QVBoxLayout(self)
        shell.setContentsMargins(0, 0, 0, 0)
        self.card = QFrame(self)
        self.card.setObjectName('quickCard')
        self.card.setStyleSheet(_CARD_STYLE)
        shell.addWidget(self.card)

        self.body = QVBoxLayout(self.card)
        self.body.setContentsMargins(12, 10, 12, 12)
        self.body.setSpacing(8)

        self.header_widget = QWidget(self.card)
        self.header_widget.setCursor(Qt.CursorShape.OpenHandCursor)
        self.header_layout = QHBoxLayout(self.header_widget)
        self.header_layout.setContentsMargins(0, 0, 0, 0)
        self.header_layout.setSpacing(6)
        self.body.addWidget(self.header_widget)

        self._esc = QShortcut(QKeySequence('Escape'), self)
        self._esc.activated.connect(self.hide)

    def sync_topmost(self, topmost):
        was_visible = self.isVisible()
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, bool(topmost))
        if was_visible:
            self.show()

    def position_near(self, pet):
        screen = pet.screen() or QApplication.primaryScreen()
        if screen is None:
            screens = QApplication.screens()
            screen = screens[0] if screens else None
        if screen is None:
            return
        area = screen.availableGeometry()
        gap = 12
        left_x = pet.x() - self.width() - gap
        right_x = pet.x() + pet.width() + gap
        if left_x >= area.left() + 8:
            x = left_x
        elif right_x + self.width() <= area.right() - 8:
            x = right_x
        else:
            x = max(area.left() + 8, min(left_x, area.right() - self.width() - 8))
        target_y = pet.y() + pet.height() - self.height()
        y = max(area.top() + 8, min(target_y, area.bottom() - self.height() - 8))
        self.move(int(x), int(y))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            header_rect = self.header_widget.geometry().translated(self.card.pos())
            if header_rect.contains(event.position().toPoint()):
                self._drag_origin = event.globalPosition().toPoint()
                self._window_origin = self.pos()
                self.header_widget.setCursor(Qt.CursorShape.ClosedHandCursor)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_origin is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            delta = event.globalPosition().toPoint() - self._drag_origin
            target = self._window_origin + delta
            screen = QApplication.screenAt(target + QPoint(self.width() // 2, self.height() // 2)) or QApplication.primaryScreen()
            if screen is None:
                self.move(target)
                event.accept()
                return
            area = screen.availableGeometry()
            x = max(area.left(), min(target.x(), max(area.left(), area.right() - self.width() + 1)))
            y = max(area.top(), min(target.y(), max(area.top(), area.bottom() - self.height() + 1)))
            self.move(x, y)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._drag_origin is not None:
            self._drag_origin = None
            self.header_widget.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class QuickChatPopup(_FloatingCard):
    """Minimal floating chat card synchronized with ChatPanel."""

    open_full_requested = Signal()
    open_config_requested = Signal()

    def __init__(self, chat_panel):
        super().__init__('猫咪 · 快速聊天', 384, 468)
        self.chat_panel = chat_panel

        icon = QLabel()
        icon.setPixmap(pet_icon().pixmap(QSize(22, 22)))
        self.header_layout.addWidget(icon)
        title = QLabel('和猫咪聊两句')
        title.setObjectName('quickTitle')
        self.header_layout.addWidget(title)
        self.header_layout.addStretch()

        self.new_button = QPushButton('新对话')
        self.new_button.setObjectName('quickIconBtn')
        self.new_button.setToolTip('开始新对话')
        self.new_button.clicked.connect(self._new_conversation)
        self.header_layout.addWidget(self.new_button)

        self.expand_button = QPushButton('完整面板')
        self.expand_button.setObjectName('quickIconBtn')
        self.expand_button.setToolTip('打开完整聊天、历史与模型配置')
        self.expand_button.clicked.connect(self._open_full)
        self.header_layout.addWidget(self.expand_button)

        self.close_button = QPushButton('×')
        self.close_button.setObjectName('quickIconBtn')
        self.close_button.setToolTip('收起 (Esc)')
        self.close_button.clicked.connect(self.hide)
        self.header_layout.addWidget(self.close_button)

        self.key_banner = QFrame(self.card)
        self.key_banner.setObjectName('quickBanner')
        banner_layout = QHBoxLayout(self.key_banner)
        banner_layout.setContentsMargins(8, 5, 8, 5)
        banner_layout.setSpacing(6)
        banner_text = QLabel('当前为离线陪伴模式（聊天 / 待办 / 提醒 / 专注均可用）')
        banner_text.setObjectName('quickHint')
        banner_text.setWordWrap(True)
        banner_layout.addWidget(banner_text, 1)
        self.config_button = QPushButton('接入 AI')
        self.config_button.setObjectName('quickChip')
        self.config_button.clicked.connect(self._open_config)
        banner_layout.addWidget(self.config_button)
        self.body.addWidget(self.key_banner)

        self.transcript = QTextBrowser(self.card)
        self.transcript.setObjectName('quickTranscript')
        self.transcript.setOpenLinks(False)
        self.transcript.setOpenExternalLinks(False)
        self.body.addWidget(self.transcript, 1)
        self.invitation = QLabel()
        self.invitation.setObjectName('quickHint')
        self.invitation.setTextFormat(Qt.TextFormat.PlainText)
        self.invitation.setWordWrap(True)
        self.invitation.hide()
        self.body.addWidget(self.invitation)
        self.casual_turn = None

        self.receipt_area = QWidget(self.card)
        self.receipt_layout = QVBoxLayout(self.receipt_area)
        self.receipt_layout.setContentsMargins(0, 0, 0, 0)
        self.receipt_layout.setSpacing(4)
        self.receipt_area.hide()
        self.body.addWidget(self.receipt_area)

        self.action_area = QWidget(self.card)
        self.action_layout = QVBoxLayout(self.action_area)
        self.action_layout.setContentsMargins(0, 0, 0, 0)
        self.action_layout.setSpacing(4)
        self.action_area.hide()
        self.body.addWidget(self.action_area)

        self.status_label = QLabel('')
        self.status_label.setObjectName('quickHint')
        self.status_label.setWordWrap(True)
        self.status_label.setTextFormat(Qt.TextFormat.PlainText)
        self.status_label.hide()
        self.body.addWidget(self.status_label)

        input_row = QHBoxLayout()
        input_row.setSpacing(6)
        self.composer = ChatComposer('聊两句，Enter 发送，Shift+Enter 换行…')
        self.composer.setObjectName('quickComposer')
        self.composer.setMinimumHeight(44)
        self.composer.setMaximumHeight(86)
        self.composer.textChanged.connect(self._update_send_button)
        self.composer.send_requested.connect(self.submit)
        input_row.addWidget(self.composer, 1)

        self.send_button = QPushButton('发送')
        self.send_button.setObjectName('primary')
        self.send_button.setMinimumSize(64, 44)
        self.send_button.clicked.connect(self._on_send_clicked)
        input_row.addWidget(self.send_button)
        self.body.addLayout(input_row)

        self._ctrl_send = QShortcut(QKeySequence('Ctrl+Return'), self.composer)
        self._ctrl_send.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._ctrl_send.activated.connect(self.submit)

        self.chat_panel.state_changed.connect(self._on_panel_state_changed)
        self.sync_from_panel()

    def _on_panel_state_changed(self):
        if self.isVisible():
            self.sync_from_panel()

    def showEvent(self, event):
        super().showEvent(event)
        self.sync_from_panel()

    def _new_conversation(self):
        self.end_invitation()
        self.chat_panel.new_conversation()
        self.composer.setFocus()

    def _open_full(self):
        self.hide()
        self.open_full_requested.emit()

    def _open_config(self):
        self.hide()
        self.open_config_requested.emit()

    def invite(self, question):
        if self.composer.toPlainText().strip():
            return
        self.casual_turn = 0
        self.invitation.setText(question)
        self.invitation.show()

    def end_invitation(self):
        self.casual_turn = None
        self.invitation.hide()

    def hideEvent(self, event):
        self.end_invitation()
        super().hideEvent(event)

    def _on_send_clicked(self):
        if self.chat_panel.client.busy:
            self.chat_panel.client.stop()
        else:
            self.submit()

    def submit(self):
        if self.chat_panel.client.busy:
            return False
        text = self.composer.toPlainText().strip()
        if not text:
            return False
        if len(text) > MAX_INPUT:
            self.status_label.setText(f'最多输入 {MAX_INPUT} 字。')
            self.status_label.show()
            return False
        ok = self.chat_panel.send_text(text, purpose='chat', from_quick=True)
        if ok:
            self.composer.clear()
            if self.casual_turn is not None:
                self.invitation.hide()
                self.casual_turn += 1
                if self.casual_turn >= 3:
                    self.end_invitation()
        self.sync_from_panel()
        return ok

    def _update_send_button(self):
        busy = self.chat_panel.client.busy
        length = len(self.composer.toPlainText().strip())
        if busy:
            self.send_button.setText('停止')
            self.send_button.setEnabled(True)
        else:
            self.send_button.setText('发送')
            self.send_button.setEnabled(0 < length <= MAX_INPUT)
        self.composer.setReadOnly(busy)
        self.new_button.setEnabled(not busy)

    def sync_from_panel(self):
        scroll = self.transcript.verticalScrollBar()
        previous = scroll.value()
        near_bottom = previous >= scroll.maximum() - 30
        self.transcript.setHtml(self.chat_panel.transcript_html(compact=True))
        if near_bottom:
            scroll.setValue(scroll.maximum())
        else:
            scroll.setValue(previous)

        self.key_banner.setVisible(not self.chat_panel.has_model_ready())

        while self.receipt_layout.count():
            child = self.receipt_layout.takeAt(0).widget()
            if child is not None:
                child.deleteLater()
        _, receipts = self.chat_panel.latest_receipts()
        for receipt in receipts:
            undone = bool(receipt.get('undone'))
            row = QFrame(self.receipt_area)
            row.setStyleSheet(
                'QFrame{background:#F0F2EC;border:1px solid #D8DDD3;border-radius:8px;}'
                if undone
                else 'QFrame{background:#EAF5EC;border:1px solid #BEDBC4;border-radius:8px;}'
            )
            rl = QHBoxLayout(row)
            rl.setContentsMargins(7, 3, 5, 3)
            rl.setSpacing(6)
            lbl = QLabel(('↩ 已撤销：' if undone else '✓ ') + receipt['label'])
            lbl.setTextFormat(Qt.TextFormat.PlainText)
            lbl.setWordWrap(True)
            lbl.setStyleSheet(
                'border:0;background:transparent;font-size:11px;color:'
                + ('#7A8580;' if undone else '#2F5C3B;')
            )
            rl.addWidget(lbl, 1)
            if self.chat_panel.undo_executor:
                undo_btn = QPushButton('已撤销' if undone else '撤销')
                undo_btn.setObjectName('quickChip')
                undo_btn.setEnabled(not undone)
                undo_btn.clicked.connect(
                    lambda checked=False, r=receipt: self.chat_panel.undo_receipt(r)
                )
                rl.addWidget(undo_btn)
            self.receipt_layout.addWidget(row)
        self.receipt_area.setVisible(bool(receipts))

        while self.action_layout.count():
            child = self.action_layout.takeAt(0).widget()
            if child is not None:
                child.deleteLater()
        turn_id, items = self.chat_panel.latest_actions()
        for index, action, used in items:
            btn = QPushButton(action_label(action))
            btn.setObjectName('quickChip')
            btn.setEnabled(not used)
            key = (turn_id, index)
            btn.clicked.connect(lambda checked=False, a=action, k=key: self.chat_panel.request_action(a, k))
            self.action_layout.addWidget(btn)
        self.action_area.setVisible(bool(turn_id and items))

        status = self.chat_panel.status.text().strip()
        quiet_defaults = {
            '回答已保存。',
            '新对话准备好了。',
            '日常聊天可在“模型配置”连接 DeepSeek。',
            '先在“模型配置”填写DeepSeek API Key，再开始对话。',
        }
        if status and status not in quiet_defaults:
            self.status_label.setText(status)
            self.status_label.show()
        else:
            self.status_label.hide()

        self._update_send_button()


class QuickTodoPopup(_FloatingCard):
    """Compact floating checklist for quick desk todo capture and one-click completion."""

    open_full_requested = Signal()
    focus_requested = Signal(str, int)
    item_changed = Signal(str, str)

    def __init__(self, schedule, clock=None):
        super().__init__('猫咪 · 今日待办', 356, 428)
        self.schedule = schedule
        self.clock = clock or schedule.clock

        icon = QLabel()
        icon.setPixmap(pet_icon().pixmap(QSize(22, 22)))
        self.header_layout.addWidget(icon)
        title = QLabel('待办与日程')
        title.setObjectName('quickTitle')
        self.header_layout.addWidget(title)
        self.count_label = QLabel('0')
        self.count_label.setObjectName('quickCount')
        self.header_layout.addWidget(self.count_label)
        self.header_layout.addStretch()

        self.manage_button = QPushButton('完整管理')
        self.manage_button.setObjectName('quickIconBtn')
        self.manage_button.setToolTip('设置具体提醒时间、重复规则或查看已完成')
        self.manage_button.clicked.connect(self._open_full)
        self.header_layout.addWidget(self.manage_button)

        self.close_button = QPushButton('×')
        self.close_button.setObjectName('quickIconBtn')
        self.close_button.setToolTip('收起 (Esc)')
        self.close_button.clicked.connect(self.hide)
        self.header_layout.addWidget(self.close_button)

        add_row = QHBoxLayout()
        add_row.setSpacing(6)
        self.input = QLineEdit(self.card)
        self.input.setPlaceholderText('记一条待办，回车直接添加…')
        self.input.setMaxLength(80)
        self.input.returnPressed.connect(self.add_item)
        add_row.addWidget(self.input, 1)

        self.add_button = QPushButton('添加')
        self.add_button.setObjectName('primary')
        self.add_button.clicked.connect(self.add_item)
        add_row.addWidget(self.add_button)
        self.body.addLayout(add_row)

        self.checklist = TodoList(compact=True)
        self.checklist.toggle_requested.connect(self._toggle_item)
        self.checklist.focus_requested.connect(lambda title: self.focus_requested.emit(title, 25))
        self.checklist.delete_requested.connect(self._delete_item)
        self.body.addWidget(self.checklist, 1)

        self.status_label = QLabel('')
        self.status_label.setObjectName('quickHint')
        self.status_label.setWordWrap(True)
        self.status_label.hide()
        self.body.addWidget(self.status_label)

        self.refresh_data()

    def _open_full(self):
        self.hide()
        self.open_full_requested.emit()

    def add_item(self):
        title = ' '.join(self.input.text().split())
        if not title:
            return False
        key = self.schedule.add('todo', title, source='quick_todo')
        if not key:
            self.status_label.setText('添加失败，请检查标题长度。')
            self.status_label.show()
            return False
        self.input.clear()
        self.status_label.setText('已添加：' + title)
        self.status_label.show()
        self.refresh_data()
        self.item_changed.emit('add', title)
        return True

    def _toggle_item(self, item_id, title, checked):
        if checked:
            self._complete_item(item_id, title)
        elif self.schedule.reopen(item_id):
            self.status_label.setText('已恢复：' + title)
            self.status_label.show()
            self.refresh_data()
            self.item_changed.emit('reopen', title)
        else:
            self.refresh_data()

    def _complete_item(self, item_id, title):
        next_id = self.schedule.complete(item_id)
        if next_id:
            extra = '（已生成下一次重复安排）' if next_id != item_id else ''
            self.status_label.setText('已完成：' + title + extra)
            self.status_label.show()
            self.refresh_data()
            self.item_changed.emit('complete', title)

    def _delete_item(self, item_id, title):
        if self.schedule.delete(item_id):
            self.status_label.setText('已删除：' + title)
            self.status_label.show()
            self.refresh_data()
            self.item_changed.emit('delete', title)

    def refresh_data(self):
        rows = self.schedule.checklist_items()
        self.count_label.setText(str(sum(row['status'] == 'open' for row in rows)))
        self.checklist.set_items(rows, self.clock())
