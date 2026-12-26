"""A self-contained, local study step. Showing or changing it never sends chat."""
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from .support_dialogue import card_text, short_topic
from .support_policy import STRATEGIES


class SupportCard(QFrame):
    rated = Signal(str, str, str)  # event, method, evaluation
    changed = Signal(str)
    closed = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName('supportCard')
        self.setStyleSheet("""
            QFrame#supportCard { background:#F0F7F2; border:1px solid #BFDACA; border-radius:12px; }
            QFrame#supportCard QLabel#method { color:#285A45; font-size:14px; font-weight:700; }
            QFrame#supportCard QLabel#note { color:#516B5F; font-size:12px; }
            QFrame#supportCard QLabel#step { color:#253D31; font-size:14px; }
            QFrame#supportCard QPushButton { padding:5px 10px; font-size:13px; border-radius:8px;
                border:1px solid #BBD2C3; background:white; color:#2E5945; }
            QFrame#supportCard QPushButton:hover { background:#DCEDE1; }
            QFrame#supportCard QPushButton#useful { background:#386B54; color:white; border-color:#386B54; }
            QFrame#supportCard QPushButton#useful:hover { background:#295740; }
            QFrame#supportCard QPushButton#close { padding:2px 6px; border:0; background:transparent; }
            QFrame#supportCard QPushButton#close:hover { background:#DCEDE1; }
        """)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 9, 14, 11)
        outer.setSpacing(7)
        head = QHBoxLayout()
        self.title = QLabel()
        self.title.setObjectName('method')
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        head.addWidget(self.title, 1)
        note = QLabel('本机提示 · 未发送')
        note.setObjectName('note')
        head.addWidget(note)
        self.dismiss = QPushButton('收起')
        self.dismiss.setObjectName('close')
        self.dismiss.setToolTip('收起提示，保留你编辑过的草稿')
        self.dismiss.clicked.connect(self.finish)
        head.addWidget(self.dismiss)
        outer.addLayout(head)
        self.step = QLabel()
        self.step.setObjectName('step')
        self.step.setTextFormat(Qt.TextFormat.PlainText)
        self.step.setWordWrap(True)
        self.step.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        outer.addWidget(self.step)
        buttons = QHBoxLayout()
        buttons.setSpacing(7)
        self.useful = QPushButton('有用，我来试')
        self.useful.setObjectName('useful')
        self.useful.clicked.connect(self.accept_step)
        self.alternate = QPushButton('没帮上，换一种')
        self.alternate.clicked.connect(self.try_another)
        self.listen = QPushButton('先听我说')
        self.listen.clicked.connect(lambda: self.display('hint' if self.method == 'listen' else 'listen'))
        for button in (self.useful, self.alternate, self.listen):
            buttons.addWidget(button)
        buttons.addStretch()
        for button in self.findChildren(QPushButton):
            button.setCursor(Qt.CursorShape.PointingHandCursor)
        outer.addLayout(buttons)
        self.method = self.task = self.event_id = ''
        self.hide()

    def start(self, method, task, event_id=''):
        self.event_id = event_id
        self.task = task
        self.display(method)
        self.show()

    def display(self, method):
        self.method = method
        topic = short_topic(self.task, 13)
        self.title.setText(STRATEGIES[method] + ('  ·  ' + topic if topic else ''))
        self.step.setText(card_text(method, self.task))
        listening = method == 'listen'
        self.useful.setText('有用，先到这里' if listening else '有用，我来试')
        self.listen.setText('给个提示' if listening else '先听我说')
        self.alternate.setVisible(not listening)
        self.changed.emit(method)

    def try_another(self):
        self.rated.emit(self.event_id, self.method, 'unhelpful')
        self.display({'hint': 'check', 'check': 'refocus', 'refocus': 'hint'}[self.method])

    def accept_step(self):
        self.rated.emit(self.event_id, self.method, 'helpful')
        self.finish()

    def finish(self):
        if self.isHidden():
            return
        self.hide()
        self.method = self.task = self.event_id = ''
        self.closed.emit()
