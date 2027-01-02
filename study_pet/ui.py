import random
from threading import Event, Thread
from uuid import uuid4
import time
import numpy as np
from PySide6.QtCore import QEasingCurve, QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import QActionGroup, QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF, QShortcut, QKeySequence
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QFileDialog, QFrame, QHBoxLayout,
    QLabel, QLineEdit, QMenu, QMessageBox, QProxyStyle, QPushButton, QScrollArea, QStyle, QStyleFactory,
    QSystemTrayIcon, QTabWidget, QVBoxLayout, QWidget)

from .camera_ui import TimeSpinBox
from .cat_animation import animations as cat_animations, peek_sprites, pet_icon
from .pikachu import PetCanvas, ACTION_LABELS
from .focus import FocusSession, Status
from .storage import Store
from .perception import FeedbackEvent,ReminderGate,VisionSettings
from .history import parse,local_day,response_allowed
from .music_core import MusicState,MusicVisibility
from .music_ui import MusicCard
from .music_service import MusicController
from .proactive import ProactiveCoach
from .care_reflection import CareContext, CareReflection, ImplicitCueContext
from .care_delivery import CareDelivery
from .company_delivery import CompanyDelivery
from .daily_company import BUTTONS, CHOICES
from .care_strategy import CareTiming, MODE_LABELS, SighEvidence
from .support_memory import SupportMemory
from .support_policy import CHAT_PROTECTION_SECONDS
from .long_term_memory import LongTermMemory
from .persona_profile import PersonaProfile
from .memory_extractor import MemoryExtractor
from .schedule import ScheduleStore,display as schedule_display,local_time as schedule_local_time
from .chat_core import validate_action
from .chat_tools import ChatToolRunner
from .activity_sensing import DesktopActivityTracker, probe_desktop_activity
from .state_estimator import MultimodalStateEstimator
from .companion_state import CompanionStateMachine,ENCOURAGEMENTS


STYLE = """
QWidget {
    font-family: 'Microsoft YaHei UI', 'Microsoft YaHei', 'Segoe UI';
    color: #2B2A26;
    font-size: 13px;
}
QWidget#panel, QDialog {
    background: #F8F5EC;
}
QFrame#card {
    background: #FFFFFF;
    border: 1px solid #E8E1D1;
    border-radius: 14px;
}
QFrame#softCard {
    background: #F3EFE3;
    border: 1px solid #E7DFCC;
    border-radius: 12px;
}
QLabel {
    background: transparent;
}
QLabel#title {
    font-size: 22px;
    font-weight: 700;
    color: #5C4116;
}
QLabel#sectionTitle {
    font-size: 15px;
    font-weight: 700;
    color: #4D3B1E;
}
QLabel#muted {
    color: #7B796F;
    font-size: 12px;
}
QLabel#question {
    font-size: 14px;
    font-weight: 600;
    color: #3E392E;
}
QLabel#pillBadge {
    background: #ECF5F0;
    color: #2E644E;
    border: 1px solid #C6DFD3;
    border-radius: 11px;
    padding: 4px 11px;
    font-size: 12px;
    font-weight: 600;
}
QLabel#warmPill {
    background: #FDF1CA;
    color: #6B4C16;
    border: 1px solid #E8CF87;
    border-radius: 11px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 600;
}
QLabel#statusBox {
    background: #F7F4EA;
    border: 1px solid #EAE3D3;
    border-radius: 10px;
    padding: 8px 11px;
    color: #5B5950;
    font-size: 12px;
}
QTabWidget::pane {
    border: 0;
    background: #F8F5EC;
    margin-top: 2px;
}
QTabWidget#mainTabs::pane {
    border-top: 1px solid #E8E1D1;
    background: #F8F5EC;
    margin-top: 0;
}
QTabBar {
    background: transparent;
}
QTabWidget#mainTabs > QTabBar {
    background: transparent;
    padding: 6px 18px 0 18px;
}
QTabBar::tab {
    background: transparent;
    color: #746B5A;
    border: 1px solid transparent;
    border-radius: 9px;
    padding: 7px 18px;
    margin: 4px 4px 6px 0;
    font-size: 13px;
    font-weight: 600;
}
QTabBar::tab:hover {
    background: #EFE9D9;
    color: #4A3718;
}
QTabBar::tab:selected {
    background: #FFFFFF;
    color: #5C4116;
    border-color: #E2D6B8;
}
QTabWidget#mainTabs > QTabBar::tab {
    padding: 8px 22px;
    font-size: 14px;
    border-radius: 10px;
    margin: 4px 6px 8px 0;
}
QTabWidget#mainTabs > QTabBar::tab:selected {
    background: #FDF0C6;
    color: #563B11;
    border: 1px solid #E4C46B;
}
QLineEdit, QPlainTextEdit, QTextBrowser {
    background: #FFFFFF;
    border: 1px solid #DDD6C5;
    border-radius: 10px;
    padding: 6px 11px;
    selection-background-color: #FCE9B0;
    selection-color: #3E2B0D;
}
QLineEdit:focus, QPlainTextEdit:focus, QTextBrowser:focus {
    border-color: #4E8B73;
}
QLineEdit:disabled, QPlainTextEdit:disabled {
    background: #F2EFE6;
    color: #8A877D;
}
QPushButton {
    background: #FFFFFF;
    color: #32302A;
    border: 1px solid #DFD8C6;
    border-radius: 10px;
    padding: 8px 14px;
    font-weight: 500;
}
QPushButton:hover {
    background: #FBF6E8;
    border-color: #D4BE86;
    color: #4C3612;
}
QPushButton:pressed {
    background: #F5E8C2;
    border-color: #C9AD64;
}
QPushButton:checked {
    background: #FDF0C4;
    border-color: #DAB658;
    color: #5E4212;
    font-weight: 600;
}
QPushButton:disabled {
    color: #A8A59B;
    background: #F2EFE7;
    border-color: #E6E1D5;
}
QPushButton#primary {
    background: #EBB93E;
    color: #4A330F;
    border: 1px solid #DBA628;
    font-weight: 700;
}
QPushButton#primary:hover {
    background: #E2AE2D;
    border-color: #CE991C;
    color: #3F2B0C;
}
QPushButton#primary:pressed {
    background: #D5A020;
}
QPushButton#primary:disabled {
    background: #ECE8DC;
    border-color: #E2DDD0;
    color: #A6A398;
}
QPushButton#textButton {
    border: 0;
    background: transparent;
    color: #4C7765;
    padding: 6px 12px;
    border-radius: 8px;
    font-weight: 600;
}
QPushButton#textButton:hover {
    background: #ECF4EF;
    color: #325C4B;
}
QPushButton#textButton:disabled {
    color: #A7ADA9;
    background: transparent;
}
QComboBox QAbstractItemView {
    background: #FFFFFF;
    border: 1px solid #DDD6C5;
    border-radius: 8px;
    padding: 4px;
    selection-background-color: #FDF0C4;
    selection-color: #4A330F;
    outline: 0;
}
QSpinBox, QDoubleSpinBox, QDateEdit, QDateTimeEdit {
    border: 1px solid #DDD6C5;
    background: #FFFFFF;
    border-radius: 9px;
    padding: 6px 9px;
    min-height: 22px;
    selection-background-color: #FCE9B0;
    selection-color: #3E2B0D;
}
QSpinBox:focus, QDoubleSpinBox:focus, QDateEdit:focus, QDateTimeEdit:focus {
    border-color: #4E8B73;
}
QSpinBox QLineEdit, QDoubleSpinBox QLineEdit, QDateEdit QLineEdit, QDateTimeEdit QLineEdit {
    border: 0;
    padding: 0;
    border-radius: 0;
    background: transparent;
}
QSpinBox:disabled, QDoubleSpinBox:disabled, QDateEdit:disabled, QDateTimeEdit:disabled {
    background: #F2EFE6;
    color: #8A877D;
}
QCheckBox {
    spacing: 8px;
    color: #33312B;
}
QCheckBox:disabled {
    color: #9D9A90;
}
QGroupBox {
    background: #FFFFFF;
    border: 1px solid #E8E1D1;
    border-radius: 14px;
    margin-top: 12px;
    padding: 16px 14px 12px 14px;
    font-weight: 700;
    color: #5A4119;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 14px;
    top: 2px;
    padding: 0 8px;
    background: #F8F5EC;
    border-radius: 5px;
}
QTableWidget, QListWidget {
    background: #FFFFFF;
    alternate-background-color: #FCFBF6;
    border: 1px solid #E5DFD0;
    border-radius: 12px;
    gridline-color: #F1ECE0;
    selection-background-color: #FDF0C4;
    selection-color: #4A330F;
    outline: 0;
}
QListWidget {
    padding: 4px;
}
QListWidget::item {
    padding: 8px 10px;
    border-radius: 8px;
    margin: 1px 0;
}
QListWidget::item:hover {
    background: #F7F2E4;
}
QListWidget::item:selected {
    background: #FDF0C4;
    color: #543B12;
    font-weight: 600;
}
QHeaderView::section {
    background: #F4EFE2;
    color: #65502B;
    border: 0;
    border-right: 1px solid #EAE3D2;
    border-bottom: 1px solid #E5DFD0;
    padding: 7px 10px;
    font-weight: 600;
    font-size: 12px;
}
QHeaderView::section:last {
    border-right: 0;
}
QScrollArea {
    border: 0;
    background: transparent;
}
QScrollBar:vertical {
    background: transparent;
    width: 8px;
    margin: 4px 1px;
}
QScrollBar::handle:vertical {
    background: #D9D1C0;
    border-radius: 4px;
    min-height: 28px;
}
QScrollBar::handle:vertical:hover {
    background: #BFB59F;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    height: 0;
    background: transparent;
}
QScrollBar:horizontal {
    background: transparent;
    height: 8px;
    margin: 1px 4px;
}
QScrollBar::handle:horizontal {
    background: #D9D1C0;
    border-radius: 4px;
    min-width: 28px;
}
QScrollBar::handle:horizontal:hover {
    background: #BFB59F;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
    width: 0;
    background: transparent;
}
QProgressBar {
    background: #EFEAD9;
    border: 1px solid #E2D9C4;
    border-radius: 8px;
    text-align: center;
    color: #543B12;
    font-weight: 600;
    min-height: 20px;
}
QProgressBar::chunk {
    background: #4E8B73;
    border-radius: 7px;
}
QMenu {
    background: #FFFDF7;
    border: 1px solid #E2D9C4;
    border-radius: 10px;
    padding: 6px;
}
QMenu::item {
    padding: 7px 24px 7px 12px;
    border-radius: 6px;
    color: #302E28;
}
QMenu::item:selected {
    background: #FDF0C4;
    color: #543B12;
}
QMenu::separator {
    height: 1px;
    background: #ECE5D5;
    margin: 4px 8px;
}
QToolTip {
    background: #3B352B;
    color: #FFFDF7;
    border: 1px solid #594F3F;
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 12px;
}
"""


class WarmStudioStyle(QProxyStyle):
    """Crisp antialiased vector checkboxes and combo boxes on top of Qt Fusion."""

    def __init__(self):
        super().__init__(QStyleFactory.create('Fusion'))

    def sizeFromContents(self, content_type, option, size, widget=None):
        result = super().sizeFromContents(content_type, option, size, widget)
        if content_type == QStyle.ContentsType.CT_ComboBox:
            result.setHeight(max(result.height(), 36))
            result.setWidth(result.width() + 14)
        return result

    def subControlRect(self, cc, opt, sc, widget=None):
        if cc == QStyle.ComplexControl.CC_ComboBox:
            r = opt.rect
            arrow_w = 26
            if sc == QStyle.SubControl.SC_ComboBoxArrow:
                return QRect(r.right() - arrow_w, r.top() + 1, arrow_w, max(1, r.height() - 2))
            if sc == QStyle.SubControl.SC_ComboBoxEditField:
                return QRect(r.left() + 10, r.top() + 2, max(1, r.width() - arrow_w - 14), max(1, r.height() - 4))
            if sc == QStyle.SubControl.SC_ComboBoxFrame:
                return r
        return super().subControlRect(cc, opt, sc, widget)

    def drawComplexControl(self, control, option, painter, widget=None):
        if control == QStyle.ComplexControl.CC_ComboBox:
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            rect = QRectF(option.rect).adjusted(0.75, 0.75, -0.75, -0.75)
            enabled = bool(option.state & QStyle.StateFlag.State_Enabled)
            hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
            focused = bool(option.state & QStyle.StateFlag.State_HasFocus)
            bg = QColor('#FFFFFF' if enabled else '#F2EFE6')
            border = QColor('#4E8B73' if focused and enabled else '#C9B583' if hovered and enabled else '#DDD6C5')
            clip = QPainterPath()
            clip.addRoundedRect(rect, 9.0, 9.0)
            painter.save()
            painter.setClipPath(clip)
            painter.fillRect(rect, bg)
            arrow_x = rect.right() - 26.0
            painter.fillRect(QRectF(arrow_x, rect.top(), 26.0, rect.height()),
                             QColor('#FBF8EF' if enabled else '#ECE8DD'))
            painter.setPen(QPen(QColor('#ECE6D8'), 1.0))
            painter.drawLine(QPointF(arrow_x, rect.top() + 2), QPointF(arrow_x, rect.bottom() - 2))
            painter.restore()
            painter.setPen(QPen(border, 1.1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(clip)
            cx = arrow_x + 13.0
            cy = rect.center().y()
            arrow_color = QColor('#786644' if enabled else '#B5AFA0')
            painter.setPen(QPen(arrow_color, 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.drawLine(QPointF(cx - 4.0, cy - 1.8), QPointF(cx, cy + 2.4))
            painter.drawLine(QPointF(cx, cy + 2.4), QPointF(cx + 4.0, cy - 1.8))
            painter.restore()
            return
        super().drawComplexControl(control, option, painter, widget)

    def drawPrimitive(self, element, option, painter, widget=None):
        if element == QStyle.PrimitiveElement.PE_IndicatorArrowDown:
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            enabled = bool(option.state & QStyle.StateFlag.State_Enabled)
            color = QColor('#786644' if enabled else '#B5AFA0')
            pen = QPen(color, 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            cx = option.rect.center().x()
            cy = option.rect.center().y()
            painter.drawLine(QPointF(cx - 4.0, cy - 1.8), QPointF(cx, cy + 2.4))
            painter.drawLine(QPointF(cx, cy + 2.4), QPointF(cx + 4.0, cy - 1.8))
            painter.restore()
            return
        if element == QStyle.PrimitiveElement.PE_IndicatorCheckBox:
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            r = QRectF(option.rect).adjusted(1.5, 1.5, -1.5, -1.5)
            side = min(r.width(), r.height())
            box = QRectF(r.center().x() - side / 2, r.center().y() - side / 2, side, side)
            enabled = bool(option.state & QStyle.StateFlag.State_Enabled)
            checked = bool(option.state & QStyle.StateFlag.State_On)
            hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
            if checked:
                fill = QColor('#4E8B73' if enabled else '#A5B9B0')
                painter.setPen(QPen(fill, 1.4))
                painter.setBrush(fill)
                painter.drawRoundedRect(box, 4.2, 4.2)
                pen = QPen(QColor('#FFFFFF'), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
                painter.setPen(pen)
                x0, y0, w, h = box.x(), box.y(), box.width(), box.height()
                painter.drawLine(QPointF(x0 + w * 0.24, y0 + h * 0.53), QPointF(x0 + w * 0.43, y0 + h * 0.72))
                painter.drawLine(QPointF(x0 + w * 0.43, y0 + h * 0.72), QPointF(x0 + w * 0.77, y0 + h * 0.30))
            else:
                border = QColor('#4E8B73' if hovered and enabled else '#C4BBA6' if enabled else '#DDD8CB')
                fill = QColor('#FFFFFF' if enabled else '#F2EFE6')
                painter.setPen(QPen(border, 1.5))
                painter.setBrush(fill)
                painter.drawRoundedRect(box, 4.2, 4.2)
            painter.restore()
            return
        super().drawPrimitive(element, option, painter, widget)


def apply_theme(app):
    """Apply the unified Warm Ivory & Honey Studio theme to a QApplication."""
    from PySide6.QtGui import QPalette
    app.setStyle(WarmStudioStyle())
    palette = app.palette()
    palette.setColor(QPalette.ColorRole.Window, QColor('#F8F5EC'))
    palette.setColor(QPalette.ColorRole.Base, QColor('#FFFFFF'))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor('#FCFBF6'))
    palette.setColor(QPalette.ColorRole.Highlight, QColor('#EBB93E'))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor('#432E0D'))
    palette.setColor(QPalette.ColorRole.Link, QColor('#3E7B64'))
    app.setPalette(palette)
    app.setStyleSheet(STYLE)
    font = QFont('Microsoft YaHei UI', 10)
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    app.setFont(font)


def safe_available_geometry(widget=None, point=None):
    screen = None
    if point is not None:
        screen = QApplication.screenAt(point)
    if screen is None and widget is not None:
        screen = widget.screen()
    if screen is None:
        screen = QApplication.primaryScreen()
    if screen is None:
        screens = QApplication.screens()
        screen = screens[0] if screens else None
    return screen.availableGeometry() if screen is not None else QRect(0, 0, 1280, 720)


class Bubble(QWidget):
    dismissed=Signal()
    hover_changed=Signal(bool)
    response_requested=Signal(str,str)
    def __init__(self, parent):
        super().__init__(parent)
        self.label=QLabel(self)
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        self.label.setWordWrap(True)
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setStyleSheet("color:#40504A; font-size:13px; background:transparent;")
        self.close_button=QPushButton("×",self)
        self.close_button.setAccessibleName("关闭气泡")
        self.close_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_button.clicked.connect(self.dismissed)
        self.reminder_id=None;self.reminder_kind=None;self.strategy=''
        self.actions=QWidget(self);self.action_buttons={}
        for key,title in [('research','我在查资料'),('false_positive','这次识别错了'),('snooze','稍后提醒'),
                          ('rest_now','休息 5 分钟'),('later','再学 10 分钟'),('dismiss','这次先不用'),
                          ('help','帮我拆一步'),('thinking','我在思考'),('paper','我在看书写题'),
                          ('talk','先听我说'),('refocus','回到目标'),('helpful','有帮助'),('downgrade_silent','改为无声'),('schedule_done','标记已完成'),
                          ('schedule_snooze','10分钟后再问'),('schedule_focus','开始这项专注'),
                          ('schedule_ack','知道了'), *BUTTONS.items()]:
            button=QPushButton(title,self.actions);button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda checked=False,k=key:self.respond(k))
            self.action_buttons[key]=button
        self.actions.hide()
        self.factor=1.;self.raw_text='';self.hovering=False;self._style_scale=None

    def respond(self,response):
        if self.reminder_id:self.response_requested.emit(self.reminder_id,response)

    def set_actions(self,reminder=None,strategy=''):
        self.strategy=strategy
        self.action_buttons['help'].setText({'check':'给个自检题','refocus':'回到目标'}.get(strategy,'帮我拆一步'))
        self.action_buttons['refocus'].setText({'check':'给个自检题','hint':'帮我拆一步'}.get(strategy,'回到目标'))
        self.reminder_id,self.reminder_kind=reminder if reminder else (None,None)
        self.actions.setVisible(bool(self.reminder_id))
        visible={key for row in self.action_rows() for key in row}
        for key,button in self.action_buttons.items():button.setVisible(key in visible)

    def action_rows(self):
        if self.reminder_kind=='daily_company':
            return [CHOICES[self.strategy], ('pass','quiet_day')]
        if self.reminder_kind in {'sneeze','cough','hydrate'}:return [('helpful','downgrade_silent'),('false_positive','snooze')]
        if self.reminder_kind=='schedule_due':return [('schedule_focus',),('schedule_done','schedule_snooze'),('schedule_ack',)]
        if self.reminder_kind=='break_due':return [('rest_now',),('later','dismiss'),('downgrade_silent',)]
        if self.reminder_kind in {'care','sigh','confused'}:
            first=('talk','help') if self.strategy=='listen' else ('help','talk')
            return [first,('thinking','snooze'),('false_positive','downgrade_silent')]
        if self.reminder_kind=='distracted':
            first=('rest_now','refocus') if self.strategy=='rest' else ('refocus','rest_now')
            return [first,('research','snooze'),('false_positive','downgrade_silent')]
        if self.reminder_kind=='head_down':return [('paper','downgrade_silent'),('false_positive','snooze')]
        if self.reminder_kind=='phone':return [('research','refocus'),('false_positive','snooze'),('downgrade_silent',)]
        return [('false_positive','snooze')]

    def actions_height(self):
        if not self.reminder_id:return 0
        row=max(26,round(29*self.factor))
        count=len(self.action_rows())
        return row*count+5*(count-1)

    def set_message(self,text):
        self.raw_text=str(text).strip()[:2000]
        self.label.setToolTip(self.raw_text)

    def prepare(self,width,factor):
        self.set_scale(factor)
        metrics=self.label.fontMetrics();pad=max(12,round(17*factor))
        widest=max((metrics.horizontalAdvance(part) for part in self.raw_text.split('\n')),default=0)
        self.preferred_width=(width if self.reminder_id else
            min(width,max(round(145*factor),widest+2*pad+round(12*factor))))
        available=max(40,self.preferred_width-2*pad)
        lines=[];line=''
        for char in self.raw_text:
            if char=='\n':lines.append(line);line=''
            elif metrics.horizontalAdvance(line+char)>available and line:
                lines.append(line);line=char
            else:line+=char
        lines.append(line)
        if len(lines)>6:
            lines=lines[:6]
            while lines[-1] and metrics.horizontalAdvance(lines[-1]+'…')>available:lines[-1]=lines[-1][:-1]
            lines[-1]+='…'
        self.label.setText('\n'.join(lines))
        self._compact_text=not self.reminder_id and len(lines)==1 and bool(self.raw_text)
        self.close_button.setVisible(not self._compact_text)
        return max(round(72*factor),self.header_height()+len(lines)*metrics.lineSpacing()+20+self.actions_height()+(8 if self.reminder_id else 0))

    def header_height(self):return max(24,round(24*self.factor))

    def set_scale(self,factor):
        self.factor=factor
        if self._style_scale==factor:return
        self._style_scale=factor
        self.label.setStyleSheet(f"color:#4E3A1B;font-size:{max(12,min(20,round(13*factor)))}px;font-weight:500;background:transparent;")
        self.label.ensurePolished()
        self.close_button.setStyleSheet(
            f"QPushButton{{border:0;background:transparent;color:#B09A6A;font-size:{round(15*factor)}px;border-radius:{round(10*factor)}px;padding:0;}} "
            f"QPushButton:hover{{background:#F4E8C6;color:#5A4016;}}")
        btn_radius = max(7, round(8 * factor))
        btn_font = max(11, min(17, round(12 * factor)))
        self.actions.setStyleSheet(
            f'QPushButton{{background:#FAF3DF;color:#5A421A;border:1px solid #E5D29E;border-radius:{btn_radius}px;padding:2px 6px;font-size:{btn_font}px;font-weight:500;}} '
            f'QPushButton:hover{{background:#FCE49C;border-color:#D8B659;color:#46300E;}} '
            f'QPushButton:pressed{{background:#F3D278;}}')
        self.layout_contents()

    def layout_contents(self):
        pad=max(12,round(17*self.factor))
        header=self.header_height()
        extra=self.actions_height()+(8 if self.reminder_id else 0)
        if getattr(self,'_compact_text',False):
            self.label.setGeometry(pad,3,self.width()-2*pad,max(1,self.height()-20))
        else:
            self.label.setGeometry(pad,header,self.width()-2*pad,max(1,self.height()-header-20-extra))
        self.actions.setGeometry(pad,self.height()-18-self.actions_height(),self.width()-2*pad,self.actions_height())
        row=max(26,round(29*self.factor));half=(self.actions.width()-6)//2
        for button in self.action_buttons.values():button.setGeometry(0,0,self.actions.width(),row)
        for index,keys in enumerate(self.action_rows()):
            y=index*(row+5)
            if len(keys)==1:self.action_buttons[keys[0]].setGeometry(0,y,self.actions.width(),row)
            else:
                self.action_buttons[keys[0]].setGeometry(0,y,half,row)
                self.action_buttons[keys[1]].setGeometry(half+6,y,self.actions.width()-half-6,row)
        side=max(21,round(20*self.factor))
        self.close_button.setGeometry(self.width()-side-5,2,side,side)

    def resizeEvent(self, event):
        self.layout_contents()

    def enterEvent(self,event):
        self.hovering=True;self.hover_changed.emit(True)

    def leaveEvent(self,event):
        self.hovering=False;self.hover_changed.emit(False)

    def mousePressEvent(self,event):
        if getattr(self,'_compact_text',False):self.dismissed.emit()
        else:super().mousePressEvent(event)

    def paintEvent(self, event):
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing)
        body_rect = QRectF(3, 2, self.width() - 6, self.height() - 18)
        body = QPainterPath()
        body.addRoundedRect(body_rect, 16, 16)
        cx = self.width() / 2.0
        bottom = body_rect.bottom()
        tail = QPainterPath()
        tail.addPolygon(QPolygonF([
            QPointF(cx - 9, bottom - 2),
            QPointF(cx, self.height() - 3),
            QPointF(cx + 9, bottom - 2),
        ]))
        tail.closeSubpath()
        unified = body.united(tail)
        # Subtle warm drop shadow halo for depth against any desktop wallpaper.
        p.setPen(QPen(QColor(92, 65, 22, 24), 4))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(unified.translated(0, 1.2))
        p.setPen(QPen(QColor("#E3CFA0"), 1.2))
        p.setBrush(QColor(255, 253, 245, 248))
        p.drawPath(unified)


class _PetDockBar(QWidget):
    """Frosted warm-ivory capsule dock neatly positioned beneath the cat's paws."""

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(2.0, 1.0, self.width() - 4.0, self.height() - 4.0)
        radius = rect.height() / 2.0
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        p.setPen(QPen(QColor(72, 50, 16, 28), 3.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path.translated(0, 1.3))
        p.setPen(QPen(QColor("#DFC58B"), 1.2))
        p.setBrush(QColor(255, 252, 243, 248))
        p.drawPath(path)


class PetWindow(QWidget):
    open_panel = Signal()
    open_chat = Signal()
    open_quick_chat = Signal()
    open_quick_todo = Signal()
    play_requested = Signal()
    touched = Signal(str)
    pause_requested = Signal()
    quit_requested = Signal()
    position_changed = Signal()
    scale_changed = Signal(int)
    reminder_response=Signal(str,str)
    music_command=Signal(str,str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("猫咪 · 桌面伙伴")
        self.setWindowIcon(pet_icon())
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.NoDropShadowWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.scale_percent=100;self.menu=None
        self.desktop_play = None
        self.bubbles_enabled=True;self.position_locked=False;self._layout_ready=False;self._paused_bubble_time=0
        self.edge_dock_enabled=True;self.dock_edge=None;self._dock_hidden=False;self._dragging=False
        self._dock_just_tucked_until=0.0;self._dock_axis_pos=None;self._tuck_pending=False;self._pointer_inside=False
        self._expanded_anchor_y=0
        self._keep_expanded_check=None
        self._dock_hide_timer=QTimer(self);self._dock_hide_timer.setSingleShot(True);self._dock_hide_timer.setInterval(450)
        self._dock_hide_timer.timeout.connect(self._maybe_tuck_dock)
        self._dock_hover_timer=QTimer(self);self._dock_hover_timer.setSingleShot(True);self._dock_hover_timer.setInterval(90)
        self._dock_hover_timer.timeout.connect(self._expand_from_hover)
        self._dock_anim=QVariantAnimation(self);self._dock_anim.setDuration(220)
        self._dock_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._dock_anim.valueChanged.connect(self._apply_dock_anim_pos)
        self._dock_anim.finished.connect(self._on_dock_anim_finished)
        self._peek_anim=QVariantAnimation(self);self._peek_anim.setDuration(280)
        peek_curve=QEasingCurve(QEasingCurve.Type.OutBack);peek_curve.setOvershoot(1.25)
        self._peek_anim.setEasingCurve(peek_curve)
        self._peek_anim.valueChanged.connect(lambda value:self.canvas.set_peek_amount(float(value)))
        self.bubble=Bubble(self)
        self.canvas=PetCanvas(self)
        self.canvas.stackUnder(self.bubble)
        self.canvas.touched.connect(self.touched)
        self.canvas.double_clicked.connect(self.open_chat)
        self.canvas.setToolTip('双击打开聊天，拖动移动（靠边可半隐藏停靠），滚轮缩放')
        self.canvas.dragged.connect(self.on_dragged)
        self.canvas.drag_finished.connect(self.finish_drag)
        self.canvas.scale_requested.connect(lambda step:self.set_scale(self.scale_percent+step*10))
        self.dock_bg=_PetDockBar(self)
        self.chat_badge=QPushButton("聊天",self)
        self.chat_badge.setAccessibleName("快速聊天")
        self.chat_badge.setToolTip("打开迷你快聊浮窗")
        self.chat_badge.setCursor(Qt.CursorShape.PointingHandCursor)
        self.chat_badge.clicked.connect(self.open_quick_chat)
        self.todo_badge=QPushButton("待办",self)
        self.todo_badge.setAccessibleName("待办与日程")
        self.todo_badge.setToolTip("查看或快速记录待办")
        self.todo_badge.setCursor(Qt.CursorShape.PointingHandCursor)
        self.todo_badge.clicked.connect(self.open_quick_todo)
        self.play_badge = QPushButton("逗猫", self)
        self.play_badge.setAccessibleName("和猫咪玩逗猫棒")
        self.play_badge.setToolTip("直接在桌面挥棒，单击抖一抖，右键或 Esc 收起")
        self.play_badge.setCursor(Qt.CursorShape.PointingHandCursor)
        self.play_badge.clicked.connect(self.play_requested)
        self.badge=QPushButton("开始专注",self)
        self.badge.setAccessibleName("打开学习面板")
        self.badge.setCursor(Qt.CursorShape.PointingHandCursor)
        self.badge.clicked.connect(self.open_panel)
        self.dock_buttons = (self.chat_badge, self.todo_badge, self.play_badge, self.badge)
        self.music_card=MusicCard(self);self.music_card.hide();self._music_visible=False
        self._music_state=MusicState();self._music_display=MusicVisibility()
        self.music_card.command_requested.connect(self.music_command)
        self._music_timer=QTimer(self);self._music_timer.setInterval(1000)
        self._music_timer.timeout.connect(self.refresh_music_visibility)
        self._bubble_timer=QTimer(self);self._bubble_timer.setSingleShot(True)
        self._bubble_timer.timeout.connect(self.dismiss_bubble)
        self.bubble.dismissed.connect(self.dismiss_bubble)
        self.bubble.hover_changed.connect(self.pause_bubble_on_hover)
        self.bubble.response_requested.connect(self.reminder_response)
        self._mood_timer=QTimer(self);self._mood_timer.setSingleShot(True)
        self._mood_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._mood_timer.timeout.connect(self.clear_mood)
        self.base_mood="idle"
        self._bubble_mood=None
        self.layout_pet()
        self._screen_timer=QTimer(self);self._screen_timer.setSingleShot(True)
        self._screen_timer.timeout.connect(self.ensure_on_screen)
        self._watched_screens=[]
        for screen in QApplication.screens():self.watch_screen(screen)
        QApplication.instance().screenAdded.connect(self.watch_screen)
        QApplication.instance().screenRemoved.connect(self.unwatch_screen)
        self.dismiss_shortcut=QShortcut(QKeySequence('Escape'),self)
        # Qt also delivers this shortcut while the desktop wand has focus.
        self.dismiss_shortcut.activated.connect(lambda: self.end_play() if self.playing else self.dismiss_bubble())

    def say(self, text, mood="encourage", milliseconds=8000,reminder=None,strategy=''):
        if reminder:
            self.end_play()
        was_tucked=bool(self.bubbles_enabled and self.dock_edge and (self._dock_hidden or self._tuck_pending))
        if self.bubbles_enabled and self.dock_edge:
            self._dock_hide_timer.stop();self._dock_hover_timer.stop()
        if was_tucked:
            self._stop_dock_motion()
            self._dock_hidden=False;self.canvas.set_peek(None)
        self.bubble.set_actions(reminder,strategy)
        self.bubble.set_message(text)
        self._bubble_mood=mood if self.bubbles_enabled else None
        self.layout_pet(keep_anchor=not was_tucked)
        duration = self.canvas.set_action(mood, min(milliseconds,5500))
        self._mood_timer.start(duration)
        if not self.bubbles_enabled:
            self.dismiss_bubble();return
        if was_tucked:
            end_pos=self.pos()
            area=self._dock_screen_area(end_pos)
            self._animate_move(self._expand_slide_start(self.dock_edge,end_pos,area=area),end_pos,duration=220,curve=QEasingCurve.Type.OutCubic)
        self.bubble.show()
        duration=max(milliseconds,min(30000,2500+len(self.bubble.label.text())*100))
        self._paused_bubble_time=duration
        self._bubble_timer.start(duration)
        if self.bubble.hovering:self.pause_bubble_on_hover(True)

    def dismiss_bubble(self):
        self._bubble_timer.stop();self._paused_bubble_time=0;self.bubble.hide();self.bubble.hovering=False
        self._bubble_mood=None
        had_content=bool(self.bubble.raw_text or self.bubble.reminder_id)
        self.bubble.set_actions()
        if self._layout_ready and had_content:
            self.bubble.set_message('');self.layout_pet(keep_anchor=True)
        if self.dock_edge and not self._dock_hidden and not self._dragging:
            self._dock_hide_timer.start()

    def pause_bubble_on_hover(self,inside):
        if inside and self._bubble_timer.isActive():
            self._paused_bubble_time=max(1,self._bubble_timer.remainingTime());self._bubble_timer.stop()
        elif not inside and self.bubble.isVisible() and self._paused_bubble_time>0:
            self._bubble_timer.start(self._paused_bubble_time)

    def set_bubbles_enabled(self,enabled):
        self.bubbles_enabled=bool(enabled)
        if not enabled:self.dismiss_bubble()

    def set_locked(self,locked):
        self.position_locked=bool(locked);self.canvas.set_drag_enabled(not locked)

    @property
    def playing(self):
        return self.desktop_play is not None and self.desktop_play.isVisible()

    def start_play(self):
        from .cat_play import CAT_SCALE
        from .desktop_play import DesktopPlay
        if self.desktop_play is None:
            self.desktop_play = DesktopPlay(self)
            self.desktop_play.finished.connect(self._play_finished)
        area = self._dock_screen_area()
        idle = cat_animations()['idle']
        if self.canvas.peek_edge:
            origin = self._dock_target_pos(self.dock_edge, False, area=area)
            width, _, _, y, _, cw, ch = self.layout_size(self.scale_percent)
            origin += QPoint((width - cw) // 2, y)
        else:
            origin = self.canvas.mapToGlobal(QPoint())
            cw, ch = self.canvas.width(), self.canvas.height()
        # Match the original sprite's centre and paw line, not the bottom of the dock.
        paws = QPointF(origin) + QPointF(cw * 300 / idle.width, ch * idle.floor / idle.height)
        self._before_play_opacity = self.windowOpacity()
        self.pause_bubble_on_hover(True)
        self.setWindowOpacity(0)
        self.canvas.hide()
        self.desktop_play.start(area, paws, cw / idle.width / CAT_SCALE)

    def end_play(self):
        if self.playing:
            self.desktop_play.hide()

    def _play_finished(self):
        self.canvas.show()
        self.setWindowOpacity(self._before_play_opacity)
        self.pause_bubble_on_hover(False)
        self.schedule_dock_hide()

    def clear_mood(self):
        self.canvas.base_mood=self.base_mood;self.canvas.clear_action()

    def foot_anchor(self):
        return QPointF(self.x()+self.width()/2,self.y()+self._anchor_y)

    def move_to_anchor(self,anchor):
        self.move_bounded(QPointF(anchor.x()-self.width()/2,anchor.y()-self._anchor_y))

    def set_music_state(self,state):
        self._music_state=state;self.music_card.set_state(state);self.refresh_music_visibility()

    def refresh_music_visibility(self):
        visible=self._music_display.visible(self._music_state)
        if visible!=self._music_visible:
            self._music_visible=visible;self.music_card.setVisible(visible and not self._dock_hidden)
            self.layout_pet(keep_anchor=True);self.ensure_on_screen()
        if visible and self._music_state.status=='paused':
            if not self._music_timer.isActive():self._music_timer.start()
        else:self._music_timer.stop()

    def layout_size(self,percent):
        f=percent/100
        canvas_width,canvas_height=PetCanvas.canvas_size(f)
        idle=cat_animations()['idle']
        floor_offset=round(canvas_height*idle.floor/max(1,idle.height))
        width=max(round(316*f),canvas_width+round(4*f))
        bubble_height=self.bubble.prepare(round(294*f),f)
        canvas_y=max(0,round(3*f)+bubble_height+round(3*f)-PetCanvas.bubble_overlap(f,self._bubble_mood))
        dock_pad_y=max(3,round(4*f))
        bar_h=round(30*f)
        dock_y=canvas_y+floor_offset+round(6*f)
        badge_y=dock_y+dock_pad_y
        height=dock_y+bar_h+2*dock_pad_y+2+round(4*f)
        if self._music_visible:height+=round(106*f)
        return width,height,bubble_height,canvas_y,badge_y,canvas_width,canvas_height

    def set_todo_count(self,count):
        self.todo_badge.setText(f'待办 {count}' if count>0 else '待办')

    def layout_pet(self,keep_anchor=False):
        was_compact=self.canvas.peek_edge is not None
        anchor=self.foot_anchor() if (keep_anchor and self._layout_ready and not was_compact) else None
        f=self.scale_percent/100
        width,height,bubble_height,canvas_y,badge_y,canvas_width,canvas_height=self.layout_size(self.scale_percent)
        dock_pad_y=max(3,round(4*f));bar_h=round(30*f)
        dock_y=badge_y-dock_pad_y;dock_h=bar_h+2*dock_pad_y+2
        self._expanded_anchor_y=dock_y+dock_h+round(2*f)
        if self.dock_edge is not None and self._dock_hidden:
            pw,ph=self.peek_window_size(self.dock_edge)
            self.setFixedSize(pw,ph)
            self.canvas.setGeometry(0,0,pw,ph)
            if self.canvas.peek_edge!=self.dock_edge:
                self.canvas.set_peek(self.dock_edge,self.canvas._peek_amount)
            self.bubble.hide()
            self._anchor_y=ph
            self._layout_ready=True
            self._sync_dock_chrome()
            area=self._dock_screen_area()
            self.move(self._dock_target_pos(self.dock_edge,True,area=area))
            return
        if self.canvas.peek_edge is not None:
            self.canvas.set_peek(None)
        bubble_width=self.bubble.preferred_width
        music_width=round(260*f)
        self.setFixedSize(width,height)
        self.bubble.setGeometry((width-bubble_width)//2,round(3*f),bubble_width,bubble_height)
        self.bubble.layout_contents()
        self.canvas.setGeometry((width-canvas_width)//2,canvas_y,canvas_width,canvas_height)
        dock_pad_x=max(5,round(6*f));gap=max(3,round(4*f))
        widths = [round(w * f) for w in (60, 70, 60, 156)]
        total_w = sum(widths) + (len(widths) - 1) * gap
        left=(width-total_w)//2
        self.dock_bg.setGeometry(left-dock_pad_x,dock_y,total_w+2*dock_pad_x,dock_h)
        self.dock_bg.raise_()
        for btn, button_width in zip(self.dock_buttons, widths):
            btn.setGeometry(left, badge_y, button_width, bar_h)
            btn.raise_()
            left += button_width + gap
        self._anchor_y=self._expanded_anchor_y
        self.music_card.setGeometry((width-music_width)//2,self._anchor_y+round(6*f),music_width,round(96*f))
        self.music_card.set_scale(f)
        radius=round(15*f);font_px=max(11,round(12*f))
        pill_style=(
            f"QPushButton{{background:#FFFDF7;color:#5A4117;border:1px solid #E7D6AC;"
            f"border-radius:{radius}px;font-size:{font_px}px;font-weight:500;padding:0px 4px;margin:0px;}} "
            f"QPushButton:hover{{background:#FDF0C4;border-color:#D7B355;color:#47310D;}} "
            f"QPushButton:pressed{{background:#F6DF98;}}"
        )
        chat_style=(
            f"QPushButton{{background:#F1C44E;color:#4A330F;border:1px solid #DDA92B;"
            f"border-radius:{radius}px;font-size:{font_px}px;font-weight:700;padding:0px 4px;margin:0px;}} "
            f"QPushButton:hover{{background:#E7B537;border-color:#CF9B1E;}} "
            f"QPushButton:pressed{{background:#DAA525;}}"
        )
        self.chat_badge.setStyleSheet(chat_style)
        self.todo_badge.setStyleSheet(pill_style)
        self.play_badge.setStyleSheet(pill_style)
        self.badge.setStyleSheet(pill_style)
        self._layout_ready=True
        self._sync_dock_chrome()
        if self.dock_edge is not None:
            if anchor is not None:
                ref=QPoint(int(round(anchor.x()-self.width()/2)),int(round(anchor.y()-self._anchor_y)))
                area=self._dock_screen_area(ref)
                pos=self._dock_target_pos(self.dock_edge,False,area=area,ref_pos=ref)
            else:
                area=self._dock_screen_area()
                pos=self._dock_target_pos(self.dock_edge,False,area=area)
            self.move(pos)
            self._capture_dock_axis(self.dock_edge,pos,hidden=False)
        elif anchor is not None:
            self.move_to_anchor(anchor)

    def set_scale(self,percent):
        area=self._dock_screen_area() if self.dock_edge else safe_available_geometry(self)
        percent=max(70,min(160,int(percent)))
        while percent>70:
            width,height,*_=self.layout_size(percent)
            if width<=area.width()-12 and height<=area.height()-12:break
            percent-=1
        if percent==self.scale_percent:return
        anchor=None if self.dock_edge is not None else self.foot_anchor()
        self.scale_percent=percent;self.layout_pet(keep_anchor=False)
        if anchor is not None:
            self.move_to_anchor(anchor)
        self.scale_changed.emit(percent)

    def set_topmost(self,enabled):
        visible=self.isVisible();edge=self.dock_edge
        if edge is not None and self._tuck_pending:
            self._stop_dock_motion()
            self._enter_peek_pose(animate=False)
        hidden=self._dock_hidden
        anchor=None if edge is not None else self.foot_anchor()
        target=self._dock_target_pos(edge,hidden,area=self._dock_screen_area()) if edge is not None else None
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint,enabled)
        if target is not None:
            self.move(target)
            if visible:self.show();self.move(target)
        else:
            self.move_to_anchor(anchor)
            if visible:self.show();self.move_to_anchor(anchor)

    def peek_window_size(self,edge,percent=None):
        f=(self.scale_percent if percent is None else percent)/100
        sprite=peek_sprites().get(edge)
        if sprite is None:
            return ((max(64,round(138*f)),max(56,round(195*f))) if edge in {'left','right'}
                    else (max(64,round(158*f)),max(56,round(118*f))))
        return max(64,round(sprite.display_width*f)),max(56,round(sprite.display_height*f))

    def _normal_body_rect(self,percent=None):
        p=self.scale_percent if percent is None else percent
        width,_height,_bh,canvas_y,_by,canvas_width,canvas_height=self.layout_size(p)
        cx=(width-canvas_width)//2
        return QRectF(cx+canvas_width*0.31,canvas_y+canvas_height*0.27,canvas_width*0.41,canvas_height*0.65)

    def cat_body_rect(self):
        if self.canvas.peek_edge is not None:
            return self._normal_body_rect()
        c=self.canvas.geometry()
        return QRectF(c.x()+c.width()*0.31,c.y()+c.height()*0.27,c.width()*0.41,c.height()*0.65)

    @staticmethod
    def _edge_is_outer(area,edge):
        strip={
            'left':QRect(area.left()-12,area.top()+16,12,max(1,area.height()-32)),
            'right':QRect(area.right()+1,area.top()+16,12,max(1,area.height()-32)),
            'top':QRect(area.left()+16,area.top()-12,max(1,area.width()-32),12),
            'bottom':QRect(area.left()+16,area.bottom()+1,max(1,area.width()-32),12),
        }.get(edge)
        if strip is None:return False
        for screen in QApplication.screens():
            geom=screen.geometry()
            if geom.contains(area.center()):continue
            if geom.intersects(strip):return False
        return True

    def _dock_screen_area(self,pos=None):
        p=self.pos() if pos is None else pos
        if pos is None and self.canvas.peek_edge is not None:
            probe=QPoint(p.x()+self.width()//2,p.y()+self.height()//2)
            return safe_available_geometry(self,probe)
        body=self._normal_body_rect()
        if self.dock_edge=='left':
            probe=QPoint(int(round(p.x()+body.right()-10)),int(round(p.y()+body.center().y())))
        elif self.dock_edge=='right':
            probe=QPoint(int(round(p.x()+body.left()+10)),int(round(p.y()+body.center().y())))
        elif self.dock_edge=='top':
            probe=QPoint(int(round(p.x()+body.center().x())),int(round(p.y()+body.bottom()-10)))
        else:
            probe=QPoint(int(round(p.x()+body.center().x())),int(round(p.y()+body.center().y())))
        return safe_available_geometry(self,probe)

    def _axis_for_pos(self,edge,pos,hidden=False):
        if hidden:
            pw,ph=self.peek_window_size(edge)
            return pos.y()+ph*0.5 if edge in {'left','right'} else pos.x()+pw*0.5
        body=self._normal_body_rect()
        return pos.y()+body.top()+body.height()*0.45 if edge in {'left','right'} else pos.x()+body.center().x()

    def _capture_dock_axis(self,edge,pos=None,hidden=None):
        if edge not in {'left','right','top'}:return
        p=self.pos() if pos is None else pos
        is_hidden=(self.canvas.peek_edge is not None) if hidden is None else hidden
        self._dock_axis_pos=self._axis_for_pos(edge,p,hidden=is_hidden)

    def _dock_target_pos(self,edge,hidden,*,area=None,ref_pos=None,axis=None):
        p=self.pos() if ref_pos is None else ref_pos
        area=area or self._dock_screen_area(p if ref_pos is not None else None)
        w,h=(self.peek_window_size(edge) if hidden else self.layout_size(self.scale_percent)[:2])
        if axis is None:
            if ref_pos is not None:
                axis=self._axis_for_pos(edge,ref_pos,hidden=False)
            elif self._dock_axis_pos is not None:
                axis=self._dock_axis_pos
            else:
                axis=self._axis_for_pos(edge,p,hidden=(self.canvas.peek_edge is not None))
        body=self._normal_body_rect()
        if edge in {'left','right'}:
            offset=h*0.5 if hidden else (body.top()+body.height()*0.45)
            y=max(area.top(),min(int(round(axis-offset)),max(area.top(),area.bottom()-h+1)))
            x=area.left() if edge=='left' else max(area.left(),area.right()-w+1)
            return QPoint(x,y)
        if edge=='top':
            offset=w*0.5 if hidden else body.center().x()
            x=max(area.left(),min(int(round(axis-offset)),max(area.left(),area.right()-w+1)))
            return QPoint(x,area.top())
        return QPoint(max(area.left(),min(int(p.x()),max(area.left(),area.right()-w+1))),
                      max(area.top(),min(int(p.y()),max(area.top(),area.bottom()-h+1))))

    def _tuck_slide_end(self,edge,start_pos,*,area=None):
        area=area or self._dock_screen_area(start_pos)
        body=self._normal_body_rect()
        if edge=='right':
            return QPoint(int(round(area.right()+1-body.left()-body.width()*0.25)),start_pos.y())
        if edge=='left':
            return QPoint(int(round(area.left()-body.right()+body.width()*0.25)),start_pos.y())
        if edge=='top':
            return QPoint(start_pos.x(),int(round(area.top()-body.bottom()+body.height()*0.25)))
        return start_pos

    def _expand_slide_start(self,edge,end_pos,*,area=None):
        area=area or self._dock_screen_area(end_pos)
        body=self._normal_body_rect()
        if edge=='right':
            return QPoint(int(round(area.right()+1-body.left()-body.width()*0.42)),end_pos.y())
        if edge=='left':
            return QPoint(int(round(area.left()-body.right()+body.width()*0.42)),end_pos.y())
        if edge=='top':
            return QPoint(end_pos.x(),int(round(area.top()-body.bottom()+body.height()*0.42)))
        return end_pos

    def _sync_dock_chrome(self):
        show_chrome=not self._dock_hidden
        for widget in (self.dock_bg, *self.dock_buttons):
            widget.setVisible(show_chrome)
        self.music_card.setVisible(show_chrome and self._music_visible)

    def _stop_dock_motion(self):
        self._tuck_pending=False
        self._dock_anim.stop()
        self._peek_anim.stop()

    def _apply_dock_anim_pos(self,value):
        if isinstance(value,QPoint):self.move(value)
        elif isinstance(value,QPointF):self.move(value.toPoint())

    def _animate_move(self,start,end,*,duration=220,curve=QEasingCurve.Type.OutCubic):
        self._dock_anim.stop()
        self._dock_anim.setDuration(duration)
        self._dock_anim.setEasingCurve(curve)
        if start==end:
            self.move(end)
            if self._tuck_pending:
                self._on_dock_anim_finished()
            return
        self._dock_anim.setStartValue(start)
        self._dock_anim.setEndValue(end)
        self._dock_anim.start()

    def _on_dock_anim_finished(self):
        if not self._tuck_pending:
            return
        self._tuck_pending=False
        if (not self.dock_edge or not self.edge_dock_enabled or self._dragging
                or self.bubble.isVisible() or (self._keep_expanded_check and self._keep_expanded_check())):
            return
        self._enter_peek_pose(animate=True)

    def _enter_peek_pose(self,*,animate=True):
        self._peek_anim.stop()
        self._dock_hidden=True
        self.canvas.set_peek(self.dock_edge,0.0 if animate else 1.0)
        self.layout_pet(keep_anchor=False)
        if animate:
            self._peek_anim.setStartValue(0.0)
            self._peek_anim.setEndValue(1.0)
            self._peek_anim.start()
        else:
            self.canvas.set_peek_amount(1.0)

    def set_edge_dock_enabled(self,enabled):
        self.edge_dock_enabled=bool(enabled)
        if not self.edge_dock_enabled and self.dock_edge is not None:
            self.undock(animate=True)

    def dock_to_edge(self,edge,*,hide=True,animate=True):
        if edge not in {'left','right','top'} or not self.edge_dock_enabled:return False
        area=self._dock_screen_area()
        if not self._edge_is_outer(area,edge):return False
        self._dock_hide_timer.stop();self._dock_hover_timer.stop();self._stop_dock_motion()
        self._capture_dock_axis(edge,self.pos(),hidden=(self.canvas.peek_edge is not None))
        self.dock_edge=edge
        should_hide=bool(hide) and not self.bubble.isVisible() and not (self._keep_expanded_check and self._keep_expanded_check())
        if should_hide:
            return self.tuck_dock(animate=animate)
        self._dock_hidden=False;self.canvas.set_peek(None)
        start=self.pos()
        self.layout_pet(keep_anchor=False)
        target=self.pos()
        if animate and start!=target:
            self._animate_move(start,target,duration=220,curve=QEasingCurve.Type.OutCubic)
        return True

    def expand_dock(self,*,animate=True):
        self._dock_hide_timer.stop();self._dock_hover_timer.stop();self._stop_dock_motion()
        if self.dock_edge is None:
            if self._dock_hidden or self.canvas.peek_edge is not None:
                self._dock_hidden=False;self.canvas.set_peek(None);self.layout_pet(keep_anchor=False)
            return
        was_hidden=self._dock_hidden or self.canvas.peek_edge is not None
        area=self._dock_screen_area()
        if self._dock_axis_pos is None:
            self._capture_dock_axis(self.dock_edge,self.pos(),hidden=was_hidden)
        start_prev=self.pos()
        self._dock_hidden=False;self.canvas.set_peek(None)
        self.layout_pet(keep_anchor=False)
        end_pos=self.pos()
        if animate:
            slide_from=(self._expand_slide_start(self.dock_edge,end_pos,area=area) if was_hidden else start_prev)
            self._animate_move(slide_from,end_pos,duration=220,curve=QEasingCurve.Type.OutCubic)

    def expand_for_drag(self,global_pos):
        self._dock_hide_timer.stop();self._dock_hover_timer.stop();self._stop_dock_motion()
        self._dragging=True
        if self._dock_hidden or self.canvas.peek_edge is not None:
            self._dock_hidden=False;self.canvas.set_peek(None)
            self.layout_pet(keep_anchor=False)
        body=self.cat_body_rect()
        self.on_dragged(QPointF(global_pos.x()-body.center().x(),global_pos.y()-body.center().y()))

    def tuck_dock(self,*,animate=True):
        if not self.dock_edge or not self.edge_dock_enabled:return False
        area=self._dock_screen_area()
        if not self._edge_is_outer(area,self.dock_edge):
            self.undock(animate=animate);return False
        self._dock_hide_timer.stop();self._dock_hover_timer.stop();self._stop_dock_motion()
        if self._dock_hidden and self.canvas.peek_edge==self.dock_edge:
            self.layout_pet(keep_anchor=False)
            return True
        if self.canvas.peek_edge is None:
            self._capture_dock_axis(self.dock_edge,self.pos(),hidden=False)
        if not animate:
            self._enter_peek_pose(animate=False)
            return True
        self._tuck_pending=True
        slide_end=self._tuck_slide_end(self.dock_edge,self.pos(),area=area)
        self._animate_move(self.pos(),slide_end,duration=140,curve=QEasingCurve.Type.InQuad)
        return True

    def undock(self,*,animate=False):
        self._dock_hide_timer.stop();self._dock_hover_timer.stop();self._stop_dock_motion()
        edge=self.dock_edge;was_hidden=self._dock_hidden or self.canvas.peek_edge is not None
        area=self._dock_screen_area() if edge else safe_available_geometry(self)
        axis=self._dock_axis_pos
        target=(self._dock_target_pos(edge,False,area=area,axis=axis) if edge else None)
        self.dock_edge=None;self._dock_hidden=False;self._dock_axis_pos=None
        self.canvas.set_peek(None);self.layout_pet(keep_anchor=False)
        if target is None:
            target=QPoint(max(area.left(),min(self.x(),max(area.left(),area.right()-self.width()+1))),
                          max(area.top(),min(self.y(),max(area.top(),area.bottom()-self.height()+1))))
        if animate and edge:
            start=(self._expand_slide_start(edge,target,area=area) if was_hidden else self.pos())
            self._animate_move(start,target,duration=220,curve=QEasingCurve.Type.OutCubic)
        else:
            self.move(target)
        self.position_changed.emit()

    def _should_stay_expanded(self):
        return bool(self._dragging or self.bubble.isVisible() or self.bubble.hovering
                    or self.underMouse() or (self.menu is not None and self.menu.isVisible())
                    or (self._keep_expanded_check is not None and self._keep_expanded_check()))

    def schedule_dock_hide(self,delay_ms=450):
        if self.dock_edge and not self._dock_hidden and not self._dragging and self.edge_dock_enabled:
            self._dock_hide_timer.start(delay_ms)

    def _expand_from_hover(self):
        if (self.dock_edge and self._dock_hidden and not self._dragging
                and self._pointer_inside and time.monotonic()>=self._dock_just_tucked_until):
            self.expand_dock(animate=True)

    def _maybe_tuck_dock(self):
        if not self.dock_edge or self._dock_hidden or not self.edge_dock_enabled:return
        if self._should_stay_expanded():
            if not self._dragging and not self.underMouse() and not self.bubble.isVisible():
                self._dock_hide_timer.start(800)
            return
        self.tuck_dock(animate=True)

    def saved_position_and_anchor(self):
        if self.dock_edge and (self._dock_hidden or self._tuck_pending or self.canvas.peek_edge is not None):
            w,_h,*_=self.layout_size(self.scale_percent)
            pos=self._dock_target_pos(self.dock_edge,False)
            return pos,QPointF(pos.x()+w/2,pos.y()+self._expanded_anchor_y)
        return self.pos(),QPointF(self.x()+self.width()/2,self.y()+self._anchor_y)

    def on_dragged(self,point):
        self._stop_dock_motion();self._dock_hide_timer.stop();self._dock_hover_timer.stop()
        self._dragging=True
        if self._dock_hidden or self.canvas.peek_edge is not None:
            self._dock_hidden=False;self.canvas.set_peek(None);self.layout_pet(keep_anchor=False)
        if not self.edge_dock_enabled:
            self.move_bounded(point);return
        body=self.cat_body_rect()
        probe=QPoint(int(round(point.x()+body.center().x())),int(round(point.y()+body.center().y())))
        area=safe_available_geometry(self,probe)
        px,py=int(point.x()),int(point.y())
        min_x=int(round(area.left()-body.left())) if self._edge_is_outer(area,'left') else px
        max_x=int(round(area.right()+1-body.right())) if self._edge_is_outer(area,'right') else px
        min_y=int(round(area.top()-body.top())) if self._edge_is_outer(area,'top') else py
        max_y=max(area.top(),area.bottom()-self.height()+1) if self._edge_is_outer(area,'bottom') else py
        self.move(max(min_x,min(px,max(min_x,max_x))),
                  max(min_y,min(py,max(min_y,max_y))))

    def finish_drag(self):
        self._dragging=False
        body=self.cat_body_rect()
        probe=QPoint(int(round(self.x()+body.center().x())),int(round(self.y()+body.center().y())))
        area=safe_available_geometry(self,probe)
        if self.edge_dock_enabled:
            cat_left=self.x()+body.left();cat_right=self.x()+body.right();cat_top=self.y()+body.top()
            candidates=[]
            if self._edge_is_outer(area,'left') and cat_left-area.left()<=28:
                candidates.append((cat_left-area.left(),0,'left'))
            if self._edge_is_outer(area,'right') and (area.right()+1)-cat_right<=28:
                candidates.append(((area.right()+1)-cat_right,0,'right'))
            if self._edge_is_outer(area,'top') and cat_top-area.top()<=28:
                candidates.append((cat_top-area.top(),1,'top'))
            if candidates:
                candidates.sort(key=lambda item:(item[1],item[0]))
                if self.dock_to_edge(candidates[0][2],hide=True,animate=True):
                    self._dock_just_tucked_until=time.monotonic()+0.65
                    self.position_changed.emit();return
        self.dock_edge=None;self._dock_hidden=False;self._dock_axis_pos=None
        self.canvas.set_peek(None);self._sync_dock_chrome()
        self.move_bounded(QPointF(self.pos()))
        self.position_changed.emit()

    def move_bounded(self, point):
        area=safe_available_geometry(self,(point+QPointF(self.width()/2,self.height()/2)).toPoint())
        self.move(max(area.left(),min(int(point.x()),max(area.left(),area.right()-self.width()+1))),
                  max(area.top(),min(int(point.y()),max(area.top(),area.bottom()-self.height()+1))))

    def watch_screen(self,screen):
        if screen is not None and screen not in self._watched_screens:
            self._watched_screens.append(screen)
            screen.availableGeometryChanged.connect(self.schedule_screen_repair)
            screen.geometryChanged.connect(self.schedule_screen_repair)
        self.schedule_screen_repair()

    def unwatch_screen(self,screen):
        if screen in self._watched_screens:
            self._watched_screens.remove(screen)
        self.schedule_screen_repair()

    def schedule_screen_repair(self,*args):
        self.end_play()
        self._screen_timer.start(150)

    def ensure_on_screen(self):
        self.set_scale(self.scale_percent)
        if self.dock_edge is not None and self.edge_dock_enabled:
            area=self._dock_screen_area()
            if self._edge_is_outer(area,self.dock_edge):
                was_tucking=self._tuck_pending
                self._stop_dock_motion()
                if self._dock_hidden or was_tucking:
                    self._enter_peek_pose(animate=False)
                else:
                    self.layout_pet(keep_anchor=False)
                self.position_changed.emit()
                return
            self.undock(animate=False)
            return
        if self._dock_hidden or self.canvas.peek_edge is not None:
            self._dock_hidden=False;self.canvas.set_peek(None);self.layout_pet(keep_anchor=False)
        self.move_bounded(QPointF(self.pos()))
        self.position_changed.emit()

    def reset_position(self):
        self._stop_dock_motion();self._dock_hide_timer.stop();self._dock_hover_timer.stop()
        self.dock_edge=None;self._dock_hidden=False;self._dock_axis_pos=None
        self.canvas.set_peek(None);self.layout_pet(keep_anchor=False)
        area=safe_available_geometry(self)
        self.move_bounded(QPointF(area.right()-self.width()-28,area.bottom()-self.height()-12))
        self.position_changed.emit()

    def enterEvent(self,event):
        self._pointer_inside=True
        self._dock_hide_timer.stop()
        if (self.dock_edge and self._dock_hidden and not self._dragging
                and time.monotonic()>=self._dock_just_tucked_until):
            self._dock_hover_timer.start()
        super().enterEvent(event)

    def leaveEvent(self,event):
        self._pointer_inside=False
        self._dock_hover_timer.stop()
        self._dock_just_tucked_until=0.0
        if self.dock_edge and not self._dock_hidden and not self._dragging:
            self._dock_hide_timer.start()
        super().leaveEvent(event)

    def hideEvent(self,event):
        self.end_play()
        self._stop_dock_motion();self._dock_hide_timer.stop();self._dock_hover_timer.stop()
        self._dragging=False;self._pointer_inside=False
        self.dismiss_bubble();self._mood_timer.stop();self.clear_mood()

    def contextMenuEvent(self,event):
        if self.menu:
            self._dock_hide_timer.stop()
            self.menu.exec(event.globalPos())
            self.schedule_dock_hide()


class ClockFace(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(210)
        self.seconds=25*60;self.progress=0;self.caption="准备好了就开始";self.running=False

    def paintEvent(self,event):
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing)
        diameter = 184
        x=(self.width()-diameter)/2; y=13; r=QRectF(x,y,diameter,diameter)
        # Soft warm cream dial backdrop
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#FCF9EF"))
        p.drawEllipse(r.adjusted(4,4,-4,-4))
        # Outer subtle track
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#EFE8D5"),8))
        p.drawEllipse(r)
        if self.progress > 0:
            p.setPen(QPen(QColor("#E3B034"),8,Qt.PenStyle.SolidLine,Qt.PenCapStyle.RoundCap))
            p.drawArc(r,90*16,-int(360*16*self.progress))
        p.setPen(QColor("#523A14"));p.setFont(QFont("Segoe UI",35,QFont.Weight.DemiBold))
        p.drawText(QRectF(x,y+44,diameter,64),Qt.AlignmentFlag.AlignCenter,f"{self.seconds//60:02d}:{self.seconds%60:02d}")
        # Subtle pill capsule behind caption
        cap_rect = QRectF(x+32, y+118, diameter-64, 24)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#F3EFE2"))
        p.drawRoundedRect(cap_rect, 12, 12)
        p.setFont(QFont("Microsoft YaHei UI",9));p.setPen(QColor("#6E6B61"))
        p.drawText(cap_rect,Qt.AlignmentFlag.AlignCenter,self.caption)


class FocusPanel(QWidget):
    start_requested=Signal()
    stop_requested=Signal()
    rest_requested=Signal()
    encourage=Signal()
    action_requested=Signal(str)
    camera_requested=Signal()
    history_requested=Signal()
    chat_requested=Signal()
    memory_requested=Signal()
    review_requested=Signal()
    schedule_requested=Signal()
    audio_requested=Signal(bool)

    def __init__(self):
        super().__init__()
        self.setObjectName("panel");self.setWindowTitle("猫咪 · 陪伴中心")
        self.setWindowIcon(pet_icon());self.setMinimumSize(780,520)
        content=QWidget();content.setObjectName('panel')
        outer=QVBoxLayout(content);outer.setContentsMargins(24,20,24,20);outer.setSpacing(14)
        container=QVBoxLayout(self);container.setContentsMargins(0,0,0,0)
        self.sections=QTabWidget();self.sections.setObjectName('mainTabs');container.addWidget(self.sections)
        study_page=QWidget();study_page.setObjectName('panel')
        study_layout=QVBoxLayout(study_page);study_layout.setContentsMargins(0,0,0,0)
        self.scroll=QScrollArea();self.scroll.setWidgetResizable(True);self.scroll.setWidget(content)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setStyleSheet('QScrollArea{border:0;background:#F8F5EC;}')
        study_layout.addWidget(self.scroll);self.sections.addTab(study_page,'专注')
        self.chat_page=QWidget();self.chat_page.setObjectName('panel')
        self.chat_layout=QVBoxLayout(self.chat_page);self.chat_layout.setContentsMargins(0,0,0,0)
        self.chat_placeholder=QLabel('在这里和猫咪聊天。第一次使用请先配置 DeepSeek。')
        self.chat_placeholder.setObjectName('muted')
        self.chat_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter);self.chat_layout.addWidget(self.chat_placeholder)
        self.sections.addTab(self.chat_page,'聊天')
        review_wrap=QWidget();review_wrap.setObjectName('panel')
        review_wrap_layout=QVBoxLayout(review_wrap);review_wrap_layout.setContentsMargins(16,12,16,12);review_wrap_layout.setSpacing(0)
        self.review_tabs=QTabWidget();review_wrap_layout.addWidget(self.review_tabs)
        self.sections.addTab(review_wrap,'回顾')
        overview=QWidget();overview.setObjectName('panel')
        overview_layout=QVBoxLayout(overview);overview_layout.setContentsMargins(12,14,12,14);overview_layout.setSpacing(14)
        hero_card=QFrame();hero_card.setObjectName('card')
        hero_layout=QVBoxLayout(hero_card);hero_layout.setContentsMargins(20,18,20,18);hero_layout.setSpacing(6)
        hero_tag=QLabel('今日学习概览');hero_tag.setObjectName('muted');hero_layout.addWidget(hero_tag)
        self.review_summary=QLabel('今天还没有学习记录。');self.review_summary.setWordWrap(True)
        self.review_summary.setStyleSheet('font-size:19px;font-weight:700;color:#5C4116;background:transparent;')
        hero_layout.addWidget(self.review_summary);overview_layout.addWidget(hero_card)
        items_card=QFrame();items_card.setObjectName('card')
        items_layout=QVBoxLayout(items_card);items_layout.setContentsMargins(20,16,20,16);items_layout.setSpacing(8)
        items_title=QLabel('近期安排与待解决');items_title.setObjectName('sectionTitle');items_layout.addWidget(items_title)
        self.review_items=QLabel('未解决问题和待办会显示在这里。');self.review_items.setWordWrap(True)
        self.review_items.setStyleSheet('color:#49473E;line-height:1.6;background:transparent;')
        items_layout.addWidget(self.review_items);overview_layout.addWidget(items_card)
        review_buttons=QHBoxLayout();review_buttons.setSpacing(10)
        records=QPushButton('查看学习记录');records.setObjectName('primary');records.clicked.connect(self.history_requested);review_buttons.addWidget(records)
        schedule=QPushButton('待办与日程');schedule.clicked.connect(self.schedule_requested);review_buttons.addWidget(schedule)
        memories=QPushButton('管理长期记忆');memories.clicked.connect(self.memory_requested);review_buttons.addWidget(memories)
        review_buttons.addStretch();overview_layout.addLayout(review_buttons);overview_layout.addStretch()
        self.review_tabs.addTab(overview,'今天')
        self.sections.currentChanged.connect(self.on_section_changed)

        # Header bar
        header=QHBoxLayout();header.setSpacing(12)
        avatar=QLabel();avatar.setFixedSize(50,50);avatar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        avatar.setPixmap(pet_icon().pixmap(QSize(42,42)))
        avatar.setStyleSheet('background:#FFF8E2;border:1.5px solid #E6CE8A;border-radius:25px;')
        header.addWidget(avatar)
        title_col=QVBoxLayout();title_col.setSpacing(2)
        title=QLabel("猫咪学习搭子");title.setObjectName("title");title_col.addWidget(title)
        sub=QLabel("安静陪伴 · 专注学习与即时复盘");sub.setObjectName("muted");title_col.addWidget(sub)
        header.addLayout(title_col);header.addStretch()
        self.recover_pet_button = QPushButton('找回桌宠')
        self.recover_pet_button.setCursor(Qt.CursorShape.PointingHandCursor)
        header.addWidget(self.recover_pet_button)
        self.pet_settings=QPushButton('桌宠设置');self.pet_settings.setAccessibleName('桌宠设置')
        self.pet_settings.setCursor(Qt.CursorShape.PointingHandCursor)
        header.addWidget(self.pet_settings);outer.addLayout(header)

        # Hidden compatibility entries kept for tests/legacy wiring
        self.camera_entry=QPushButton('视觉陪伴')
        self.camera_entry.setToolTip('开启本地预览、手机检测和眉部关怀；摄像头默认关闭')
        self.camera_entry.clicked.connect(self.camera_requested)
        self.history_entry=QPushButton('学习记录');self.history_entry.clicked.connect(self.history_requested)
        self.chat_entry=QPushButton('学习对话');self.chat_entry.clicked.connect(self.chat_requested)
        self.camera_entry.hide();self.history_entry.hide();self.chat_entry.hide()

        # Two-column balanced dashboard
        columns=QHBoxLayout();columns.setSpacing(16)

        # Left column: Focus Timer Hero Card
        timer_card=QFrame();timer_card.setObjectName('card')
        timer_col=QVBoxLayout(timer_card);timer_col.setContentsMargins(22,18,22,18);timer_col.setSpacing(12)
        self.clock=ClockFace();timer_col.addWidget(self.clock)
        self.active_task=QLabel("一次只做一件事，我陪着你。");self.active_task.setWordWrap(True)
        self.active_task.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.active_task.setStyleSheet('color:#5E5B52;font-size:13px;background:transparent;')
        timer_col.addWidget(self.active_task)
        question=QLabel("这次想完成什么？");question.setObjectName("question");timer_col.addWidget(question)
        self.task=QLineEdit();self.task.setPlaceholderText("比如：读完第三章，或写完一道题");self.task.setMaxLength(80)
        self.task.setMinimumHeight(40)
        self.task.returnPressed.connect(self.start_requested);timer_col.addWidget(self.task)
        durations=QHBoxLayout();durations.setSpacing(8)
        self.choices=[];self.duration_group=QButtonGroup(self)
        for minutes in (15,25,45):
            b=QPushButton(f"{minutes} 分钟");b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            self.duration_group.addButton(b,minutes);self.choices.append(b);durations.addWidget(b,1)
            b.clicked.connect(lambda checked=False,m=minutes:self.duration.setValue(m))
        self.duration=TimeSpinBox()
        self.duration.setRange(1,120)
        self.duration.setValue(25)
        self.duration.setSuffix(" 分钟")
        self.duration.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.duration.setToolTip("自定义时长，支持1到120分钟")
        self.duration.setAccessibleName('学习时长')
        self.duration.plus_button.setAccessibleName('增加学习时长')
        self.duration.minus_button.setAccessibleName('减少学习时长')
        self.duration.setMinimumSize(112,38)
        durations.addWidget(self.duration,1)
        self.duration.valueChanged.connect(self.sync_duration);self.sync_duration(25)
        timer_col.addLayout(durations)
        controls=QHBoxLayout();controls.setSpacing(10)
        self.start=QPushButton("开始专注");self.start.setObjectName("primary");self.start.setMinimumHeight(44)
        self.start.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start.clicked.connect(self.start_requested);controls.addWidget(self.start,2)
        self.stop=QPushButton("结束本轮");self.stop.setMinimumHeight(44);self.stop.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stop.clicked.connect(self.stop_requested)
        controls.addWidget(self.stop,1);timer_col.addLayout(controls)
        links=QHBoxLayout();links.setSpacing(10)
        self.rest=QPushButton("休息 5 分钟");self.rest.setObjectName("textButton");self.rest.setCursor(Qt.CursorShape.PointingHandCursor)
        self.rest.clicked.connect(self.rest_requested)
        self.cheer=QPushButton("给我一点鼓励");self.cheer.setObjectName("textButton");self.cheer.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cheer.clicked.connect(self.encourage)
        links.addStretch();links.addWidget(self.rest);links.addWidget(self.cheer);links.addStretch()
        timer_col.addLayout(links)
        columns.addWidget(timer_card,13)

        # Right column: Today summary + Sensing card + Proactive Care card
        right_col=QVBoxLayout();right_col.setSpacing(14)

        sensing_card=QFrame();sensing_card.setObjectName('card')
        sensing_layout=QVBoxLayout(sensing_card);sensing_layout.setContentsMargins(18,16,18,16);sensing_layout.setSpacing(10)
        sensing_heading=QLabel('今日进度与本地感知');sensing_heading.setObjectName('sectionTitle')
        sensing_layout.addWidget(sensing_heading)
        self.summary=QLabel();self.summary.setObjectName("warmPill");self.summary.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sensing_layout.addWidget(self.summary)
        sensing=QHBoxLayout();sensing.setSpacing(8)
        self.microphone=QPushButton('开启声音检测');self.microphone.setCheckable(True)
        self.microphone.setCursor(Qt.CursorShape.PointingHandCursor)
        self.microphone.setToolTip('叹气检测只在本机处理麦克风声音；可随时关闭')
        self.microphone.clicked.connect(self.audio_requested)
        self.camera_setup=QPushButton('设置摄像头');self.camera_setup.setCursor(Qt.CursorShape.PointingHandCursor)
        self.camera_setup.clicked.connect(self.camera_requested)
        self.camera_setup.setToolTip('可选：开启后识别是否在位，视觉分析在本机进行')
        sensing.addWidget(self.microphone,1);sensing.addWidget(self.camera_setup,1);sensing_layout.addLayout(sensing)
        self.sensor_status=QLabel('麦克风未开启 · 摄像头未开启')
        self.sensor_status.setObjectName('statusBox');self.sensor_status.setWordWrap(True)
        sensing_layout.addWidget(self.sensor_status)
        right_col.addWidget(sensing_card)

        care_card=QFrame();care_card.setObjectName('card')
        care_layout=QVBoxLayout(care_card);care_layout.setContentsMargins(18,16,18,16);care_layout.setSpacing(10)
        care_heading=QLabel('主动陪伴与提醒');care_heading.setObjectName('sectionTitle')
        care_layout.addWidget(care_heading)
        coach_row=QHBoxLayout()
        self.care_enabled=QCheckBox('开启主动关怀');self.care_enabled.setChecked(True)
        self.care_enabled.setToolTip('开关自动休息、眉部、低头和手机关怀；摄像头与行为记录由视觉窗口单独控制。')
        self.care_interval=TimeSpinBox()
        self.care_interval.setRange(15,120)
        self.care_interval.setSingleStep(5)
        self.care_interval.setValue(60)
        self.care_interval.setSuffix(' 分钟后提醒休息')
        self.care_interval.setAccessibleName('休息提醒间隔')
        self.care_interval.plus_button.setAccessibleName('增加休息提醒间隔')
        self.care_interval.minus_button.setAccessibleName('减少休息提醒间隔')
        self.care_interval.setMinimumHeight(38)
        coach_row.addWidget(self.care_enabled);coach_row.addWidget(self.care_interval,1);care_layout.addLayout(coach_row)
        self.care_interval.hide()
        self.care_status=QLabel('连续学习从本次打开助手开始累计。');self.care_status.setObjectName('statusBox')
        self.care_status.setWordWrap(True);care_layout.addWidget(self.care_status)
        settings_row=QHBoxLayout();settings_row.setSpacing(8)
        self.companion_settings=QPushButton('陪伴设置');self.companion_settings.setCursor(Qt.CursorShape.PointingHandCursor)
        self.snooze_care=QPushButton('勿扰 10 分钟');self.snooze_care.setCursor(Qt.CursorShape.PointingHandCursor)
        settings_row.addWidget(self.companion_settings,1);settings_row.addWidget(self.snooze_care,1)
        care_layout.addLayout(settings_row)
        right_col.addWidget(care_card)
        right_col.addStretch()
        tip=QLabel("提示：摸头或戳肚子可互动 · 拖动移动 · 滚轮缩放桌宠");tip.setObjectName("muted")
        tip.setAlignment(Qt.AlignmentFlag.AlignCenter);right_col.addWidget(tip)
        columns.addLayout(right_col,9)
        outer.addLayout(columns,1)

        actions=QHBoxLayout();actions.setSpacing(7);self.action_buttons={}
        for key,label in [("idle","待机"),("care","关心我"),("remind","提醒我"),("encourage","为我加油")]:
            button=QPushButton(label);button.setToolTip(f"让猫咪做出{ACTION_LABELS[key]}动作")
            button.clicked.connect(lambda checked=False,k=key:self.action_requested.emit(k))
            actions.addWidget(button);self.action_buttons[key]=button
        for button in self.action_buttons.values():button.hide()
        content.adjustSize()
        available=safe_available_geometry().height()
        self.resize(980,min(720,max(560,available-48)))

    def on_section_changed(self,index):
        if index==1:self.chat_requested.emit()
        elif index==2:self.review_requested.emit()

    def open_chat(self,panel):
        if panel.parent() is not self.chat_page:
            panel.setParent(self.chat_page);self.chat_layout.addWidget(panel)
        self.chat_placeholder.hide();panel.show();self.sections.setCurrentIndex(1)

    def open_review(self,panel,label):
        index=self.review_tabs.indexOf(panel)
        if index<0:
            panel.setParent(self.review_tabs);index=self.review_tabs.addTab(panel,label)
        panel.show();self.sections.setCurrentIndex(2);self.review_tabs.setCurrentIndex(index)

    def sync_duration(self, minutes):
        self.duration_group.setExclusive(False)
        for b in self.choices:b.setChecked(self.duration_group.id(b)==minutes)
        self.duration_group.setExclusive(True)

    def closeEvent(self,event):
        self.hide();event.ignore()


class Companion(CareDelivery):
    """Coordinates task state and feedback. Future perception modules can call feedback()."""
    def __init__(self, store: Store, tray_enabled=True,music_autostart=None):
        self.store=store;self.session=FocusSession();self._accounted=False
        self.history=store.history;self.history.recover_incomplete();self.history_panel=None
        from .summary_service import SummaryService
        self.summary_service=SummaryService(store)
        self.session_card=None
        self.long_memory=LongTermMemory(store.path.parent);self.summary_service.memory=self.long_memory
        self.persona=PersonaProfile(store.path.parent,clock=lambda:self.history.clock())
        self.memory_panel=None
        self.schedule=ScheduleStore(store.path.parent,clock=lambda:self.history.clock())
        self.schedule.import_legacy_todos(self.long_memory)
        self.tool_runner=ChatToolRunner(
            self.schedule,self.long_memory,clock=lambda:self.history.clock(),
            persona=self.persona,
            on_schedule_change=self._on_schedule_changed,
            on_focus_start=self._start_focus_from_tool,
            on_persona_change=self._on_persona_changed,
        )
        self.memory_extractor=None
        self.schedule_panel=None
        self.quick_chat=None;self.quick_todo=None
        self._todo_count_rev=-1
        self.schedule_reminders_enabled=store.get('schedule_reminders_enabled',True) is not False
        self._last_schedule_scan=-float('inf')
        self._schedule_scan_revision=-1
        self._next_schedule_scan_at=0
        self._schedule_bubble_id=None
        self._schedule_bubble_at=0
        self._history_id=None;self._history_saved_elapsed=0.;self._last_checkpoint=-float('inf')
        self.reminder_gate=ReminderGate()
        self.coach=ProactiveCoach(store.get('proactive',{}),clock=lambda:self.session.clock())
        self.care_reflection=CareReflection()
        self._suspended_focus=None;self._presence_text='摄像头未观测'
        self._presence='unobserved'
        self.care_mode=store.get('companion_mode','supportive')
        if self.care_mode not in MODE_LABELS:self.care_mode='supportive'
        self.coach.delivery_scale=2/3 if self.care_mode=='supportive' else 1.
        self.audio_enabled=store.get('audio_sensing') is True
        self.audio_focus_only=store.get('audio_focus_only',True) is not False
        self.sigh_sensitivity=store.get('sigh_sensitivity','balanced')
        if self.sigh_sensitivity not in {'conservative','balanced','sensitive'}:self.sigh_sensitivity='balanced'
        self.activity_enabled=store.get('activity_sensing') is True
        self.activity_allow=store.get('activity_allow','')
        self.activity_distraction=store.get('activity_distraction','')
        self.read_care=store.get('read_care') is True
        self.audio_status='未开启' if not self.audio_enabled else ('等待开始专注' if self.audio_focus_only else '等待本地麦克风')
        self.activity_status='未开启' if not self.activity_enabled else '等待开始专注'
        self.audio_sensing=None;self.speech=None;self.companion_settings=None
        self._audio_closing=False;self._audio_resume_at=0.;self._quitting=False
        self._recording_personal_sigh=False;self._recording_cancel=Event()
        self.microphone_name = store.get('sigh_microphone', '') or ''
        self.sigh_evidence=SighEvidence();self._audio_round=None;self._memory_rest=None
        from .personal_sigh import PersonalSigh
        self.personal_sigh=PersonalSigh(store.path.parent/'personal_sigh.json')
        self.activity_sampler=probe_desktop_activity
        self.activity_tracker=DesktopActivityTracker()
        self._last_activity_poll=-float('inf');self._activity_round=None
        self._latest_visual_cues=None;self.ambient_cue=None
        self.state_estimator=MultimodalStateEstimator(VisionSettings.from_dict(self.store.get('vision',{})))
        self.companion_state=CompanionStateMachine();self.companion_mood=None
        self.memory=SupportMemory(store.path.parent)
        self.init_delivery()
        self.implicit_cues=ImplicitCueContext()
        self.summary_service.cue_context=lambda target: (self.implicit_cues.prompt(self.session.clock())
            if target==self.session.round_id else '')
        for key in ('audio_sigh_enabled','audio_sneeze_cough_enabled','audio_laughter_enabled'):
            setattr(self,key,store.get(key,True) is not False)
        self.vision_controller=None;self.camera_panel=None
        self.chat_panel=None
        self._last_chat_sent_at=None
        self._last_chat_session_id=None
        self.pet=PetWindow();self.panel=FocusPanel()
        self.panel.care_enabled.setChecked(self.coach.as_dict().get('enabled',True))
        self.panel.care_interval.setValue(self.coach.as_dict().get('interval_minutes',60))
        self.panel.care_enabled.toggled.connect(self.save_coach_settings)
        self.panel.care_interval.valueChanged.connect(self.save_coach_settings)
        self.panel.companion_settings.clicked.connect(self.show_companion_settings)
        self.panel.audio_requested.connect(self.request_audio_sensing)
        self.panel.microphone.setChecked(self.audio_enabled)
        self.panel.microphone.setText('关闭声音检测' if self.audio_enabled else '开启声音检测')
        self.panel.snooze_care.clicked.connect(self.toggle_care_snooze)
        self.music_enabled=bool(store.get('music_enabled',True))
        self.music_controller=MusicController(self.pet)
        self.music_controller.state_changed.connect(self.on_music_state)
        self.music_controller.busy_changed.connect(self.pet.music_card.set_busy)
        self.music_controller.command_finished.connect(self.pet.music_card.show_error)
        self.pet.music_command.connect(self.music_controller.command)
        QApplication.instance().aboutToQuit.connect(self.music_controller.shutdown)
        try:self.pet.set_scale(int(store.get("scale",100)))
        except (ValueError,TypeError):pass
        self.pet.set_topmost(bool(store.get("topmost",True)))
        self.pet.set_locked(bool(store.get('locked',False)))
        self.pet.set_edge_dock_enabled(store.get('edge_dock',True) is not False)
        self.pet._keep_expanded_check=self._pet_should_stay_expanded
        self.pet.set_bubbles_enabled(bool(store.get('bubbles',True)))
        try:
            minutes=max(1,min(120,int(store.get("minutes",25))))
        except (ValueError,TypeError):minutes=25
        self.panel.duration.setValue(minutes)
        self.panel.task.setText(str(store.get("task",""))[:80])
        self.panel.duration.valueChanged.connect(self.refresh)
        self.panel.start_requested.connect(self.toggle)
        self.panel.stop_requested.connect(self.stop)
        self.panel.rest_requested.connect(self.rest)
        self.panel.encourage.connect(self.encourage)
        self.panel.action_requested.connect(self.perform_action)
        self.panel.camera_requested.connect(self.show_camera)
        self.panel.history_requested.connect(self.show_history)
        self.panel.chat_requested.connect(self.show_chat)
        self.panel.memory_requested.connect(self.show_memory)
        self.panel.schedule_requested.connect(self.show_schedule)
        self.panel.review_requested.connect(self.refresh_review)
        self.pet.reminder_response.connect(self.respond_to_reminder)
        self.pet.touched.connect(self.touch)
        self.pet.open_panel.connect(self.open_focus_badge)
        self.panel.recover_pet_button.clicked.connect(self.recover_pet)
        self.pet.open_chat.connect(self.open_desk_chat)
        self.pet.open_quick_chat.connect(self.toggle_quick_chat)
        self.pet.open_quick_todo.connect(self.toggle_quick_todo)
        self.pet.play_requested.connect(self.toggle_play)
        self.pet.bubble.dismissed.connect(self._on_bubble_dismissed)
        self.company=CompanyDelivery(self)
        self.pet.pause_requested.connect(self.toggle)
        self.pet.quit_requested.connect(self.quit)
        self.pet.position_changed.connect(self.save_position)
        self.pet.scale_changed.connect(lambda _:self.save_position())
        self.tray_menu=self.create_menu();self.pet.menu=self.tray_menu
        self.panel.pet_settings.setMenu(self.tray_menu)
        self.quit_shortcut=QShortcut(QKeySequence("Ctrl+Q"),self.panel)
        self.quit_shortcut.activated.connect(self.quit)
        self.tray=None
        if tray_enabled:
            self.tray=QSystemTrayIcon(pet_icon(),self.pet);self.tray.setToolTip("猫咪 · 你的学习搭子")
            self.tray.setContextMenu(self.tray_menu)
            self.tray.activated.connect(self.tray_activated)
            self.tray.show()
        screen=safe_available_geometry(self.pet)
        anchor=self.store.get('anchor');pos=self.store.get("position")
        if isinstance(anchor,list) and len(anchor)==2 and all(isinstance(x,(int,float)) for x in anchor):
            self.pet.move_to_anchor(QPointF(anchor[0],anchor[1]))
        elif isinstance(pos,list) and len(pos)==2 and all(isinstance(x,int) for x in pos):
            point=QPoint(*pos)
            if any(s.availableGeometry().intersects(self.pet.rect().translated(point)) for s in QApplication.screens()):
                self.pet.move_bounded(point.toPointF())
            else:self.pet.move(screen.right()-self.pet.width()-38,screen.bottom()-self.pet.height()-18)
        else:self.pet.move(screen.right()-self.pet.width()-38,screen.bottom()-self.pet.height()-18)
        saved_dock=self.store.get('dock_edge')
        if self.pet.edge_dock_enabled and saved_dock in {'left','right','top'}:
            self.pet.dock_to_edge(saved_dock,hide=False,animate=False)
        self.timer=QTimer(self.pet);self.timer.timeout.connect(self.on_tick);self.timer.start(200)
        QApplication.instance().aboutToQuit.connect(self.summary_service.shutdown)
        QApplication.instance().aboutToQuit.connect(self.shutdown_audio)
        self.pet.show();self.feedback(self.startup_message(),"idle")
        self.refresh()
        if self.music_enabled and (tray_enabled if music_autostart is None else music_autostart):
            QTimer.singleShot(0,self.music_controller.start)

    def feedback(self,text,mood="encourage",notify=False):
        if self.pet.isVisible():self.pet.say(text,mood)
        if notify and self.tray:
            self.tray.showMessage("猫咪学习搭子",text,QSystemTrayIcon.MessageIcon.Information,8000)

    def save_coach_settings(self,*args):
        self.coach.configure(enabled=self.panel.care_enabled.isChecked(),interval_minutes=self.panel.care_interval.value())
        if not self.panel.care_enabled.isChecked():
            self.cancel_thoughts('disabled')
            self.company.cancel()
            self.company.forget_topic()
            self.ambient_cue=None
        else:self.cancel_thoughts('user_choice',{'break_due'})
        self.store.save(proactive=self.coach.as_dict())
        self.company.refresh_settings()

    def show_companion_settings(self):
        if self.companion_settings is None:
            from .companion_settings import CompanionSettings
            self.companion_settings=CompanionSettings(self.memory,mode=self.care_mode,
                audio=self.audio_enabled,activity=self.activity_enabled,reading=self.read_care,
                activity_allow=self.activity_allow,activity_distraction=self.activity_distraction,
                learning_mode=self.learning_mode,audio_focus_only=self.audio_focus_only,
                sigh_sensitivity=self.sigh_sensitivity,parent=self.panel)
            self.connect_delivery(self.companion_settings)
            self.company.connect_settings(self.companion_settings)
            self.companion_settings.directory_requested.connect(self.choose_summary_directory)
            self.companion_settings.directory_reset.connect(lambda:self.set_summary_directory(''))
            self.companion_settings.summary_path.setText(str(self.summary_service.output_dir))
            for key, check in self.companion_settings.audio_cues.items():
                check.setChecked(getattr(self,key))
            self.companion_settings.cue_changed.connect(self.set_cue_enabled)
            self.companion_settings.mode_changed.connect(self.set_care_mode)
            self.companion_settings.audio_changed.connect(self.request_audio_sensing)
            self.companion_settings.audio_focus_only_changed.connect(self.set_audio_focus_only)
            self.companion_settings.sigh_sensitivity_changed.connect(self.set_sigh_sensitivity)
            self.companion_settings.personal_sigh_requested.connect(self.import_personal_sigh)
            self.companion_settings.personal_sigh_record_requested.connect(self.record_personal_sigh)
            self.companion_settings.personal_sigh_clear_requested.connect(self.clear_personal_sigh)
            self.companion_settings.personal_sigh_recorded.connect(self.finish_personal_sigh_recording)
            self.companion_settings.microphone_changed.connect(self.set_sigh_microphone)
            self.companion_settings.activity_changed.connect(self.set_activity_sensing)
            self.companion_settings.activity_rules_changed.connect(self.set_activity_rules)
            self.companion_settings.reading_changed.connect(self.set_read_care)
        choice = self.companion_settings.microphone_choice
        choice.blockSignals(True)
        choice.clear()
        choice.addItem('系统默认', '')
        try:
            import sounddevice
            from .audio_sensing import microphone_choices
            default = sounddevice.query_devices(kind='input')['name']
            choice.setItemText(0, '系统默认 · ' + default)
            for name in microphone_choices(sounddevice):
                choice.addItem(name, name)
        except Exception:
            # Device enumeration is optional; the dialog must still offer system settings.
            pass
        if self.microphone_name and choice.findData(self.microphone_name) < 0:
            choice.addItem(self.microphone_name + '（未连接）', self.microphone_name)
        choice.setCurrentIndex(max(0, choice.findData(self.microphone_name)))
        choice.blockSignals(False)
        self.companion_settings.audio.blockSignals(True)
        self.companion_settings.audio.setChecked(self.audio_enabled)
        self.companion_settings.audio.blockSignals(False)
        self.companion_settings.audio_status.setText(self.audio_status)
        self.companion_settings.personal_sigh_status.setText(self._personal_sigh_status_text())
        self.companion_settings.activity_status.setText(self.activity_status)
        self.companion_settings.refresh_memory()
        self.company.refresh_settings()
        self.refresh_privacy()
        self.companion_settings.show();self.companion_settings.raise_()

    def choose_summary_directory(self):
        path=QFileDialog.getExistingDirectory(self.companion_settings,'选择 Markdown 总结目录',
                                               str(self.summary_service.output_dir))
        if path:self.set_summary_directory(path)

    def set_summary_directory(self,path):
        self.store.save(summary_directory=str(path))
        self.companion_settings.summary_path.setText(str(self.summary_service.output_dir))

    def set_care_mode(self,mode):
        if mode not in MODE_LABELS:return
        self.care_mode=mode;self.store.save(companion_mode=mode)
        self.company.cancel()
        self.company.refresh_settings()
        self.coach.delivery_scale=2/3 if mode=='supportive' else 1.
        self.cancel_thoughts('user_choice')
        self.sigh_evidence.reset();self.refresh()

    def toggle_care_snooze(self):
        self.reminder_gate.toggle_snooze()
        self.company.cancel()
        self.company.refresh_settings()
        self.cancel_thoughts('user_choice')
        if self.camera_panel is not None:
            self.camera_panel.policy.reset_evidence();self.camera_panel.update_reminder_controls()
        self.sigh_evidence.reset();self.ambient_cue=None;self.refresh()

    def set_audio_sensing(self,enabled):
        self.audio_enabled=enabled;self.store.save(audio_sensing=enabled)
        if not enabled:
            self.implicit_cues.events.clear()
            self._positive_until=-float('inf')
            self.cancel_thoughts('disabled', {'sigh','sneeze','cough'})
            self.sigh_evidence.reset()
        self.panel.microphone.blockSignals(True)
        self.panel.microphone.setChecked(enabled)
        self.panel.microphone.setText('关闭声音检测' if enabled else '开启声音检测')
        self.panel.microphone.blockSignals(False)
        if self.companion_settings is not None:
            self.companion_settings.audio.blockSignals(True)
            self.companion_settings.audio.setChecked(enabled)
            self.companion_settings.audio.blockSignals(False)
        self.sigh_evidence.reset();self.update_audio()
        self.refresh()

    def request_audio_sensing(self,enabled):
        if enabled and not self.store.get('audio_consent_seen',False):
            answer=QMessageBox.question(self.panel,'开启本地麦克风',
                '在本机检测叹气、喷嚏、咳嗽和笑声，不保存录音。可在陪伴设置中分别关闭。现在开启吗？',
                QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No)
            if answer!=QMessageBox.StandardButton.Yes:
                self.panel.microphone.setChecked(False)
                if self.companion_settings is not None:
                    self.companion_settings.audio.blockSignals(True)
                    self.companion_settings.audio.setChecked(False)
                    self.companion_settings.audio.blockSignals(False)
                return
            self.store.save(audio_consent_seen=True)
        self.set_audio_sensing(enabled)

    def set_audio_focus_only(self,enabled):
        self.audio_focus_only=bool(enabled);self.store.save(audio_focus_only=self.audio_focus_only)
        self.sigh_evidence.reset();self.update_audio()

    def set_cue_enabled(self,key,value):
        if key not in {'audio_sigh_enabled','audio_sneeze_cough_enabled','audio_laughter_enabled'}:
            return
        setattr(self,key,bool(value))
        self.store.save(**{key:bool(value)})
        if not value:
            kinds={'audio_sigh_enabled':('sigh',),'audio_sneeze_cough_enabled':('sneeze','cough'),
                   'audio_laughter_enabled':('laughter','smile')}[key]
            self.implicit_cues.discard(kinds)
            if 'sigh' in kinds:self.sigh_evidence.reset()
            if 'laughter' in kinds:self._positive_until=-float('inf')
            self.cancel_thoughts('disabled', kinds)
        if self.audio_sensing is not None:self.update_audio()

    def set_sigh_sensitivity(self,value):
        if value not in {'conservative','balanced','sensitive'}:return
        self.sigh_sensitivity=value;self.store.save(sigh_sensitivity=value)
        if self.audio_sensing is not None and hasattr(self.audio_sensing,'set_sensitivity'):
            self.audio_sensing.set_sensitivity(value)

    def _personal_sigh_status_text(self):
        if self.personal_sigh.templates:
            suffix = '（256 维向量）' if self.personal_sigh.use_embedding else ''
            return f'已保存 {len(self.personal_sigh.templates)} 段个人叹气特征{suffix}'
        if self.personal_sigh.legacy_ignored:
            return '个人特征已升级为 256 维向量，旧版特征已停用，请重新录制或导入叹气样本'
        return '尚未导入个人叹气样本'

    def import_personal_sigh(self):
        path, _ = QFileDialog.getOpenFileName(
            self.companion_settings, '导入叹气样本', '', 'WAV 音频 (*.wav)')
        if not path:
            return
        try:
            self.personal_sigh.add_wav(path)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self.companion_settings, '无法导入叹气样本', str(error))
            return
        self.companion_settings.personal_sigh_status.setText(self._personal_sigh_status_text())

    def clear_personal_sigh(self):
        self.personal_sigh.clear()
        self.companion_settings.personal_sigh_status.setText(self._personal_sigh_status_text())

    def record_personal_sigh(self):
        if self._recording_personal_sigh:
            return
        self._recording_personal_sigh=True
        self._recording_cancel.clear()
        self.companion_settings.personal_sigh_record_button.setEnabled(False)
        self.companion_settings.personal_sigh_button.setEnabled(False)
        self.companion_settings.personal_sigh_clear_button.setEnabled(False)
        self.companion_settings.microphone_choice.setEnabled(False)
        self.companion_settings.personal_sigh_status.setText('正在打开麦克风…')
        name = self.microphone_name
        audio_sensing = self.audio_sensing
        cancel = self._recording_cancel
        settings_dialog = self.companion_settings
        personal_sigh = self.personal_sigh
        self.update_audio()

        def emit_progress(text):
            if cancel.is_set():
                return
            try:
                settings_dialog.recording_progress.emit(text)
            except RuntimeError:
                pass

        def emit_done(payload, err):
            if cancel.is_set():
                return
            try:
                settings_dialog.personal_sigh_recorded.emit(payload, err)
            except RuntimeError:
                pass

        def capture():
            try:
                if audio_sensing is not None and hasattr(audio_sensing, 'wait_for_release'):
                    audio_sensing.wait_for_release(1.5)
                else:
                    time.sleep(0.15)
                if cancel.is_set():
                    return
                import sounddevice
                from .audio_sensing import _input_format, microphone_index
                from .personal_sigh import SAMPLE_RATE
                from .surround_sound import resample_audio
                index = microphone_index(sounddevice, name)
                rate, channels = _input_format(sounddevice, index)
                device = sounddevice.query_devices(index, kind='input')['name']
                chunks = []
                peak = -60.0
                with sounddevice.InputStream(device=index, samplerate=rate, channels=channels, dtype='float32') as stream:
                    for part in range(16):
                        if cancel.is_set():
                            return
                        emit_progress(
                            f'{device} · 请自然叹气，剩余 {4 - part // 4} 秒' +
                            (f' · 峰值 {peak:.0f} dBFS' if chunks else ''))
                        data, overflow = stream.read((part + 1) * rate // 4 - part * rate // 4)
                        if overflow:
                            raise RuntimeError('录音中断，请关闭占用麦克风的程序后重试。')
                        chunks.append(data)
                        peak = 20 * np.log10(max(float(np.max(np.abs(data))), 1e-6))
                if cancel.is_set():
                    return
                emit_progress('正在提取个人叹气特征…')
                audio = np.concatenate(chunks)
                mono = audio[:, np.argmax(np.mean(audio * audio, axis=0))]
                samples = resample_audio(mono, rate, SAMPLE_RATE)
                feature = personal_sigh.extract_sample_feature(samples)
                emit_done(('feature', feature), '')
            except Exception as error:
                emit_done(None, str(error))

        Thread(target=capture, name='momo-personal-sigh-recording', daemon=True).start()

    def finish_personal_sigh_recording(self, samples, error):
        self._recording_personal_sigh=False
        if self.companion_settings is None:
            return
        self.companion_settings.personal_sigh_record_button.setEnabled(True)
        self.companion_settings.personal_sigh_button.setEnabled(True)
        self.companion_settings.personal_sigh_clear_button.setEnabled(True)
        self.companion_settings.microphone_choice.setEnabled(True)
        if not error:
            try:
                if isinstance(samples, tuple) and len(samples) == 2 and samples[0] == 'feature':
                    self.personal_sigh.add_feature(samples[1])
                else:
                    self.personal_sigh.add_samples(samples)
            except (OSError, ValueError) as failure:
                error=str(failure)
        self.companion_settings.personal_sigh_status.setText(
            error or self._personal_sigh_status_text())
        self.update_audio()

    def set_sigh_microphone(self, name):
        self.microphone_name = name
        self.store.save(sigh_microphone=name)
        if self.audio_sensing is not None:
            self.audio_sensing.set_microphone(name)
            self.update_audio()

    def set_activity_sensing(self,enabled):
        self.activity_enabled=bool(enabled);self.store.save(activity_sensing=self.activity_enabled)
        self.cancel_thoughts('user_choice')
        self.activity_tracker.reset();self._last_activity_poll=-float('inf')
        if not self.activity_enabled:self.ambient_cue=None
        self.update_activity();self.refresh()

    def set_activity_rules(self,allow,distraction):
        self.activity_allow=str(allow)[:500]
        self.activity_distraction=str(distraction)[:500]
        self.store.save(activity_allow=self.activity_allow,
                        activity_distraction=self.activity_distraction)
        self.activity_tracker.reset()
        self._last_activity_poll=-float('inf')
        self.update_activity()

    def set_activity_status(self,status):
        self.activity_status=status
        if self.companion_settings is not None:
            self.companion_settings.activity_status.setText(status)

    def update_activity(self):
        s=self.session
        studying=s.kind=='focus' and s.status==Status.RUNNING
        round_id=s.round_id if studying else None
        if round_id!=self._activity_round:
            self._activity_round=round_id;self.activity_tracker.reset();self._last_activity_poll=-float('inf')
        if not self.activity_enabled:
            self.set_activity_status('桌面感知已关闭');return
        if not studying:
            self.set_activity_status('开始专注后启用本地桌面感知');return
        now=s.clock()
        if now-self._last_activity_poll>=1.0 or self._last_activity_poll>now:
            self._last_activity_poll=now
            rules=lambda value: tuple(part.strip() for part in value.replace('，',',').split(',') if len(part.strip())>=2)
            if self.activity_sampler is probe_desktop_activity:
                sample=self.activity_sampler(now,goal=s.task,
                    allow_rules=rules(self.activity_allow),
                    distraction_rules=rules(self.activity_distraction))
            else:
                sample=self.activity_sampler(now)
            summary=self.activity_tracker.update(sample)
            cat_label={'study':'学习相关','entertainment':'明确分心','companion':'本助手','neutral':'无法判断','unknown':'无法读取'}.get(summary.category,'无法判断')
            self.set_activity_status(f'本地桌面感知中 · 前台：{cat_label} · 空闲 {summary.idle_seconds:.0f}s')

    def receive_visual_cues(self,cues):
        self._latest_visual_cues=cues
        now=self.session.clock()
        if (cues and cues.valid_face and 0<=now-cues.timestamp<=2
                and cues.smile_score>=.45 and cues.smile_seconds>=.4):
            self._positive_until=now+12
            self.implicit_cues.observe('smile',now)
        self.evaluate_multimodal_state()

    def evaluate_multimodal_state(self):
        s=self.session
        studying=s.kind=='focus' and s.status==Status.RUNNING and s.remaining>0
        has_inputs=(self._latest_visual_cues is not None) or self.activity_enabled or self.audio_enabled
        if not studying or not has_inputs:
            self.ambient_cue=None
            return None
        now=s.clock()
        timing=self.care_timing()
        estimate=self.state_estimator.evaluate(
            now,
            focus_active=True,
            learning_mode=self.learning_mode(),
            care_mode=self.care_mode,
            presence=timing.presence,
            visual=self._latest_visual_cues,
            activity=self.activity_tracker.latest if self.activity_enabled and self.activity_tracker.latest.timestamp>0 else None,
            sigh_recent=self.sigh_evidence.near(now),
            smile_or_laugh_recent=now < self._positive_until,
            snoozed=self.reminder_gate.snoozed,
            confused_paused=self.reminder_gate.confused_paused,
            distracted_paused=self.reminder_gate.distracted_paused,
            record_behaviors=self.state_estimator.settings.record_behaviors,
            wall_now=s.wall_clock(),
        )
        for behavior in estimate.behavior_events:
            self.receive_behavior(behavior)
        cue_kind='confused' if estimate.ambient_cue=='thinking_cue' else 'distracted'
        self.ambient_cue=(estimate.ambient_cue if self.panel.care_enabled.isChecked()
                          and self.delivery_overrides.get(cue_kind)!='off' and timing.available
                          and not self.recent_chat() else None)
        event=estimate.feedback_event or estimate.deferred_event
        if event is not None:
            delivered=self.route_care_event(event,'multimodal')
            self.state_estimator.acknowledge_delivery(event,bool(delivered),now,
                handled=self._handled_candidate is event)
            return delivered
        return None

    def set_read_care(self,enabled):
        self.read_care=enabled;self.store.save(read_care=enabled)

    def speech_service(self):
        if self.speech is None:
            from .speech import LocalSpeech
            self.speech=LocalSpeech(self.pet)
            self.speech.state_changed.connect(self.on_speech_state)
        return self.speech

    def on_speech_state(self,*args):
        self.sigh_evidence.reset()
        self._audio_resume_at=time.monotonic()+1
        self.update_audio()

    def set_audio_status(self,status):
        self.audio_status=status
        if self.panel is not None:self.panel.sensor_status.setText(
            ('麦克风：'+status if self.audio_enabled else '麦克风未开启')+' · 摄像头：'+self._presence_text)
        if self.companion_settings is not None:
            self.companion_settings.audio_status.setText(status)

    def update_audio(self):
        if self._audio_closing:return
        s=self.session
        focus=s.kind=='focus' and s.status==Status.RUNNING and s.remaining>0
        camera_live=(self.vision_controller is not None and self.vision_controller.state in {'starting','previewing','running'}
                     and self.camera_panel is not None and not getattr(self.camera_panel,'_video_mode',False))
        studying=focus or (not self.audio_focus_only and s.status in {Status.IDLE,Status.COMPLETED}
                           and (not camera_live or self._presence=='present'))
        round_id=s.round_id if focus else 'idle' if studying else None
        if round_id!=self._audio_round:
            self._audio_round=round_id;self.sigh_evidence.reset()
        enabled=self.audio_enabled and any((self.audio_sigh_enabled,self.audio_sneeze_cough_enabled,
                                            self.audio_laughter_enabled))
        if self.audio_sensing is None:
            if not enabled:return
            from .audio_sensing import AudioSensing
            self.audio_sensing=AudioSensing(self.pet,personal_sigh=self.personal_sigh,microphone=self.microphone_name)
            if hasattr(self.audio_sensing,'set_sensitivity'):
                self.audio_sensing.set_sensitivity(self.sigh_sensitivity)
            self.audio_sensing.candidate.connect(self.receive_sigh)
            self.audio_sensing.status_changed.connect(self.set_audio_status)
        self.audio_sensing.update(enabled=enabled,studying=studying,
            inhibited=(self._recording_personal_sigh or bool(self.speech and self.speech.busy)
                       or time.monotonic()<self._audio_resume_at))

    def shutdown_audio(self):
        self._audio_closing=True
        if self.audio_sensing is not None:self.audio_sensing.shutdown()
        if self.speech is not None:self.speech.shutdown()

    def learning_mode(self):
        if self.camera_panel is not None:return self.camera_panel.settings.learning_mode
        return VisionSettings.from_dict(self.store.get('vision',{})).learning_mode

    def care_timing(self):
        camera_live=(self.camera_panel is not None and self.vision_controller is not None
            and self.vision_controller.state in {'starting','previewing','running'}
            and not getattr(self.camera_panel,'_video_mode',False))
        presence=self._presence if camera_live else 'unobserved'
        chatting=((self.chat_panel is not None and self.chat_panel.isVisible()
            and ((not self.panel.isMinimized() and self.chat_panel.isActiveWindow()) or self.chat_panel.client.busy))
            or (self.quick_chat is not None and self.quick_chat.isVisible()
            and (self.quick_chat.isActiveWindow() or (self.chat_panel is not None and self.chat_panel.client.busy))))
        return CareTiming(self.care_mode,presence,self.pet.playing or chatting or bool(self.speech and self.speech.busy))

    def receive_nvv(self,candidate):
        now=self.session.clock()
        kind=candidate.kind
        if (not self.audio_enabled or self._audio_closing or not candidate.acoustic_ok
                or not 0 <= now-candidate.timestamp <= 2 or time.monotonic()<self._audio_resume_at
                or not .48<=candidate.score<=1 or (candidate.playback_active and candidate.score<.82)
                or self.care_timing().presence in {'away','unknown'}
                or self.session.status!=Status.RUNNING or self.session.kind!='focus'):
            return
        vis=self._latest_visual_cues
        smiling=bool(vis and vis.valid_face and abs(candidate.timestamp-vis.timestamp)<=2 and vis.smile_score>=.45)
        if kind=='laughter':
            if self.audio_laughter_enabled and smiling:
                self.implicit_cues.observe(kind,now,playback=candidate.playback_active,smile=True)
                self._positive_until=now+20
                self.record_decision(kind,'audio',stage='cue')
            return
        if kind not in {'sneeze','cough'} or not self.audio_sneeze_cough_enabled:return
        self._audio_score=candidate.score
        if not self.implicit_cues.observe(kind,now):
            self.record_decision(kind,'audio',stage='cue')
            return
        self.offer_water_or_tissue(kind,'audio',20)

    def offer_water_or_tissue(self,kind,source,ttl):
        decision,tier,scale=self.assess_support(kind)
        if (decision.action=='silent' or self.reminder_gate.paused(kind) or self.reminder_gate.snoozed or not self.panel.care_enabled.isChecked()
                or not self.pet.isVisible() or self.care_timing().presence in {'away','unknown'}):
            return
        candidate_id=uuid4().hex
        self.ambient(kind,source,tier,scale,candidate_id=candidate_id,decision=decision)
        if tier!='bubble' or self.care_mode=='quiet' or not self.pet.bubbles_enabled:return
        text={'sneeze':'纸巾放在手边啦。方便时喝口温水吧。','cough':'先缓一缓，喝口温水润润嗓子吧。',
              'hydrate':'趁这个空当，喝口水、看看远处吧。'}[kind]
        self.defer_event(FeedbackEvent(kind,text,'care'),source,ttl=ttl,
                         decision=decision,candidate_id=candidate_id)

    def receive_sigh(self,candidate):
        if getattr(candidate,'kind','sigh')!='sigh':
            return self.receive_nvv(candidate)
        if not self.audio_sigh_enabled:return
        s=self.session;timing=self.care_timing()
        focus=s.kind=='focus' and s.status==Status.RUNNING and s.remaining>0
        camera_live=(self.vision_controller is not None and self.vision_controller.state=='running'
                     and self.camera_panel is not None and not getattr(self.camera_panel,'_video_mode',False))
        if camera_live and self._presence!='present':
            self.set_audio_status('已检测到声音候选 · 摄像头未确认在位，暂缓提醒')
            return
        if timing.occupied:
            self.set_audio_status('已检测到声音候选 · 正在聊天或播报，暂缓提醒')
            return
        if (not self.audio_enabled or self._audio_closing or time.monotonic()<self._audio_resume_at
                or (not focus and self.audio_focus_only)
                or (not focus and s.status not in {Status.IDLE,Status.COMPLETED})
                or self.reminder_gate.sigh_paused or self.reminder_gate.snoozed
                or not timing.available or not self.panel.care_enabled.isChecked()
                or not candidate.acoustic_ok):return
        visual='neutral'
        if camera_live:
            visual=self.camera_panel.visual_cues.sigh_visual_check(candidate.timestamp)
            if visual=='speaking':
                self.set_audio_status('本地音频感知中 · 连续说话已过滤');return
        if not camera_live and candidate.playback_active:return
        if candidate.playback_active and visual!='corroborated':return
        if not camera_live and candidate.score<.45:return
        self._audio_score=candidate.score
        if 0<=s.clock()-candidate.timestamp<=2:
            self.implicit_cues.observe('sigh',s.clock())
        vis=self._latest_visual_cues
        fatigue=bool(vis and 0<=s.clock()-vis.timestamp<=2 and
                     (vis.yawn_count_120s or vis.eyes_closed_seconds>=1.2 or vis.perclos_30s>=.25))
        # New sensor events need a second cue. Preserve legacy explicit SighCandidate behavior.
        from .audio_sensing import AudioCueEvent
        mode='balanced' if isinstance(candidate,AudioCueEvent) and candidate.source!='personal' else self.care_mode
        if self.sigh_evidence.observe(candidate.timestamp,s.clock(),mode,
                                      corroborated=visual=='corroborated' or fatigue):
            self.set_audio_status('本地音频感知中 · 最近一次叹气已记录')
            self.route_care_event(FeedbackEvent('sigh','想歇一下，还是聊聊刚才卡在哪里？','care'),'audio')
        self.refresh()

    def update_coach(self,notify=True):
        s=self.session
        now=s.clock()
        self.coach.update(focus_active=s.kind=='focus' and s.status==Status.RUNNING and s.remaining>0,
            rest_active=s.kind=='break' and s.status==Status.RUNNING, enabled=False, now=now)
        if (not notify or not self.panel.care_enabled.isChecked() or not self.care_timing().available
                or not self.pet.isVisible() or not self.pet.bubbles_enabled or self.reminder_gate.snoozed):
            return None
        if 'break_due' in self.thoughts.pending:return None
        event=self.coach.pending_break(now)
        return event if event and self.route_care_event(event,'coach') else None

    def route_vision_event(self,event):
        delivered=self.route_care_event(event,'vision')
        if self.camera_panel is not None:
            self.camera_panel.reminder_result(event,bool(delivered) or self._handled_candidate is event)
        return delivered


    def review_care_candidate(self,event,*,strategy=''):
        now=self.session.clock()
        last_chat_seconds=(max(0.,now-self._last_chat_sent_at)
            if self._last_chat_sent_at is not None and self._last_chat_session_id==self.session.round_id else None)
        recent_user_text=''
        if last_chat_seconds is not None and last_chat_seconds <= 600 and self.chat_panel is not None:
            for turn in reversed(self.chat_panel._turns):
                if turn.get('session_id')==self.session.round_id and turn.get('user_text'):
                    recent_user_text=turn['user_text']
                    break
        estimate=self.state_estimator.latest
        context=CareContext(task=self.session.task,strategy=strategy,
            focus_active=self.session.kind=='focus' and self.session.status==Status.RUNNING,
            presence=self.care_timing().presence,
            confused_level=estimate.confused_level,distracted_level=estimate.distracted_level,
            last_chat_seconds=last_chat_seconds,recent_user_text=recent_user_text,
            chat_protection_seconds=CHAT_PROTECTION_SECONDS)
        return self.care_reflection.review(event,context)

    def create_menu(self):
        menu=QMenu(self.pet)
        menu.addAction('快速聊天',self.show_quick_chat)
        menu.addAction('待办与日程',self.show_quick_todo)
        menu.addAction('陪伴中心（专注与回顾）',self.show_panel)
        menu.addAction('视觉陪伴 · 摄像头',self.show_camera)
        self.snooze_action=menu.addAction('安静一会儿',self.toggle_care_snooze)
        menu.addSeparator()
        motions=menu.addMenu("互动动作")
        self.play_action = motions.addAction("逗猫棒", self.toggle_play)
        motions.addSeparator()
        for key, label in ACTION_LABELS.items():
            motions.addAction(label,lambda checked=False,k=key:self.perform_action(k))
        more=menu.addMenu('桌宠与高级设置')
        self.pause_action=more.addAction("暂停学习",self.toggle)
        self.visibility_action=more.addAction("隐藏桌宠",self.toggle_pet)
        self.top_action=more.addAction("始终置顶");self.top_action.setCheckable(True)
        self.top_action.triggered.connect(self.toggle_topmost)
        self.lock_action=more.addAction('锁定位置');self.lock_action.setCheckable(True)
        self.lock_action.triggered.connect(self.toggle_locked)
        self.edge_dock_action=more.addAction('边缘半隐藏停靠');self.edge_dock_action.setCheckable(True)
        self.edge_dock_action.triggered.connect(self.toggle_edge_dock)
        self.bubbles_action=more.addAction('显示气泡提示');self.bubbles_action.setCheckable(True)
        self.bubbles_action.triggered.connect(self.toggle_bubbles)
        self.size_menu=more.addMenu("桌宠大小")
        self.scale_group=QActionGroup(menu);self.scale_actions={}
        for percent in (70,85,100,125,150,160):
            action=self.size_menu.addAction(f"{percent}%");action.setCheckable(True)
            action.triggered.connect(lambda checked=False,s=percent:self.pet.set_scale(s))
            self.scale_group.addAction(action);self.scale_actions[percent]=action
        self.size_menu.addSeparator()
        self.size_menu.addAction("恢复默认大小",lambda:self.pet.set_scale(100))
        self.recover_action=more.addAction('找回桌宠 · 回到右下角',self.recover_pet)
        more.addSeparator()
        music=more.addMenu('QQ 音乐联动')
        self.music_action=music.addAction('自动显示音乐条');self.music_action.setCheckable(True)
        self.music_action.setChecked(self.music_enabled);self.music_action.triggered.connect(self.toggle_music)
        self.music_status=music.addAction('等待 QQ 音乐播放');self.music_status.setEnabled(False)
        self.music_toggle = music.addAction('播放 QQ 音乐', self.toggle_music_playback)
        self.music_toggle.setEnabled(False)
        self.music_controller.busy_changed.connect(self.music_command_busy)
        music.addAction('重新检测 QQ 音乐',self.retry_music)
        more.addAction('陪伴设置（角色 / 隐私 / 提醒）',self.show_companion_settings)
        more.addAction('完整聊天面板',self.open_desk_chat)
        more.addAction('学习记录',self.show_history)
        more.addAction('长期记忆与说话风格',self.show_memory)
        samples=more.addMenu('发送示例提醒')
        samples.addAction('示例：手机提醒',lambda:self.send_sample('phone'))
        samples.addAction('示例：眉部关怀',lambda:self.send_sample('care'))
        samples.addAction('示例：困惑关怀',lambda:self.send_sample('confused'))
        samples.addAction('示例：分心提醒',lambda:self.send_sample('distracted'))
        menu.addSeparator();menu.addAction("退出桌宠",self.quit)
        menu.aboutToShow.connect(self.sync_menu)
        return menu

    def sync_menu(self):
        self.play_action.setText("收起逗猫棒" if self.pet.playing else "逗猫棒")
        self.music_action.setChecked(self.music_enabled)
        self.snooze_action.setText('恢复主动关怀' if self.reminder_gate.snoozed else '安静一会儿')
        self.visibility_action.setText("隐藏桌宠" if self.pet.isVisible() else "显示桌宠")
        self.pause_action.setText("继续学习" if self.session.status==Status.PAUSED else "暂停学习")
        self.pause_action.setEnabled(self.session.status in {Status.RUNNING,Status.PAUSED})
        self.top_action.setChecked(bool(self.pet.windowFlags() & Qt.WindowType.WindowStaysOnTopHint))
        self.lock_action.setChecked(self.pet.position_locked)
        self.edge_dock_action.setChecked(self.pet.edge_dock_enabled)
        self.bubbles_action.setChecked(self.pet.bubbles_enabled)
        self.size_menu.setTitle(f"桌宠大小 · {self.pet.scale_percent}%")
        for value,action in self.scale_actions.items():action.setChecked(value==self.pet.scale_percent)

    def on_music_state(self,state):
        self.pet.set_music_state(state)
        self.music_status.setText(state.message)
        self.music_status.setToolTip(state.message)
        self.music_toggle.setText('暂停 QQ 音乐' if state.status == 'playing' else '播放 QQ 音乐')
        self.music_toggle.setEnabled(state.can_toggle and not self.music_controller.busy)

    def toggle_music_playback(self):
        self.music_controller.command('toggle', self.music_controller.state.session_id)

    def music_command_busy(self, busy):
        self.music_toggle.setEnabled(self.music_controller.state.can_toggle and not busy)

    def toggle_music(self,enabled):
        self.music_enabled=bool(enabled);self.store.save(music_enabled=self.music_enabled)
        if self.music_enabled:self.music_controller.start()
        else:self.music_controller.stop()

    def retry_music(self):
        if self.music_enabled:self.music_controller.retry()

    def shutdown_music(self):self.music_controller.shutdown();self.pet._music_timer.stop()

    def toggle_pet(self):
        self.pet.hide() if self.pet.isVisible() else self.show_pet()

    def toggle_topmost(self,enabled):
        self.pet.set_topmost(enabled);self.store.save(topmost=enabled)
        if self.quick_chat is not None:self.quick_chat.sync_topmost(enabled)
        if self.quick_todo is not None:self.quick_todo.sync_topmost(enabled)

    def toggle_locked(self,locked):
        self.pet.set_locked(locked);self.store.save(locked=locked)

    def toggle_edge_dock(self,enabled):
        self.pet.set_edge_dock_enabled(enabled);self.store.save(edge_dock=bool(enabled),dock_edge=self.pet.dock_edge)

    def _pet_should_stay_expanded(self):
        return any(w is not None and w.isVisible() for w in (self.quick_chat,self.quick_todo,self.session_card,self.pet.desktop_play))

    def toggle_bubbles(self,enabled):
        self.pet.set_bubbles_enabled(enabled);self.store.save(bubbles=enabled)

    def recover_pet(self):
        self.pet.ensure_on_screen();self.pet.reset_position();self.show_pet()

    def tray_activated(self,reason):
        if reason==QSystemTrayIcon.ActivationReason.Trigger:self.show_pet()
        elif reason==QSystemTrayIcon.ActivationReason.DoubleClick:self.restore()

    def restore(self):
        self.show_pet();self.show_panel()

    def touch(self,region):
        self.companion_state.note_interaction(self.session.clock())
        key={"head":"pet","body":"poke","tail":"tail"}.get(region,"pet")
        self.perform_action(key)

    def toggle_play(self):
        if self.pet.playing:
            self.pet.end_play()
            return
        self.companion_state.note_interaction(self.session.clock())
        if not self.pet.isVisible() or self.pet.isMinimized():
            self.show_pet()
        for popup in (self.quick_chat, self.quick_todo):
            if popup is not None:
                popup.hide()
        self.pet.start_play()

    def perform_action(self,key):
        text=self.persona.pet_line(key)
        self.show_pet()
        if text:
            self.feedback(text,key)
        else:
            self.pet._mood_timer.stop()
            self.pet.dismiss_bubble()
            self.pet.canvas.set_action(key)

    def show_pet(self):
        from .virtual_desktop import bring_to_current_desktop
        self.pet.end_play()
        if self.pet.isMinimized():
            self.pet.showNormal()
        self.pet.show()
        bring_to_current_desktop(self.pet)
        self.pet.ensure_on_screen();self.pet.raise_()
        if self.pet.dock_edge and self.pet._dock_hidden:
            self.pet.expand_dock(animate=True)
            self.pet._dock_hide_timer.start()

    def open_focus_badge(self):
        if (self.ambient_cue and self.session.status==Status.RUNNING and self.session.kind=='focus'
                and self.panel.care_enabled.isChecked() and not self.reminder_gate.snoozed):
            self.cancel_thoughts('user_choice',{'confused','sigh','care','distracted'})
            self.start_support('','hint' if self.ambient_cue=='thinking_cue' else 'refocus')
        else:self.show_panel()

    def show_panel(self):
        self.panel.sections.setCurrentIndex(0)
        if not self.panel.isVisible():
            area=safe_available_geometry(self.pet)
            target_x=self.pet.x()-self.panel.width()-18
            x=max(area.left()+16,min(target_x,area.right()-self.panel.width()-16))
            y=max(area.top()+16,min(self.pet.y()-120,area.bottom()-self.panel.height()-16))
            self.panel.move(x,y)
        self.panel.showNormal();self.panel.raise_();self.panel.activateWindow()

    def show_center_section(self,index):
        if not self.panel.isVisible():
            area=safe_available_geometry(self.pet)
            self.panel.resize(min(980,area.width()-32),min(760,area.height()-40))
            self.panel.move(area.center()-self.panel.rect().center())
        self.panel.showNormal();self.panel.sections.setCurrentIndex(index)
        self.panel.raise_();self.panel.activateWindow()

    def refresh_review(self):
        stats=self.store.today()
        self.panel.review_summary.setText(f"今天已专注 {stats['seconds']//60} 分钟 · 完成 {stats['completed']} 轮")
        open_schedules=self.schedule.items(status='open',limit=3)
        open_questions=self.long_memory.items('open_question','open',3)
        lines=[]
        for item in open_schedules:
            when=schedule_display(item['start_at'] or item['due_at']) if (item['start_at'] or item['due_at']) else ''
            prefix='日程：' if item['kind']=='event' else '待办：'
            lines.append(prefix+(when+' ' if when else '')+item['title'][:90])
        for item in open_questions:
            if len(lines)>=4:break
            lines.append('待解决：'+item['content'][:90])
        self.panel.review_items.setText('\n'.join(lines) if lines else '暂无未解决问题或待办。')

    def show_camera(self):
        if self.camera_panel is None:
            from .camera import VisionController
            from .camera_ui import CameraPanel
            self.vision_controller=VisionController(self.pet)
            self.vision_controller.state_changed.connect(self.receive_camera_state)
            QApplication.instance().aboutToQuit.connect(self.vision_controller.shutdown)
            self.camera_panel=CameraPanel(self.vision_controller,
                VisionSettings.from_dict(self.store.get('vision',{})),
                context=lambda:(self.session.kind=='focus' and self.session.status==Status.RUNNING and self.session.remaining>0,
                                self.pet.isVisible()),gate=self.reminder_gate)
            self.camera_panel.setWindowIcon(pet_icon())
            self.camera_panel.settings_changed.connect(self.on_vision_settings)
            self.camera_panel.feedback_requested.connect(self.route_vision_event)
            self.camera_panel.behavior_ready.connect(self.receive_behavior)
            self.camera_panel.presence_changed.connect(self.receive_presence)
            self.camera_panel.visual_cues_ready.connect(self.receive_visual_cues)
            self.camera_panel.mirror.setChecked(bool(self.store.get('vision_mirror',True)))
            self.camera_panel.mirror.toggled.connect(lambda value:self.store.save(vision_mirror=value))
            self.camera_panel.scan()
        if not self.camera_panel.isVisible():
            area=safe_available_geometry(self.pet)
            self.camera_panel.move(area.center()-self.camera_panel.rect().center())
        self.camera_panel.showNormal();self.camera_panel.raise_();self.camera_panel.activateWindow()

    def show_history(self):
        if self.history_panel is None:
            from .history_ui import HistoryPanel
            self.history_panel=HistoryPanel(self.history,lambda:self.checkpoint_round(force=True),self.can_control_reminder,
                store=self.store,summary_service=self.summary_service)
            self.history_panel.setWindowIcon(pet_icon())
            self.history_panel.response_requested.connect(self.respond_to_reminder)
            self.history_panel.sample_requested.connect(self.send_sample)
        self.panel.open_review(self.history_panel,'学习记录')
        self.show_center_section(2)

    def show_memory(self):
        if self.memory_panel is None:
            from .memory_ui import MemoryPanel
            self.memory_panel=MemoryPanel(self.long_memory,self.persona);self.memory_panel.setWindowIcon(pet_icon())
            self.memory_panel.persona_changed.connect(self._on_persona_changed)
            self.memory_panel.memory_erased.connect(self.company.forget_topic)
            self.memory_panel.memory_changed.connect(self.company.refresh_settings)
        self.memory_panel.refresh_data()
        self.panel.open_review(self.memory_panel,'长期记忆')
        self.show_center_section(2)

    def _on_persona_changed(self):
        if self.memory_panel is not None and self.memory_panel.isVisible():
            self.memory_panel.refresh_data()

    def _on_auto_memory_learned(self,summary,receipt):
        if self.memory_panel is not None and self.memory_panel.isVisible():
            self.memory_panel.refresh_data()
        if self.chat_panel is not None:
            turn_id=(receipt.get('payload') or {}).get('turn_id')
            self.chat_panel.attach_receipt(turn_id,receipt,summary)

    def show_schedule(self):
        if self.schedule_panel is None:
            from .schedule_ui import SchedulePanel
            self.schedule_panel=SchedulePanel(self.schedule,self.schedule_reminders_enabled)
            self.schedule_panel.focus_requested.connect(self.apply_chat_task)
            self.schedule_panel.reminders_changed.connect(self.set_schedule_reminders_enabled)
            self.schedule_panel.schedule_changed.connect(self._on_schedule_changed)
        self.schedule_panel.refresh_data()
        self.panel.open_review(self.schedule_panel,'待办与日程')
        self.show_center_section(2)

    def _sync_todo_memory(self,action,title):
        key=''.join(str(title or '').split()).lower()
        if not key:return
        for item in self.long_memory.items('todo'):
            if ''.join(item['content'].split()).lower()!=key:continue
            if action=='complete':self.long_memory.set_status(item['id'],'done')
            elif action=='reopen':self.long_memory.set_status(item['id'],'open')
            elif action=='delete':self.long_memory.forget(item['id'])

    def _on_schedule_changed(self,action,title):
        self.company.task_changed(action)
        if action in {'complete','reopen','delete'}:
            self._sync_todo_memory(action,title)
        self._refresh_schedule_views()

    def _refresh_schedule_views(self):
        if self.schedule_panel is not None:self.schedule_panel.refresh_data()
        if self.quick_todo is not None:self.quick_todo.refresh_data()
        if self.memory_panel is not None and self.memory_panel.isVisible():self.memory_panel.refresh_data()
        self._update_todo_badge(force=True)

    def _update_todo_badge(self,force=False):
        if not force and self.schedule.revision==self._todo_count_rev:return
        self._todo_count_rev=self.schedule.revision
        self.pet.set_todo_count(self.schedule.open_count())

    def _on_bubble_dismissed(self):
        if self._schedule_bubble_id is not None:
            self._schedule_bubble_id=None
            self._last_schedule_scan=-float('inf')

    def set_schedule_reminders_enabled(self,enabled):
        self.schedule_reminders_enabled=bool(enabled)
        self.store.save(schedule_reminders_enabled=self.schedule_reminders_enabled)

    def startup_message(self):
        today=local_day(self.history.clock())
        prefix=(self.persona.user_name+'，') if self.persona.user_name else ''
        rows=(self.schedule.items(status='open',start_day=today,end_day=today)
              if self.store.get('schedule_opening_day')!=today else [])
        if rows:
            self.store.save(schedule_opening_day=today)
            nearest=rows[0]
            return f'{prefix}今天有 {len(rows)} 项安排，最近一项是 {schedule_display(nearest["start_at"] or nearest["due_at"])} {nearest["title"]}。'
        return f'{prefix}点脚下“聊天”随手聊，或点“待办”记提醒。'

    def chat_context(self):
        s=self.session;active=s.status in {Status.RUNNING,Status.PAUSED}
        states={Status.IDLE:'未开始',Status.RUNNING:'进行中',Status.PAUSED:'已暂停',Status.COMPLETED:'已完成'}
        return {'session_id':s.round_id if active and s.kind=='focus' else None,
            'task':s.task if active else self.panel.task.text().strip(),
            'implicit_cues':self.implicit_cues.prompt(s.clock()),
            'state':states[s.status],'kind':s.kind if active else 'focus',
            'planned_minutes':s.duration//60 if active else self.panel.duration.value(),
            'remaining_seconds':s.display_seconds if active else 0}

    def _today_progress(self):
        stats=self.store.today()
        s=self.session
        if s.kind=='focus' and s.status in {Status.RUNNING,Status.PAUSED} and not self._accounted:
            stats['seconds']+=max(0,int(s.elapsed)-int(self._history_saved_elapsed))
        return stats

    def respond_offline_chat(self, text, purpose='chat'):
        from .local_chat import respond_offline
        from .support_dialogue import pause_request, recent_questions
        choice=pause_request(text) if purpose=='chat' else ''
        if choice:
            return self.apply_chat_pause(choice)
        recent=()
        if (self.chat_panel is not None and self._last_chat_sent_at is not None
                and 0 <= self.session.clock() - self._last_chat_sent_at <= 600
                and self._last_chat_session_id==self.session.round_id):
            recent=recent_questions(self.chat_panel._turns, self.chat_context()['session_id'])
        return respond_offline(
            text,
            recent=recent,
            selected=self.chat_panel.active_support_method() if self.chat_panel else '',
            casual_turn=self.quick_chat.casual_turn if self.quick_chat and self.quick_chat.isVisible() else None,
            purpose=purpose,
            context=self.chat_context(),
            today_stats=self._today_progress(),
            now=self.history.clock(),
            persona=self.persona,
            tool_executor=self.tool_runner.execute,
            local_command=self.execute_desk_command,
        )

    def ensure_chat_panel(self):
        if self.chat_panel is None:
            from .chat_ui import ChatPanel
            self.chat_panel=ChatPanel(self.store,self.chat_context,
                lambda:self.session.status not in {Status.RUNNING,Status.PAUSED},
                speech=self.speech_service(),memory_context=lambda:self.memory.prompt_context(self.learning_mode()),
                long_memory_context=lambda q,t:self.long_memory.prompt_context(q,t),
                schedule_context=lambda:self.schedule.prompt_context(self.history.clock()),
                persona_context=lambda:self.persona.prompt_block() if self.long_memory.enabled else '',
                auto_schedule=self.execute_auto_schedule,local_command=self.execute_desk_command,
                local_responder=self.respond_offline_chat,
                tool_executor=self.tool_runner.execute,undo_executor=self.undo_chat_receipt,
                clock=lambda:self.history.clock())
            self.chat_panel.setWindowIcon(pet_icon())
            self.chat_panel.reply_for_pet.connect(lambda text:self.feedback(text,'care'))
            self.chat_panel.task_selected.connect(self.apply_chat_task)
            self.chat_panel.action_requested.connect(self.on_chat_action)
            self.chat_panel.sent.connect(self.note_chat_sent)
            self.chat_panel.local_turn_started.connect(self.company.start_turn)
            self.chat_panel.local_turn_finished.connect(self.company.observe)
            self.chat_panel.support_card.rated.connect(self.rate_support)
            self.chat_panel.support_card.closed.connect(self.end_support)
            if self.memory_extractor is None:
                self.memory_extractor=MemoryExtractor(self.store,self.persona,self.long_memory,parent=self.pet)
                self.memory_extractor.learned.connect(self._on_auto_memory_learned)
            self.chat_panel.turn_completed.connect(self.memory_extractor.observe_turn)
            self.chat_panel.conversation_reset.connect(self.memory_extractor.flush_if_pending)
        return self.chat_panel

    def open_desk_chat(self):
        if self.quick_chat is not None:self.quick_chat.hide()
        self.show_chat()
        self.chat_panel.tabs.setCurrentIndex(0)
        self.chat_panel.composer.setFocus()

    def show_chat(self):
        self.ensure_chat_panel()
        self.panel.open_chat(self.chat_panel)
        self.show_center_section(1)

    def show_chat_config(self):
        self.show_chat()
        self.chat_panel.tabs.setCurrentIndex(2)
        self.chat_panel.key_edit.setFocus()

    def show_quick_chat(self):
        panel=self.ensure_chat_panel()
        if self.quick_chat is None:
            from .quick_popups import QuickChatPopup
            self.quick_chat=QuickChatPopup(panel)
            self.quick_chat.open_full_requested.connect(self.open_desk_chat)
            self.quick_chat.open_config_requested.connect(self.show_chat_config)
        if self.quick_todo is not None:self.quick_todo.hide()
        topmost=bool(self.pet.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
        self.quick_chat.sync_topmost(topmost)
        self.quick_chat.sync_from_panel()
        if self.pet.dock_edge and self.pet._dock_hidden:self.pet.expand_dock(animate=False)
        self.quick_chat.position_near(self.pet)
        self.quick_chat.show();self.quick_chat.raise_();self.quick_chat.activateWindow()
        self.quick_chat.composer.setFocus()

    def toggle_quick_chat(self):
        if self.quick_chat is not None and self.quick_chat.isVisible():
            self.quick_chat.hide()
            self.pet.schedule_dock_hide()
        else:
            self.show_quick_chat()

    def show_quick_todo(self):
        if self.quick_todo is None:
            from .quick_popups import QuickTodoPopup
            self.quick_todo=QuickTodoPopup(self.schedule,clock=lambda:self.history.clock())
            self.quick_todo.open_full_requested.connect(self.show_schedule)
            self.quick_todo.focus_requested.connect(self._focus_from_quick_todo)
            self.quick_todo.item_changed.connect(self._on_schedule_changed)
        if self.quick_chat is not None:self.quick_chat.hide()
        topmost=bool(self.pet.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
        self.quick_todo.sync_topmost(topmost)
        self.quick_todo.refresh_data()
        if self.pet.dock_edge and self.pet._dock_hidden:self.pet.expand_dock(animate=False)
        self.quick_todo.position_near(self.pet)
        self.quick_todo.show();self.quick_todo.raise_();self.quick_todo.activateWindow()
        self.quick_todo.input.setFocus()

    def toggle_quick_todo(self):
        if self.quick_todo is not None and self.quick_todo.isVisible():
            self.quick_todo.hide()
            self.pet.schedule_dock_hide()
        else:
            self.show_quick_todo()

    def _focus_from_quick_todo(self,title,minutes):
        if self.quick_todo is not None:self.quick_todo.hide()
        if not self.apply_chat_task(title,minutes):
            self.feedback('请先完成或结束当前一轮，再切换到这项任务。','care')
            return
        self.begin()

    def note_chat_sent(self):
        self._last_chat_sent_at=self.session.clock()
        self._last_chat_session_id=self.session.round_id
        self.note_followup_chat(self._last_chat_sent_at,self._last_chat_session_id)
        self.companion_state.note_interaction(self._last_chat_sent_at)
        self.cancel_thoughts('recent_chat',{'confused','care','sigh'})

    def on_chat_action(self,action):
        result=self.execute_chat_action(action)
        if self.chat_panel:self.chat_panel.status.setText(result)
        self.feedback(result,'care')

    def _start_focus_from_tool(self,title,minutes):
        if not self.apply_chat_task(title,minutes):
            return False,'请先完成或结束当前一轮，再开始新任务。'
        self.begin()
        return True,'已开始专注：'+title

    def undo_chat_receipt(self,receipt):
        ok,message=self.tool_runner.undo(receipt)
        if ok:
            self.feedback(message,'care')
        return ok,message

    def execute_auto_schedule(self,action):
        validated=validate_action(action)
        if not validated:return {'ok':False,'message':'动作无效，请重新选择。','receipt':None}
        return self.tool_runner.execute_action(validated)

    def execute_desk_command(self,action):
        if action['type']=='remember':
            if not self.long_memory.enabled:
                return '长期记忆已关闭。要保存这条偏好，可在“回顾 → 长期记忆”开启后再告诉我。'
            return self.tool_runner._remember_preference({'kind':'preference','content':action['content']},force=False)
        validated=validate_action(action)
        if not validated:return '动作无效，请重新选择。'
        return self.tool_runner.execute_action(validated)

    def execute_chat_action(self,action):
        action=validate_action(action)
        if not action:return '动作无效，请重新选择。'
        kind=action['type']
        if kind=='add_todo':
            saved=self.long_memory.remember('todo',action['title'],source='chat_action',force=True)
            scheduled=self.schedule.add('todo',action['title'],due_at=action.get('due_at'),
                remind_before_minutes=action.get('remind_minutes'),source='chat_action')
            self._refresh_schedule_views()
            return '已加入学习待办：'+action['title']+(('（截止 '+action['due_at']+'）') if action.get('due_at') else '') if scheduled else '待办保存失败。'
        if kind=='add_event':
            if schedule_local_time(action['start_at'])<=self.history.clock():
                return '日程时间已过，请设置新的时间。'
            saved=self.schedule.add('event',action['title'],start_at=action['start_at'],end_at=action.get('end_at'),
                remind_before_minutes=action.get('remind_minutes'),repeat_rule=action.get('repeat','none'),source='chat_action')
            self._refresh_schedule_views()
            lead=action.get('remind_minutes',15)
            timing=f'提前 {lead} 分钟提醒' if lead else '到点提醒'
            return f'已加入日程：{action["start_at"]} {action["title"]}（{timing}）' if saved else '日程保存失败。'
        if kind=='complete_task':
            matches=self.schedule.find_open_by_title(action['title'])
            if len(matches)!=1:return '找到多项或未找到匹配安排，请在“待办与日程”中手动选择。'
            item=matches[0];next_id=self.schedule.complete(item['id'])
            if next_id:self._on_schedule_changed('complete',item['title'])
            return '已标记完成：'+item['title']+('；已生成下一次安排。' if next_id and next_id!=item['id'] else '') if next_id else '操作失败。'
        if kind=='query_schedule':return self.schedule.format_schedule_summary(action['range'],self.history.clock())
        if kind=='remember':
            saved=self.long_memory.remember(action['kind'],action['content'],source='chat_action',force=True)
            return '已记下：'+action['content'] if saved else '记忆保存失败。'
        if kind=='start_focus':
            if not self.apply_chat_task(action['title'],action['minutes']):
                return '请先完成或结束当前一轮，再开始新任务。'
            self.begin();return '已开始专注：'+action['title']
        from datetime import date,timedelta
        day=action['day']
        today=local_day(self.history.clock())
        day=today if day=='today' else (date.fromisoformat(today)-timedelta(days=1)).isoformat() if day=='yesterday' else day
        try:date.fromisoformat(day)
        except ValueError:return '日期无效。'
        stats=self.history.summary(day,day)
        record=self.summary_service.refresh_daily(day)
        detail=(record or {}).get('local_text','')
        return f"{day}：专注 {stats['seconds']//60} 分钟，完成 {stats['completed']} 轮。"+(('\n'+detail[:400]) if detail else '')

    def apply_chat_task(self,title,minutes):
        if self._suspended_focus is not None or self.session.status in {Status.RUNNING,Status.PAUSED}:
            if self.chat_panel:self.chat_panel.status.setText('请先完成或结束当前一轮，再选择下一项任务。')
            return False
        if self.session.status==Status.COMPLETED:
            self.account();self.session.reset();self._history_saved_elapsed=0.
        self.panel.task.setText(title[:80]);self.panel.duration.setValue(max(1,min(120,minutes)))
        self.store.save(task=self.panel.task.text(),minutes=self.panel.duration.value())
        self.refresh()
        self.show_panel();return True

    def shutdown_chat(self):
        if self.memory_extractor is not None:self.memory_extractor.shutdown()
        if self.quick_chat is not None:self.quick_chat.hide()
        if self.quick_todo is not None:self.quick_todo.hide()
        if self.chat_panel is not None:self.chat_panel.shutdown();self.chat_panel.hide()

    def checkpoint_round(self,force=False,status=None):
        s=self.session
        if s.status==Status.IDLE or not s.round_id:return
        now=s.clock()
        if not force and (self._accounted or (s.round_id==self._history_id and now-self._last_checkpoint<10)):return
        if self.history.ensure_session(s) is None:return
        state=status or s.status.value
        value=self.history.checkpoint(s.round_id,s.elapsed,state,s.pause_count,now=s.wall_clock())
        if value is not None:
            self._history_id=s.round_id;self._history_saved_elapsed=value;self._last_checkpoint=now
            return True
        return False

    def on_vision_settings(self,settings):
        self.store.save(vision=settings)
        previous=self.state_estimator.settings
        selected=VisionSettings.from_dict(settings)
        if (previous.record_behaviors != selected.record_behaviors or
                previous.learning_mode != selected.learning_mode):
            for event in self.state_estimator.flush(self.session.clock(),self.session.wall_clock()):
                self.receive_behavior(event)
            self.cancel_thoughts('user_choice',{'phone','head_down','care','confused','distracted'})
        disabled={kind for kind,flag in (('phone','phone_enabled'),('head_down','head_enabled'),
                  ('care','care_enabled'),('confused','confused_enabled'),('distracted','distracted_enabled'))
                  if not getattr(selected,flag)}
        if disabled:
            self.cancel_thoughts('disabled',disabled)
        self.state_estimator.settings=selected

    def flush_vision_behaviors(self):
        self._behavior_target=self.session.round_id if self.session.kind=='focus' else None
        try:
            if self.camera_panel is not None:
                # Qt delivers these signals synchronously. Pin the finishing round
                # while its final segments are closed, even after tick() completed.
                self.camera_panel.flush_behaviors()
            for event in self.state_estimator.flush(self.session.clock(),self.session.wall_clock()):
                self.receive_behavior(event)
        finally:
            self._behavior_target=None

    def reset_vision_behaviors(self):
        if self.chat_panel is not None:self.chat_panel.support_card.finish()
        if self.camera_panel is not None:
            self.camera_panel.reset_behaviors();self.camera_panel.policy.reset_evidence()
        self.state_estimator.reset()
        self.cancel_thoughts('round_change')
        self.show_timing_note('')
        self._response_context.clear()
        self.sigh_evidence.reset()
        self._positive_until=-float('inf')
        self._audio_score=0.
        self.activity_tracker.reset()
        self._last_activity_poll=-float('inf')
        self._latest_visual_cues=None
        self.ambient_cue=None

    def receive_vision_event(self,event):
        if not self.pet.isVisible() or event.kind not in {'phone','care','head_down','confused','distracted'}:return None
        return self.present_reminder(event,'vision')

    def receive_behavior(self,event):
        s=self.session
        target=getattr(self,'_behavior_target',None)
        if target is None and (s.kind!='focus' or s.status not in {Status.RUNNING,Status.PAUSED}):return None
        self.checkpoint_round(force=True)
        return self.history.upsert_behavior(target or s.round_id,event)

    def receive_presence(self,state):
        self._presence=state.get('state','unknown') if isinstance(state,dict) else 'unknown'
        labels={'present':'在位','away':'已离位','unknown':'在位情况无法判断'}
        self._presence_text=state.get('text') or labels.get(state.get('state'),'在位情况无法判断') if isinstance(state,dict) else str(state)
        if self.audio_enabled and not self.audio_focus_only:self.update_audio()

    def receive_camera_state(self,state,text):
        if getattr(self.camera_panel, '_video_mode', False):
            return
        if state in {'starting','previewing','running'}:
            self._presence='unknown'
            self._presence_text='正在确认在位状态' if state=='running' else text
        else:
            self._presence='unobserved'
            self._latest_visual_cues=None
            self.cancel_thoughts('disabled', {key for key,item in self.thoughts.pending.items()
                                               if item.source in {'vision','multimodal'}})
            self._presence_text='摄像头无法判断' if state=='error' else '摄像头未观测'
        if self.audio_enabled and not self.audio_focus_only:self.update_audio()

    def send_sample(self,kind='phone'):
        examples={'phone':FeedbackEvent('phone','手机提醒示例\n在查资料吗？也可以一起回到目标。','remind'),
                  'care':FeedbackEvent('care','关怀示例\n想先说说，还是一起拆出下一步？','care'),
                  'confused':FeedbackEvent('confused','困惑关怀示例\n如果这一步有点卡，想试一个提示吗？','care'),
                  'distracted':FeedbackEvent('distracted','注意力提醒示例\n是在查资料，还是需要找回刚才的思路？','remind')}
        if kind not in examples:return None
        self.show_pet()
        return self.present_reminder(examples[kind],'example')

    def present_reminder(self,event,source,*,level="A3",waiting=0.,decision=None,candidate_id=''):
        linked=None
        if source in {'vision','audio','coach','multimodal','activity'} and self.session.kind=='focus' and self.session.status in {Status.RUNNING,Status.PAUSED}:
            self.checkpoint_round(force=True);linked=self.session.round_id
        event_id=self.history.add_reminder(event.kind,event.text,source,linked,
            behavior_id=getattr(event,'behavior_id',None),learning_mode=self.learning_mode())
        self.pet.bubble.action_buttons['rest_now'].setText(f"休息 {self.coach.as_dict()['rest_minutes']} 分钟")
        self.pet.say(event.text,event.mood,20000,reminder=(event_id,event.kind) if event_id else None,
                     strategy=decision.strategy if decision else '')
        self.track_feedback(event_id,event.kind,source,linked,level,waiting,decision,candidate_id)
        if source!='example' and self.read_care:self.speech_service().speak(event.text)
        if self.history_panel is not None and self.history_panel.isVisible():self.history_panel.refresh_data()
        if source=='example' and not self.pet.bubbles_enabled:
            self.show_history();self.history_panel.reveal_reminder(event_id)
            self.history_panel.message.setText('气泡提示已关闭，可以在这里回应示例。')
        return event_id

    def can_control_reminder(self,event):
        if event['source']=='example':return True
        if event['session_id']:
            return event['session_id']==self.session.round_id and self.session.status in {Status.RUNNING,Status.PAUSED}
        age=(self.history.clock()-parse(event['created_at'])).total_seconds()
        return 0<=age<=120

    def respond_to_reminder(self,event_id,response):
        if event_id and event_id.startswith('daily-'):
            return self.company.respond(event_id,response)
        if event_id==self._schedule_bubble_id:return self.respond_to_schedule(event_id,response)
        event=self.history.reminder(event_id)
        if not event:return False
        if not response_allowed(event['kind'],response):return False
        controls=self.can_control_reminder(event)
        if response!='false_positive' and not controls:return False
        if not self.history.respond(event_id,response):return False
        self.companion_state.note_interaction(self.session.clock())
        if event['source']=='example':
            method={'talk':'listen','help':'hint','refocus':'refocus'}.get(response)
            if method:self.start_support(event_id,method)
            message='这次是示例。\n不会调整你的真实陪伴偏好。'
        else:
            strategy=self.record_response(event,response)
            if controls:self.reminder_gate.apply(response,event['kind'])
            if controls:self.cancel_thoughts('user_choice', None if response=='snooze' else
                {key for key in self.thoughts.pending if self.reminder_gate.paused(key) or key==event['kind']})
            if response=='downgrade_silent':
                self.set_delivery(event['kind'],'ambient_only')
                self.pet.dismiss_bubble()
                self.ambient(event['kind'],event['source'])
                return True
            if response=='rest_now':
                previous_round=self.session.round_id
                self.rest();message=f"先休息 {self.coach.as_dict()['rest_minutes']} 分钟。\n刚才的任务和剩余时间已经保留。"
                if self.session.kind=='break' and self.session.round_id!=previous_round:
                    self._memory_rest=(self.session.round_id,event_id)
            elif response in {'later','dismiss'}:
                self.coach.defer(600 if response=='later' else 1800,now=self.session.clock())
                message='好，十分钟后再问你。' if response=='later' else '好的，接下来半小时不再询问休息。'
            elif response in {'help','talk','refocus'}:
                self.start_support(event_id,strategy)
                message='我在听，你慢慢说。' if response=='talk' else '先试这一小步。\n需要时再发消息就好。'
            elif response=='helpful':message='好，慢慢来。'
            elif response=='thinking':message='好，你先自己想。\n本轮 10 分钟内不再追问难点。'
            elif response=='paper':message='明白，你在看书写题。\n这段低头会标记为学习用途。'
            elif response=='research':
                message='好，安心查资料。\n手机和分心提醒暂停 5 分钟。'
            elif response=='snooze':message='好的，接下来10分钟\n我会暂停主动提醒。'
            elif controls:message='已记下这次误报。\n1分钟内不重复这类提醒。'
            else:message='已补记这次误报。\n谢谢你的反馈。'
        if self.camera_panel is not None and event['source'] in {'vision','multimodal'} and controls:
            if event['source']=='vision':self.camera_panel.policy.reset_evidence()
            self.camera_panel.update_reminder_controls()
            self.camera_panel.notice.setText(message.replace('\n',' '))
        if event.get('session_id'):
            row=self.history.session(event['session_id'])
            if row and row['status'] not in {'running','paused'}:self.summary_service.ensure_session(row['id'])
        if self.pet.isVisible():self.pet.say(message,'care')
        if self.history_panel is not None:
            self.history_panel.refresh_data();self.history_panel.message.setText(message.replace('\n',' '))
        return True

    def shutdown_vision(self):
        self.flush_vision_behaviors()
        if self.vision_controller is not None:self.vision_controller.shutdown()
        if self.camera_panel is not None:self.camera_panel.preview.clear()

    def save_position(self):
        if self._quitting:return
        pos,anchor=self.pet.saved_position_and_anchor()
        self.store.save(position=[pos.x(),pos.y()],anchor=[anchor.x(),anchor.y()],scale=self.pet.scale_percent,
                        edge_dock=self.pet.edge_dock_enabled,dock_edge=self.pet.dock_edge)

    def show_session_card(self,record):
        from .history_ui import SessionCard
        if self.session_card is not None:self.session_card.close()
        card=SessionCard(self.summary_service,record,self.pet,encouragement=self.company.finish_note())
        self.session_card=card
        self.prepare_timing_review(card)
        card.finished.connect(lambda _:self._card_closed(card))
        card.adjustSize()
        if self.pet.dock_edge and self.pet._dock_hidden:self.pet.expand_dock(animate=False)
        area=safe_available_geometry(self.pet)
        card.move(max(area.left(),min(area.right()-card.width(),self.pet.x())),
                  max(area.top(),min(area.bottom()-card.height(),self.pet.y()-card.height())))
        card.show()

    def _card_closed(self,card):
        if self.session_card is card:
            self.session_card=None
            self._timing_review=None
        self.pet.schedule_dock_hide()

    def account(self,reason='stopped'):
        if not self._accounted and self.session.status!=Status.IDLE:
            self.flush_vision_behaviors()
            if not self.checkpoint_round(force=True,status='completed' if self.session.status==Status.COMPLETED else reason):return
            self._accounted=True
            if self.session.kind=='focus':
                record=self.summary_service.ensure_session(self.session.round_id)
                self.summary_service.consolidate(self.session.round_id)
                eligible=(self.session.status==Status.COMPLETED or (reason=='stopped' and self.session.elapsed>=120))
                act=self.activity_now()
                if (record and eligible and not self._quitting and self.pet.isVisible()
                        and not (act and (act.in_meeting or act.actively_typing))):
                    self.show_session_card(record)
                for day in {local_day(self.session.started_at),local_day(self.session.wall_clock())}:
                    self.summary_service.refresh_daily(day)

    def begin(self,kind="focus"):
        self.company.cancel()
        if self._suspended_focus is not None and kind=='focus':
            self.resume_focus();return
        self.update_coach(notify=False)
        self.account('replaced')
        if self.session_card is not None:self.session_card.close()
        self.reset_vision_behaviors()
        minutes=self.coach.as_dict()['rest_minutes'] if kind=="break" else self.panel.duration.value()
        self.session.start(minutes,'休息一下' if kind=='break' else self.panel.task.text(),kind)
        self._accounted=False
        self._history_saved_elapsed=0.;self._last_checkpoint=-float('inf')
        self.reminder_gate.reset_round();self.checkpoint_round(force=True)
        if kind=='focus':
            self.history.set_session_mode(self.session.round_id,self.learning_mode())
            if self.activity_enabled:self.update_activity()
        self.store.save(minutes=self.panel.duration.value(),task=self.panel.task.text())
        recalled=self.long_memory.recall_for_task(self.session.task) if kind=='focus' else []
        opening='开始啦。\n你专心，我陪你。'
        if recalled:opening+='\n上次这块还留着：'+recalled[0]['content'][:40]+'，这轮要顺便解决吗？'
        if not (self.activity_now() and self.activity_now().in_meeting):
            self.feedback(f"先放松一下，{minutes}分钟后我叫你。" if kind=="break" else opening, "rest" if kind=="break" else "encourage")
        self.update_coach(notify=False)
        self.refresh()

    def toggle(self):
        self.update_coach(notify=False)
        # Complete expired rounds before acting on a possibly delayed UI callback.
        if self.session.tick():
            self.completed()
            return
        if self.session.status in {Status.IDLE,Status.COMPLETED}:
            self.begin()
        elif self.session.status==Status.RUNNING:
            self.flush_vision_behaviors()
            self.session.pause()
            if self.session.status==Status.COMPLETED:
                self.completed();return
            self.checkpoint_round(force=True);self.feedback("先停一会儿也没关系。\n准备好再继续。","care")
            self.reset_vision_behaviors()
        else:
            self.session.resume();self.checkpoint_round(force=True);self.feedback("欢迎回来，继续一起加油。")
        self.update_coach(notify=False)
        self.refresh()

    def stop(self):
        self.update_coach(notify=False)
        if self.session.tick():self.completed()
        if self.session.status==Status.IDLE:return
        if self.session.kind=='break' and self._suspended_focus is not None:
            self.account();self.resume_focus(resume=False)
            self.feedback('休息已结束，原任务保持暂停。\n准备好后点击“继续学习”。','care');return
        act=self.activity_now()
        self.account();self.session.reset();self.reminder_gate.reset_round()
        self.reset_vision_behaviors();self.update_coach(notify=False)
        if self.session_card is None and not (act and (act.in_meeting or act.actively_typing)):
            self.feedback("这一段辛苦啦。\n想继续时，再来找我。","care")
        self.refresh()

    def rest(self):
        self.update_coach(notify=False)
        s=self.session
        if s.kind=='break' and s.status in {Status.RUNNING,Status.PAUSED}:return
        if s.kind=='focus' and s.status in {Status.RUNNING,Status.PAUSED}:
            if s.tick():self.completed()
            else:
                self.flush_vision_behaviors();s.pause()
                if s.status==Status.COMPLETED:self.completed()
                else:
                    self.checkpoint_round(force=True)
                    self._suspended_focus=s
                    self.session=FocusSession(clock=s.clock,wall_clock=s.wall_clock)
                    self._accounted=False
        self.begin("break")

    def resume_focus(self,resume=True):
        if self._suspended_focus is None:return False
        self.update_coach(notify=False);self.account()
        self.session=self._suspended_focus;self._suspended_focus=None
        self._accounted=False;self._history_id=None;self._last_checkpoint=-float('inf')
        self._history_saved_elapsed=self.session.elapsed
        self.reset_vision_behaviors()
        if resume:self.session.resume()
        self.checkpoint_round(force=True);self.update_coach(notify=False)
        self.feedback('欢迎回来，继续刚才的任务。' if resume else '原来的任务已保留，准备好了再继续。','encourage' if resume else 'care')
        self.refresh();return True

    def completed(self):
        self.pet.end_play()
        if self.session.kind=='focus':self.drain_thoughts(round_end=True)
        self.account()
        self.reset_vision_behaviors()
        if self.session.kind=="break":
            if self.session.elapsed>=self.coach.as_dict()['rest_minutes']*60:
                self.coach.reset_after_rest()
                if self._memory_rest and self._memory_rest[0]==self.session.round_id:
                    self.memory.record_outcome(self._memory_rest[1],'rested',expected_response='rest_now')
            self._memory_rest=None
            self.feedback("休息结束啦。\n准备好继续刚才的任务吗？" if self._suspended_focus else "休息结束啦。\n准备好开始下一轮了吗？","remind",notify=True)
        elif self.session_card is None and not self.activity_enabled:
            self.feedback('这一轮完成啦，辛苦了！','remind',notify=True)
        self.refresh()

    def scan_schedule(self):
        now_clock=self.session.clock()
        now=self.history.clock()
        # Keep the regular ten-second poll, but wake on the first tick at a known
        # alarm time or after a schedule edit, including a wall-clock jump.
        if (now_clock-self._last_schedule_scan<10 and now.timestamp()<self._next_schedule_scan_at
                and self._schedule_scan_revision==self.schedule.revision):return
        self._last_schedule_scan=now_clock
        self._next_schedule_scan_at=now.timestamp()+10
        self._schedule_scan_revision=self.schedule.revision
        act=self.activity_now()
        if not self.schedule_reminders_enabled or (act and (act.in_meeting or act.actively_typing or act.deep_thinking)):return
        active=(self._schedule_bubble_id is not None and self.pet.bubble.isVisible()
                and self.pet.bubble.reminder_kind=='schedule_due')
        if active and now.timestamp()-self._schedule_bubble_at<20:return
        due=self.schedule.due_reminders(now=now)
        if self.schedule.next_reminder_at:
            self._next_schedule_scan_at=min(self._next_schedule_scan_at,self.schedule.next_reminder_at.timestamp())
        if not due:
            if self.schedule.revision!=self._schedule_scan_revision:self._refresh_schedule_views()
            return
        # Only replace an expired bubble when there is another alarm. Hovering
        # still pauses normal dismissal, even after the machine has slept.
        if active:self.pet.dismiss_bubble()
        item=due[0]
        if not self.schedule.mark_reminded(item['id'],now):return
        self.record_decision('schedule_due','schedule','A3')
        self._schedule_bubble_id=item['id']
        self._schedule_bubble_at=now.timestamp()
        target=item['start_at'] or item['due_at']
        label='日程提醒' if item['kind']=='event' else '待办提醒'
        minutes=max(0,int((parse(target)-now).total_seconds()//60))
        message=f'{label}（{schedule_display(target)}）：\n{item["title"]}\n'+(f'还有 {minutes} 分钟开始。' if minutes else '时间到了。')
        self.pet.say(message,'remind',20000,reminder=(item['id'],'schedule_due'))
        if self.tray:self.tray.showMessage('猫咪 · '+label,message,QSystemTrayIcon.MessageIcon.Information,8000)
        if self.read_care:self.speech_service().speak(message)
        self._refresh_schedule_views()

    def respond_to_schedule(self,item_id,response):
        if item_id!=self._schedule_bubble_id:return False
        item=self.schedule.item(item_id)
        if not item:return False
        if response=='schedule_done':
            next_id=self.schedule.complete(item_id)
            if not next_id:return False
            self._sync_todo_memory('complete',item['title'])
            message='已标记完成：'+item['title']+('（已生成下一次安排）' if next_id and next_id!=item_id else '')
            if self.company.can_celebrate():
                message+='\n又往前走了一步，辛苦啦。'
        elif response=='schedule_snooze':
            self.schedule.snooze(item_id,10,self.history.clock());message='好，10 分钟后再提醒。'
        elif response=='schedule_focus':
            if not self.apply_chat_task(item['title'],25):
                self.feedback('请先完成或结束当前一轮，再切换到这项任务。','care')
                return False
            self.begin();message='已开始专注：'+item['title']
        elif response=='schedule_ack':
            next_id=self.schedule.acknowledge(item_id)
            message='好，我记住了。'+('（已生成下一次重复提醒）' if next_id and next_id!=item_id else '')
        else:return False
        self._schedule_bubble_id=None;self.pet.dismiss_bubble()
        self._last_schedule_scan=-float('inf')
        self._refresh_schedule_views()
        self.feedback(message,'care')
        return True

    def on_tick(self):
        self.update_activity()
        self.check_feedback()
        self.update_coach()
        self.scan_schedule()
        if self.session.tick() or (self.session.status==Status.COMPLETED and not self._accounted):
            self.completed()
        self.update_audio()
        self.update_water()
        self.evaluate_multimodal_state()
        if self.session.status==Status.RUNNING and self.session.kind=='focus':self.drain_thoughts()
        self.company.tick()
        self.checkpoint_round()
        self.refresh()

    def encourage(self):
        self.companion_state.note_interaction(self.session.clock())
        phase=self.companion_mood.phase if self.companion_mood else 'idle'
        choices=ENCOURAGEMENTS[phase]
        self.show_pet();self.feedback(random.choice(choices),"care" if self.session.status==Status.PAUSED else "encourage")

    def refresh(self):
        s=self.session;p=self.panel
        active=s.status in {Status.RUNNING,Status.PAUSED}
        estimate=self.state_estimator.latest
        self.companion_mood=self.companion_state.update(s.clock(),active=active,kind=s.kind,
            paused=s.status==Status.PAUSED,round_elapsed=s.elapsed,
            streak_seconds=self.coach.streak_seconds,
            interval_seconds=self.coach.as_dict()['interval_minutes']*60,
            confused_level=estimate.confused_level,distracted_level=estimate.distracted_level)
        mood=self.companion_mood
        if (mood.action and self.panel.care_enabled.isChecked() and not self.reminder_gate.snoozed
                and self.current_moment() not in {'flow','meeting','thinking','occupied','reference','unknown'}
                and not self.pet.bubble.isVisible() and self.care_mode!='quiet' and not self.pet.canvas._action_until
                and not (mood.phase=='drifting' and (self.reminder_gate.distracted_paused
                         or self.delivery_overrides.get('distracted')=='off'))):
            self.pet.canvas.set_action(mood.action)
        editable=not active and self._suspended_focus is None
        p.task.setEnabled(editable);p.duration.setEnabled(editable)
        for b in p.choices:b.setEnabled(editable)
        p.stop.setEnabled(s.status!=Status.IDLE)
        p.stop.setText('结束休息' if s.kind=='break' and self._suspended_focus else '结束本轮')
        p.rest.setText(f"休息 {self.coach.as_dict()['rest_minutes']} 分钟")
        p.rest.setEnabled(s.kind!='break' or not active)
        seconds=s.display_seconds if s.status!=Status.IDLE else p.duration.value()*60
        p.clock.seconds=seconds;p.clock.progress=s.progress if s.status!=Status.IDLE else 0
        if s.status==Status.IDLE:
            caption="准备好了就开始";button="开始专注";badge="开始专注";task="一次只做一件事，我陪着你。"
        elif s.status==Status.COMPLETED:
            caption="这一轮完成啦";button="继续原任务" if self._suspended_focus else "再学一轮";badge="完成啦 · 休息一下";task=s.task
        else:
            paused=s.status==Status.PAUSED
            caption="已暂停" if paused else ("好好休息一下" if s.kind=="break" else "正在专注")
            button="继续" if paused else "暂停一下"
            badge=f"{'已暂停' if paused else ('休息中' if s.kind=='break' else '专注中')} · {seconds//60:02d}:{seconds%60:02d}"
            if not paused and s.kind=='focus' and self.ambient_cue:
                badge=f"专注 {seconds//60:02d}:{seconds%60:02d} · {'可拆解' if self.ambient_cue=='thinking_cue' else '回神'}"
            task='休息后继续：'+self._suspended_focus.task if self._suspended_focus else s.task
        p.clock.caption=caption;p.clock.update();p.start.setText(button)
        p.active_task.setText(task);self.pet.badge.setText(badge)
        cue_tip={'thinking_cue':'点击获取一步本机提示，双击猫咪打开学习面板。',
                 'attention_cue':'点击找回当前目标，双击猫咪打开学习面板。'}.get(self.ambient_cue,'打开学习面板')
        self.pet.badge.setAccessibleName(cue_tip)
        self.pet.badge.setToolTip(cue_tip+'\n学习阶段：'+mood.label+' · '+mood.tone)
        self.pet.base_mood="rest" if s.kind=="break" and active else "idle"
        self.pet.canvas.set_base_mood(self.pet.base_mood)
        self.pet.canvas.ambient_enabled=not active
        stats=self._today_progress()
        p.summary.setText(f"今天已专注 {stats['seconds']//60} 分钟 · 完成 {stats['completed']} 轮")
        p.snooze_care.setText('恢复主动提醒' if self.reminder_gate.snoozed else '勿扰 10 分钟')
        p.care_status.setText(f'{MODE_LABELS[self.care_mode]} · {self._presence_text}\n距上次完整休息已累计学习 {int(self.coach.streak_seconds)//60} 分钟 · {mood.label} · 精力 {mood.energy:.0%}')
        p.sensor_status.setText(('麦克风：'+self.audio_status if self.audio_enabled else '麦克风未开启')
                                +' · 摄像头：'+self._presence_text)
        self._update_todo_badge()

    def quit(self):
        if self._quitting:return
        self.timer.stop()
        self._recording_cancel.set()
        self.update_coach(notify=False)
        if self.session.tick():self.account()
        self.account('exited');self.save_position()
        self._quitting=True
        if self._suspended_focus is not None:
            self.session=self._suspended_focus;self._suspended_focus=None;self._accounted=False;self.account('exited')
        self.store.save(minutes=self.panel.duration.value(),task=self.panel.task.text())
        if self.tray:self.tray.hide()
        self.shutdown_vision()
        self.shutdown_chat()
        self.shutdown_audio()
        self.shutdown_music()
        self.summary_service.shutdown()
        for timer in (self.pet.canvas._animation, self.pet.canvas._click_timer,
                      self.pet._bubble_timer, self.pet._mood_timer, self.pet._screen_timer,
                      self.pet._dock_hide_timer, self.pet._dock_hover_timer):
            timer.stop()
        self.pet._stop_dock_motion()
        for widget in (self.companion_settings, self.history_panel, self.panel, self.pet):
            if widget is not None:widget.hide()
        QApplication.quit()
