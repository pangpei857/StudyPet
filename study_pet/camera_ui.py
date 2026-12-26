"""User-controlled local vision preview and reminder settings."""
import time
from dataclasses import replace

from PySide6.QtCore import QPointF, QRectF, Qt, Signal, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QAbstractSpinBox,QCheckBox,QComboBox,QDoubleSpinBox,QFileDialog,QFormLayout,
    QHBoxLayout,QLabel,QLayout,QPushButton,QScrollArea,QSizePolicy,QSpinBox,QTabWidget,QVBoxLayout,QWidget,QGroupBox)

from .perception import BrowCalibration, ReminderPolicy, VisionSettings, ReminderGate, FeedbackEvent
from .vision_behavior import BrowSignal, BehaviorTracker, VisualCueTracker, head_down
from .face_tracking import FaceDiagnostics
from .vision_config import BODY_LINKS, BODY_POINT_MIN_SCORE, VISION_LABEL

FACE_REASONS={
    'acquiring_primary':'正在确认主用户','primary_missing':'等待重新看清主用户',
    'extra_face_pending':'额外人脸待确认','phone_unaligned':'手机与人脸时间未对齐',
    'phone_candidate_pending':'疑似手机假脸，正在验证',
    'single_recovery':'正在确认恢复单人','confirmed_multiple':'已确认多人',
    'stale_face':'面部结果过期','invalid_timestamp':'时间戳异常',
    'stable_primary':'主用户稳定','phone_attached_filtered':'已排除疑似手机假脸',
}
PHONE_REASONS = {
    'held': '正在看手中的手机', 'looking': '正在看手机', 'confirming': '正在确认视线',
    'ear': '手机在耳侧，已排除', 'outside': '视线可能在画面外', 'away': '视线未指向手机',
    'weak': '手机或视线不清晰', 'ambiguous': '注视目标不确定', 'face': '等待清晰的面部',
    'owner': '等待确认主用户', 'stale': '结果过期', 'model': '模型不可用，判断已暂停',
    'no_phone': '未检出手机', 'pending': '正在判断视线', 'occluded': '手机暂被遮挡',
    'side': '侧转过大，暂停判断',
    'unassigned': '手机归属不明，暂停判断',
    'conflict': '眼神与目标不符，暂停判断',
}


class _StepButtons:
    """Visible text controls instead of platform-dependent spin arrow glyphs."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.plus_button=QPushButton('+',self);self.minus_button=QPushButton('−',self)
        for button,label in ((self.plus_button,'增加'),(self.minus_button,'减少')):
            button.setAccessibleName(label);button.setToolTip(label)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus);button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setAutoRepeat(True);button.setAutoRepeatDelay(400);button.setAutoRepeatInterval(100)
            button.setStyleSheet('''QPushButton { padding:0; min-width:0; min-height:0;
                border:0; border-left:1px solid #E3DCCB; border-radius:0;
                background:#FBF2D8; color:#614415; font-size:16px; font-weight:700; }
                QPushButton:hover { background:#FCE29A; }
                QPushButton:pressed { background:#EFC862; }
                QPushButton:disabled { color:#B9B5AA; background:#F3F0E7; }''')
        self.plus_button.clicked.connect(self.stepUp);self.minus_button.clicked.connect(self.stepDown)
        self.valueChanged.connect(self.update_steps)

    def update_steps(self,*args):
        self.plus_button.setEnabled(not self.isReadOnly() and self.value()<self.maximum())
        self.minus_button.setEnabled(not self.isReadOnly() and self.value()>self.minimum())

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if not hasattr(self,'plus_button'):return
        width=28;top=(self.height()-2)//2
        self.plus_button.setGeometry(self.width()-width-1,1,width,top)
        self.minus_button.setGeometry(self.width()-width-1,top+1,width,self.height()-top-2)
        self.lineEdit().setGeometry(9,1,max(1,self.width()-width-14),self.height()-2)
        self.plus_button.raise_();self.minus_button.raise_();self.update_steps()

    def showEvent(self,event):
        super().showEvent(event);self.update_steps()


class TimeSpinBox(_StepButtons,QSpinBox):
    pass


class ThresholdSpinBox(_StepButtons,QDoubleSpinBox):
    pass


class PreviewCanvas(QWidget):
    def __init__(self,parent=None):
        super().__init__(parent)
        self.setMinimumSize(420,180)
        self.image=None;self.observation=None;self.mirrored=True;self.show_hand_roi=True
        self.message='开启摄像头后，画面会显示在这里。'
        self.setAccessibleName('本地视觉预览')

    def clear(self,message='摄像头已关闭'):
        self.image=None;self.observation=None;self.message=message;self.update()

    def set_frame(self,item):
        self.image=QImage(item['rgb'],item['width'],item['height'],item['width']*3,QImage.Format.Format_RGB888).copy()
        self.observation=item.get('observation',self.observation);self.update()

    def paintEvent(self,event):
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing)
        clip=QPainterPath();clip.addRoundedRect(QRectF(self.rect()),12,12)
        p.setClipPath(clip)
        p.fillRect(self.rect(),QColor('#202D2C'))
        if self.image is None:
            p.setPen(QColor('#D1DBD4'))
            p.drawText(self.rect().adjusted(20,20,-20,-20),Qt.AlignmentFlag.AlignCenter|Qt.TextFlag.TextWordWrap,self.message)
            return
        size=self.image.size().scaled(self.size(),Qt.AspectRatioMode.KeepAspectRatio)
        target=QRectF((self.width()-size.width())/2,(self.height()-size.height())/2,size.width(),size.height())
        if self.mirrored:
            drawn = (self.image.flipped(Qt.Orientation.Horizontal)
                     if hasattr(self.image, 'flipped') else self.image.mirrored(True, False))
        else:
            drawn = self.image
        p.drawImage(target, drawn)
        def point(x,y):return QPointF(target.x()+(1-x if self.mirrored else x)*target.width(),target.y()+y*target.height())
        def box_rect(box):
            left=1-box.x2 if self.mirrored else box.x1
            return QRectF(target.x()+left*target.width(),target.y()+box.y1*target.height(),
                          (box.x2-box.x1)*target.width(),(box.y2-box.y1)*target.height())
        o=self.observation
        if o is None:return
        o=o.freshened(time.monotonic())
        if o.person_fresh and len(o.body_points) == 17 and o.user_state != 'multiple':
            landmarks = [point(x,y) if score >= BODY_POINT_MIN_SCORE else None for x,y,score in o.body_points]
            p.setPen(QPen(QColor('#C4AAFF'),2))
            for a,b in BODY_LINKS:
                if landmarks[a] is not None and landmarks[b] is not None:
                    p.drawLine(landmarks[a],landmarks[b])
            p.setPen(Qt.PenStyle.NoPen);p.setBrush(QColor('#C4AAFF'))
            for landmark in landmarks:
                if landmark is not None:p.drawEllipse(landmark,3,3)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for index,face in enumerate(o.faces if o.face_fresh else ()):
            excluded=index in o.filtered_faces
            primary=o.has_primary and (index==o.primary_face or o.face_state is None)
            secondary=o.has_primary and not primary and not excluded
            colour='#89948D' if excluded else '#A3D7B5' if primary else '#B9C3C1' if secondary else '#E8BC70'
            style=Qt.PenStyle.DashLine if (excluded or secondary) else Qt.PenStyle.SolidLine
            p.setPen(QPen(QColor(colour),2.5 if primary else 1.5,style))
            p.drawRoundedRect(box_rect(face),5,5)
        for hand in o.hands if o.face_fresh else ():
            p.setPen(Qt.PenStyle.NoPen);p.setBrush(QColor('#7DD7CE'))
            for x,y in hand:p.drawEllipse(point(x,y),2,2)
        if self.show_hand_roi and o.phone_fresh and o.primary_body and o.hand_roi is not None:
            rect=box_rect(o.hand_roi)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor('#47DCE4'),2,Qt.PenStyle.DashLine))
            p.drawRoundedRect(rect,6,6)
            label=QRectF(rect.left(),rect.bottom()-20,86,20)
            if rect.width() >= 86 and not any(label.intersects(box_rect(b)) for b in o.phones):
                p.fillRect(label,QColor('#47DCE4'))
                p.setPen(QColor('#123E46'))
                p.drawText(label,Qt.AlignmentFlag.AlignCenter,'手部交互区')
        attention = o.phone_attention
        if o.phone_fresh and o.has_primary:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor('#B9C3C1'), 1, Qt.PenStyle.DashLine))
            for phone in o.projected_phones:
                p.drawRect(box_rect(phone))
        for phone in o.phones if o.phone_fresh else ():
            rect=box_rect(phone);p.setBrush(Qt.BrushStyle.NoBrush)
            colour=QColor('#FFD36A')
            if o.phone_in_use and attention and phone.same_device(attention.target):
                colour=QColor('#78E8B3')
            p.setPen(QPen(colour,2.5));p.drawRect(rect)
            left = min(rect.left(), target.right()-94)
            label=QRectF(left,max(target.top(),rect.top()-24),94,23)
            if any(label.intersects(box_rect(b)) for b in o.faces):
                label.moveTop(min(rect.bottom()+1, target.bottom()-23))
            p.fillRect(label,colour);p.setPen(QColor('#3B3016'))
            p.drawText(label,Qt.AlignmentFlag.AlignCenter,f'手机框 {phone.score:.0%}')
        if (o.has_primary and o.phone_fresh and attention and attention.gaze_point
                and (attention.in_frame or 0) >= .5):
            p.setPen(QPen(QColor('#1A3840'), 1.5))
            p.setBrush(QColor('#7FDBFF'))
            p.drawEllipse(point(*attention.gaze_point), 5, 5)
        for i, person in enumerate(o.persons):
            primary = o.primary_body is not None and i == o.primary_person
            if not o.person_fresh and not primary:
                continue
            colour = QColor('#A3D7B5' if primary else '#B9C3C1')
            rect = box_rect(person)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(colour, 2 if primary else 1, Qt.PenStyle.SolidLine if primary else Qt.PenStyle.DashLine))
            p.drawRect(rect)
            if o.primary_body is not None or (o.primary_id is not None and o.person_state == 'missing'):
                label = QRectF(rect.left(), rect.top(), 64, 20)
                p.fillRect(label, colour)
                p.setPen(QColor('#21322C'))
                p.drawText(label, Qt.AlignmentFlag.AlignCenter, '主用户' if primary else '次要用户')


class CameraPanel(QWidget):
    settings_changed=Signal(object)
    feedback_requested=Signal(object)
    behavior_ready=Signal(object)
    presence_changed=Signal(object)
    visual_cues_ready=Signal(object)

    def __init__(self,controller,settings=None,context=None,parent=None,gate=None):
        super().__init__(parent)
        self.controller=controller;self.settings=settings or VisionSettings()
        self.context=context or (lambda:(False,True))
        self.policy=ReminderPolicy(self.settings);self.calibration=None
        self.brow_signal=BrowSignal(self.settings);self.behaviors=BehaviorTracker(self.settings)
        self.visual_cues=VisualCueTracker(self.settings)
        self._calibration_mode='neutral';self._announced=set();self._presence_key=None
        self.face_diagnostics=FaceDiagnostics()
        self.gate=gate or ReminderGate()
        self._last_notice_at=0.;self._video_mode=False
        self._relocking_from = None
        self._observation=None;self._last_preview_at=None;self._preview_fps=0.;self._preview_delay=0.
        self._last_diagnostics_at=0.
        self.setWindowTitle('猫咪 · 视觉陪伴')
        self.setObjectName('panel');self.resize(970,680);self.setMinimumSize(860,620)
        outer=QVBoxLayout(self);outer.setContentsMargins(22,20,22,20);outer.setSpacing(13)
        title=QLabel('视觉陪伴');title.setObjectName('title');outer.addWidget(title)
        subtitle=QLabel('开启摄像头后会自动锁定正前方的主用户，身后走过或画面中的其他人将被标记为次要用户。要切换主用户，可点击“重新锁定”。画面仅在本机处理。')
        subtitle.setObjectName('muted');subtitle.setWordWrap(True);outer.addWidget(subtitle)
        devices=QHBoxLayout()
        self.devices=QComboBox();self.devices.setMinimumWidth(230)
        self.devices.addItem('正在查找摄像头…',None)
        self.refresh=QPushButton('刷新设备');self.refresh.clicked.connect(self.scan)
        self.start=QPushButton('开启摄像头');self.start.setObjectName('primary');self.start.clicked.connect(self.toggle_capture)
        self.start.setEnabled(False)
        self.relock_btn=QPushButton('重新锁定');self.relock_btn.setToolTip('清除当前主用户锁定，重新锁定镜头正前方的主用户。')
        self.relock_btn.clicked.connect(self.relock_primary_user);self.relock_btn.setEnabled(False)
        self.video=QPushButton('视频测试');self.video.setToolTip('用本地视频查看判断结果。测试时不提醒，也不写入学习记录。')
        self.video.clicked.connect(self.open_video)
        devices.addWidget(self.devices,1);devices.addWidget(self.refresh);devices.addWidget(self.start);devices.addWidget(self.relock_btn);devices.addWidget(self.video)
        outer.addLayout(devices)
        status_row = QHBoxLayout()
        pipeline = QLabel(f'本机识别 · {VISION_LABEL}')
        pipeline.setObjectName('muted')
        pipeline.setToolTip('Gaze-LLE 估计注视目标，PUC 辅助判断持机，LightGBM 综合判断后由短时窗口确认。')
        status_row.addWidget(pipeline, 1)
        self.phone_state = QLabel('手机 · 等待画面')
        self.phone_state.setToolTip('蓝点表示估计注视位置。黄色框表示手机，绿色框表示持续注视，虚线框不计时。')
        status_row.addWidget(self.phone_state)
        outer.addLayout(status_row)
        columns=QHBoxLayout();columns.setSpacing(18)
        preview_col=QVBoxLayout();preview_col.setSpacing(6)
        self.preview=PreviewCanvas();preview_col.addWidget(self.preview,1)
        self.status=QLabel('摄像头已关闭');self.status.setWordWrap(True);preview_col.addWidget(self.status)
        self.details=QLabel('手机：—    手部：—    面部：—');self.details.setWordWrap(True);self.details.setObjectName('muted')
        self.performance=QLabel('预览帧率：— · 面部延迟：—');self.performance.setWordWrap(True)
        self.performance.setObjectName('muted')
        legend=QLabel('蓝点为估计注视位置，黄框标出手机，绿框表示持续注视。')
        legend.setObjectName('muted');legend.setWordWrap(True);preview_col.addWidget(legend)
        self.mirror=QCheckBox('镜像预览');self.mirror.setChecked(True)
        self.mirror.toggled.connect(self.set_mirror)
        options=QHBoxLayout()
        options.addWidget(self.mirror)
        self.show_roi=QCheckBox('显示手部交互区')
        self.show_roi.setChecked(True)
        self.show_roi.toggled.connect(self.set_roi_visible)
        options.addWidget(self.show_roi)
        preview_col.addLayout(options)
        columns.addLayout(preview_col,1)
        settings_body=QWidget()
        side=QVBoxLayout(settings_body);side.setContentsMargins(0,0,0,0);side.setSpacing(12)
        side.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        self.settings_scroll=QScrollArea();self.settings_scroll.setWidgetResizable(True)
        self.settings_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.settings_scroll.setStyleSheet('QScrollArea{border:0;background:transparent;} QScrollArea>QWidget>QWidget{background:transparent;}')
        self.settings_scroll.setWidget(settings_body)
        group=QGroupBox('提醒设置');form=QFormLayout(group);form.setSpacing(10)
        group.setStyleSheet('''
            QSpinBox,QDoubleSpinBox { background:#FFFFFF; border:1px solid #DDD6C5;
                border-radius:9px; padding:0 31px 0 9px; min-height:36px; }
            QSpinBox QLineEdit,QDoubleSpinBox QLineEdit {
                border:0; padding:0; min-height:0; background:transparent; }
        ''')
        self.phone=QCheckBox('手机提醒');self.phone.setChecked(self.settings.phone_enabled)
        self.care=QCheckBox('眉部关怀');self.care.setChecked(self.settings.care_enabled)
        self.head=QCheckBox('持续低头关怀（需先校准学习姿态）');self.head.setChecked(self.settings.head_enabled)
        self.confused=QCheckBox('多源困惑关怀（结合微表情/托腮/停顿）');self.confused.setChecked(self.settings.confused_enabled)
        self.distracted=QCheckBox('注意力偏移提醒（结合转头/困倦/窗口）');self.distracted.setChecked(self.settings.distracted_enabled)
        self.record=QCheckBox('记录学习行为摘要');self.record.setChecked(self.settings.record_behaviors)
        self.focus_only=QCheckBox('仅在专注计时中提醒');self.focus_only.setChecked(self.settings.focus_only)
        form.addRow(self.phone);form.addRow(self.care);form.addRow(self.head)
        form.addRow(self.confused);form.addRow(self.distracted)
        form.addRow(self.focus_only);form.addRow(self.record)
        self.learning_mode=QComboBox()
        for label,key in [('电脑学习','computer'),('纸质阅读 / 写题','paper'),('电脑与纸质混合','mixed')]:self.learning_mode.addItem(label,key)
        self.learning_mode.setCurrentIndex(self.learning_mode.findData(self.settings.learning_mode))
        form.addRow('学习方式',self.learning_mode)
        self.phone_duration=TimeSpinBox();self.phone_duration.setRange(3,60);self.phone_duration.setSuffix(' 秒');self.phone_duration.setValue(self.settings.phone_seconds)
        self.care_duration=TimeSpinBox();self.care_duration.setRange(2,30);self.care_duration.setSuffix(' 秒');self.care_duration.setValue(self.settings.care_seconds)
        self.cooldown=TimeSpinBox();self.cooldown.setRange(30,600);self.cooldown.setSuffix(' 秒');self.cooldown.setValue(self.settings.cooldown_seconds)
        self.brow=ThresholdSpinBox();self.brow.setRange(.10,.95);self.brow.setSingleStep(.01);self.brow.setDecimals(2);self.brow.setValue(self.settings.brow_threshold)
        for control,label in ((self.phone_duration,'手机持续时间（秒）'),(self.care_duration,'眉部持续时间（秒）'),
                              (self.cooldown,'提醒间隔（秒）'),(self.brow,'眉部阈值')):
            control.setMinimumHeight(38);control.setMinimumWidth(130)
            control.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Fixed)
            control.setAccessibleName(label)
            control.plus_button.setAccessibleName('增加'+label);control.minus_button.setAccessibleName('减少'+label)
            control.lineEdit().setAlignment(Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter)
        self.brow.setToolTip('范围 0.10～0.95，越低越敏感。按这里的数值实际判断，校准不会暗中抬高阈值。')
        form.addRow('手机持续',self.phone_duration);form.addRow('眉部持续',self.care_duration)
        form.addRow('提醒间隔',self.cooldown);form.addRow('眉部阈值',self.brow)
        side.addWidget(group)
        self.calibrate=QPushButton('① 学习姿态 / 自然表情 · 3 秒');self.calibrate.clicked.connect(self.begin_calibration);self.calibrate.setEnabled(False)
        side.addWidget(self.calibrate)
        self.calibrate_frown=QPushButton('② 皱眉动作 · 3 秒');self.calibrate_frown.clicked.connect(self.begin_frown_calibration);self.calibrate_frown.setEnabled(False)
        side.addWidget(self.calibrate_frown)
        self.baseline_label=QLabel();self.baseline_label.setWordWrap(True);self.baseline_label.setObjectName('muted');side.addWidget(self.baseline_label)
        self.apply_recommended=QPushButton('使用校准推荐值');self.apply_recommended.clicked.connect(self.use_recommended_threshold)
        side.addWidget(self.apply_recommended)
        for index,widget in enumerate((self.calibrate,self.calibrate_frown,self.baseline_label,self.apply_recommended)):
            side.removeWidget(widget);side.insertWidget(index,widget)
        self.update_baseline_label()
        self.diagnostics=QLabel('等待识别结果。');self.diagnostics.setWordWrap(True)
        self.diagnostics.setTextFormat(Qt.TextFormat.PlainText)
        self.diagnostics.setObjectName('statusBox')
        self.snooze=QPushButton('暂停提醒 10 分钟');self.snooze.clicked.connect(self.toggle_snooze);side.addWidget(self.snooze)
        self.pause_status=QLabel('');self.pause_status.setWordWrap(True);self.pause_status.setObjectName('muted');side.addWidget(self.pause_status)
        self._control_timer=QTimer(self);self._control_timer.timeout.connect(self.update_reminder_controls)
        self._control_timer.setInterval(1000)
        hint=QLabel('侧置摄像头按平常学习姿势做①，再做②。移动镜头后请重新校准。\n\n蓝点是估计注视位置。看桌上的手机也可计时，只拿着或贴耳通话不计时。画面不能说明使用目的。\n\n纸质和混合模式会延后低头关怀。暂停提醒仍可记录摘要，取消记录可停止保存。')
        hint.setWordWrap(True);hint.setObjectName('muted');side.addWidget(hint);side.addStretch()
        self.side_tabs = QTabWidget()
        self.side_tabs.setFixedWidth(320)
        self.side_tabs.addTab(self.settings_scroll, '陪伴设置')
        info = QWidget()
        info_layout = QVBoxLayout(info)
        info_layout.setSpacing(12)
        info_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        for heading, label in (('当前判断', self.diagnostics), ('画面线索', self.details), ('运行性能', self.performance)):
            info_layout.addWidget(QLabel(heading))
            info_layout.addWidget(label)
        hint = QLabel('手机框旁的百分比表示物体检测置信度。灰色虚线手机框来自上一帧，不参与计时。')
        hint.setWordWrap(True);hint.setObjectName('muted')
        info_layout.addWidget(hint)
        info_layout.addStretch()
        info_scroll = QScrollArea()
        info_scroll.setWidgetResizable(True)
        info_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        info_scroll.setStyleSheet(self.settings_scroll.styleSheet())
        info_scroll.setWidget(info)
        self.side_tabs.addTab(info_scroll, '识别详情')
        columns.addWidget(self.side_tabs);outer.addLayout(columns,1)
        self.notice=QLabel('等待开启。你可以随时关闭摄像头或暂停提醒。');self.notice.setWordWrap(True)
        self.notice.setObjectName('warmPill')
        outer.addWidget(self.notice)
        for control in (self.phone,self.care,self.head,self.confused,self.distracted,self.focus_only,self.record):control.toggled.connect(self.save_settings)
        self.learning_mode.currentIndexChanged.connect(self.save_settings)
        for control in (self.phone_duration,self.care_duration,self.cooldown,self.brow):control.valueChanged.connect(self.save_settings)
        controller.state_changed.connect(self.on_state)
        controller.devices_changed.connect(self.on_devices)
        controller.frame_ready.connect(self.on_frame)
        controller.observation_ready.connect(self.on_observation)

    def scan(self):
        self.refresh.setEnabled(False);self.devices.setEnabled(False)
        self.controller.refresh_devices()

    def on_devices(self,items):
        old=self.devices.currentData();self.devices.clear()
        for item in items:self.devices.addItem(item['name'],item)
        if not items:
            self.devices.addItem('未发现摄像头',None)
            if not self.controller.active:self.status.setText('未发现摄像头。连接后点击“刷新设备”，也可先用本地视频测试识别。')
        elif old:
            for index in range(self.devices.count()):
                item=self.devices.itemData(index)
                if item['index']==old['index'] and item['backend']==old['backend']:self.devices.setCurrentIndex(index);break
        self.refresh.setEnabled(not self.controller.active);self.devices.setEnabled(not self.controller.active)
        self.start.setEnabled(self.controller.active or bool(items))

    def toggle_capture(self):
        if self.controller.active:self.controller.stop();return
        device=self.devices.currentData()
        if device:
            self._video_mode=False;self.policy.reset_evidence()
            self.controller.start(device['index'], device['backend'],
                                  alternatives=device.get('alternatives', ()))

    def relock_primary_user(self):
        if self.controller.state!='running':return
        if hasattr(self.controller,'relock') and self.controller.relock() and self._observation is not None:
            self._relocking_from = self._observation.primary_id
        self.flush_behaviors();self.reset_behaviors();self.calibration=None
        self._observation = self.preview.observation = None
        self._last_diagnostics_at = 0.
        self.phone_state.setText('手机 · 等待重新锁定')
        self.phone_state.setStyleSheet('')
        self.details.setText('等待重新锁定主用户。')
        self.diagnostics.setText('等待新的识别结果。')
        self.preview.update()
        self.notice.setText('正在重新锁定正前方的主用户…')

    def open_video(self):
        if self.controller.active:return
        path,_=QFileDialog.getOpenFileName(self,'选择本地视频进行识别测试','','视频文件 (*.mp4 *.avi *.mov *.mkv *.webm)')
        if path:
            self._video_mode=True;self.policy.reset_evidence();self.controller.start(path)

    def on_state(self,state,text):
        active=self.controller.active or state in {'starting','previewing','running','stopping'}
        self.status.setText(text)
        self.start.setText('关闭视频' if self._video_mode and active else '关闭摄像头' if active else '开启摄像头')
        self.start.setEnabled(state!='stopping' and (active or self.devices.currentData() is not None))
        self.video.setEnabled(not active);self.refresh.setEnabled(not active);self.devices.setEnabled(not active)
        self.calibrate.setEnabled(state=='running' and not self._video_mode)
        self.calibrate_frown.setEnabled(state=='running' and not self._video_mode and self.settings.baseline is not None)
        self.relock_btn.setEnabled(state=='running')
        if state not in {'previewing','running'}:
            self.flush_behaviors();self.reset_behaviors()
            self._relocking_from = None
            if not self._video_mode:
                self.presence_changed.emit({'state':'unknown','timestamp':time.monotonic(),
                    'reason':'摄像头未运行','text':'未观测 · '+text})
            self.preview.clear(text);self.details.setText('手机：—    手部：—    面部：—')
            self.phone_state.setText('手机 · 等待画面')
            self.phone_state.setStyleSheet('')
            self.performance.setText('预览帧率：— · 面部延迟：—');self.diagnostics.setText('等待识别结果。')
            self._observation=None;self._last_preview_at=None;self._preview_fps=0.
            self._last_diagnostics_at=0.
            self.policy.reset_evidence();self.calibration=None
        if state in {'off','error'}:self.notice.setText(text)
        elif state=='previewing':self.notice.setText('画面已连接，识别功能启动后可校准和提醒。')
        elif state=='running':self.notice.setText('视频测试中：仅显示识别结果，不自动提醒。' if self._video_mode else '已开启本地识别，等待稳定的观察结果。')

    def save_settings(self,*args):
        s=self.settings
        s.phone_enabled=self.phone.isChecked();s.care_enabled=self.care.isChecked();s.focus_only=self.focus_only.isChecked()
        s.head_enabled=self.head.isChecked();s.learning_mode=self.learning_mode.currentData()
        s.confused_enabled=self.confused.isChecked();s.distracted_enabled=self.distracted.isChecked()
        if s.record_behaviors!=self.record.isChecked():self.flush_behaviors();self.reset_behaviors()
        s.record_behaviors=self.record.isChecked()
        s.phone_seconds=self.phone_duration.value();s.care_seconds=self.care_duration.value()
        s.cooldown_seconds=self.cooldown.value();s.brow_threshold=self.brow.value()
        self.policy.reset_evidence();self.brow_signal.reset();self.visual_cues.reset();self.settings_changed.emit(s.as_dict())
        self.update_baseline_label();self.update_diagnostics(force=True)

    def set_roi_visible(self,enabled):
        self.preview.show_hand_roi=enabled
        self.preview.update()

    def set_mirror(self,checked):self.preview.mirrored=checked;self.preview.update()

    def update_baseline_label(self):
        value=self.settings.baseline
        recommendation=self.settings.recommended_brow_threshold
        text='尚未校准。' if value is None else f'自然基线 {value:.2f} · 推荐阈值 {recommendation:.2f}。'
        frown=self.settings.frown_baseline
        if frown is not None:text+=f'\n皱眉样本 {frown:.2f}。'
        if self.settings.neutral_yaw is not None and self.settings.neutral_pitch is not None:
            text+=f'\n学习视角：左右 {self.settings.neutral_yaw:.0f}° / 俯仰 {self.settings.neutral_pitch:.0f}°。'
        self.baseline_label.setText(text+f'\n实际生效阈值：{self.settings.brow_threshold:.2f}，以输入框为准。')
        self.apply_recommended.setEnabled(recommendation is not None)

    def use_recommended_threshold(self):
        value=self.settings.recommended_brow_threshold
        if value is not None:self.brow.setValue(value)

    def begin_calibration(self):
        if self.controller.state!='running' or self._video_mode:return
        self.flush_behaviors();self._calibration_mode='neutral'
        self.calibration=BrowCalibration();self.policy.reset_evidence();self.brow_signal.reset()
        self.notice.setText('按平常学习姿势看学习区域，保持自然表情约 3 秒。不用转向侧置摄像头。')

    def begin_frown_calibration(self):
        if self.controller.state!='running' or self._video_mode or self.settings.baseline is None:return
        self.flush_behaviors();self._calibration_mode='frown';self.calibration=BrowCalibration()
        self.policy.reset_evidence();self.brow_signal.reset()
        self.notice.setText('保持刚才的学习姿态，做一次清晰皱眉并保持约 3 秒；不要低头或转动镜头。')

    def flush_behaviors(self):
        for event in self.behaviors.flush():
            if self.settings.record_behaviors and not self._video_mode:self.behavior_ready.emit(event)

    def reset_behaviors(self):
        self.behaviors.reset();self.brow_signal.reset();self.visual_cues.reset();self._announced.clear();self._presence_key=None
        self.policy.reset_evidence()

    def reminder_result(self,event,delivered):
        """The central coach acknowledges a candidate synchronously.

        An accepted candidate may already be queued for a better moment.
        Only retry a rejected candidate after a fresh observation.
        """
        if delivered:return
        identifier=event.behavior_id or self.behaviors.event_id(event.kind)
        if identifier:self._announced.discard(identifier)
        now=self._observation.timestamp if self._observation is not None else time.monotonic()
        self.policy._last_by_kind[event.kind]=now-self.settings.cooldown_seconds+2.
        self.policy._last_reminder=now-min(30,self.settings.cooldown_seconds)+2.
        segment=self.behaviors.segments.get(event.kind)
        evidence={'phone':self.policy._phone,'care':self.policy._care}.get(event.kind)
        if segment is not None and evidence is not None:
            evidence.duration=segment['duration'];evidence.active=segment['active'];evidence.last_seen=segment['last_positive']

    def _emit_behavior_updates(self,o,focus_active):
        events = self.behaviors.update(o,active=focus_active and not self._video_mode)
        if self._video_mode:
            return
        for event in events:
            if self.settings.record_behaviors:self.behavior_ready.emit(event)
        key=(self.behaviors.state,self.behaviors.reason)
        if key!=self._presence_key:
            self._presence_key=key
            label={'present':'在位','away':'离位','unknown':'无法判断'}[key[0]]
            self.presence_changed.emit({'state':key[0],'timestamp':o.timestamp,'reason':key[1],
                'text':label+' · '+key[1]})

    def toggle_snooze(self):
        self.gate.toggle_snooze()
        self.policy.reset_evidence()
        paused=self.gate.snoozed
        self.update_reminder_controls()
        self.notice.setText('提醒已暂停 10 分钟，预览继续。' if paused else '提醒已恢复。')

    def update_reminder_controls(self):
        gate=self.gate;now=gate.clock()
        self.snooze.setText('恢复提醒' if gate.snoozed else '暂停提醒 10 分钟')
        parts=[]
        for label,deadline in [('全部提醒',gate.snooze_until),('手机提醒',gate.phone_until),('眉部关怀',gate.care_until),
                               ('低头关怀',gate.head_until),('困惑关怀',gate.confused_until),('分心提醒',gate.distracted_until)]:
            if deadline>now:parts.append(f'{label}暂停，剩余 {max(1,round((deadline-now)/60))} 分钟')
        self.pause_status.setText('\n'.join(parts))
        self.update_diagnostics()
        if self._observation is not None:self.preview.update()

    def on_frame(self,item):
        if self.controller.state not in {'previewing','running'}:return
        now=time.monotonic()
        if self._last_preview_at is not None and now>self._last_preview_at:
            current=1/(now-self._last_preview_at)
            self._preview_fps=current if not self._preview_fps else .8*self._preview_fps+.2*current
        self._last_preview_at=now
        self._preview_delay=max(0.,(now-item.get('captured_at',now))*1000)
        self.preview.set_frame(item)
        self.update_diagnostics()

    def on_observation(self,o):
        if self.controller.state!='running':return
        if self._relocking_from is not None:
            # The worker may still have the previous owner's output in flight.
            if o.primary_id == self._relocking_from:
                return
            if o.primary_id is not None:
                self._relocking_from = None
        self.face_diagnostics.record(o)
        self._observation=o;self.preview.observation=o;self.preview.update()
        if self.calibration is not None:
            value=self.calibration.add(o) if o.face_fresh else None
            if not o.face_fresh:self.calibration=BrowCalibration()
            if value is not None:
                calibration=self.calibration;self.calibration=None;s=self.settings
                if not calibration.stable:
                    self.notice.setText('校准期间姿态或表情波动较大，未应用。请保持同一学习姿态后重试。')
                    self.update_diagnostics();return
                if self._calibration_mode=='frown':
                    if value-s.baseline<max(.08,calibration.noise*3,s.baseline_noise*3):
                        self.notice.setText('皱眉与自然表情未能可靠区分，未应用动作校准。请改善光照、适度调整视角后重试。')
                        self.update_diagnostics();return
                    new_yaw=calibration.median_feature('yaw');new_pitch=calibration.median_feature('pitch')
                    if ((new_yaw is not None and s.neutral_yaw is not None and abs(new_yaw-s.neutral_yaw)>12)
                        or (new_pitch is not None and s.neutral_pitch is not None and abs(new_pitch-s.neutral_pitch)>12)):
                        self.notice.setText('动作校准时头部视角变化过大，未应用。请保持学习姿态后重试。');return
                    s.frown_baseline=value;s.frown_geometry=calibration.median_feature('brow_geometry')
                    self.brow.setValue(s.recommended_brow_threshold)
                    self.notice.setText('个人动作校准完成，已应用推荐阈值。可随时手动调整。')
                else:
                    s.baseline=value;s.baseline_noise=calibration.noise
                    s.neutral_yaw=calibration.median_feature('yaw');s.neutral_pitch=calibration.median_feature('pitch')
                    s.neutral_roll=calibration.median_feature('roll')
                    s.neutral_geometry=calibration.median_feature('brow_geometry')
                    s.neutral_shoulder_y=calibration.median_shoulder_y()
                    s.neutral_shoulder_width=calibration.median_shoulder_width()
                    s.neutral_face_width=calibration.median_face_width()
                    s.frown_baseline=None;s.frown_geometry=None
                    self.calibrate_frown.setEnabled(True)
                    self.notice.setText('学习姿态与自然表情校准完成。可继续②皱眉动作校准；当前阈值保持不变。')
                self.settings_changed.emit(self.settings.as_dict());self.update_baseline_label()
            elif not o.faces:self.notice.setText('校准中：请让面部进入画面。')
            elif o.user_state=='multiple':self.notice.setText('校准中：请保持只有一人入镜。')
            elif not o.brow_reliable:
                feature=o.primary_features
                self.notice.setText('校准中：'+(feature.quality_reason if feature is not None and feature.quality_reason else '等待稳定主用户与可靠的眉部特征。'))
            self.update_diagnostics()
            return
        o=self.brow_signal.apply(o);self._observation=o;self.preview.observation=o
        cues=self.visual_cues.update(o)
        if not self._video_mode:self.visual_cues_ready.emit(cues)
        paused=self.gate.snoozed
        focus_active,visible=self.context()
        self._emit_behavior_updates(o,focus_active)
        # A repeated candidate for the same episode must not consume the
        # global cooldown or suppress a different reminder that could be sent.
        phone_delivered = self.behaviors.event_id('phone') in self._announced
        care_delivered = self.behaviors.event_id('care') in self._announced
        event=self.policy.update(o,focus_active=focus_active,pet_visible=visible,snoozed=paused or self._video_mode,
            phone_paused=self.gate.phone_paused or phone_delivered,
            care_paused=self.gate.care_paused or care_delivered)
        identifier=None
        if event:
            identifier=self.behaviors.event_id(event.kind)
            if identifier:event=replace(event,behavior_id=identifier if self.settings.record_behaviors else None)
        head_segment=self.behaviors.segments.get('head_down')
        head_wait=self.settings.head_seconds*({'computer':1,'mixed':2,'paper':3}[self.settings.learning_mode])
        if (event is None and self.settings.head_enabled and focus_active and visible and not paused
            and not self._video_mode and not self.gate.head_paused and head_segment
            and head_segment['confirmed'] and head_segment['duration']>=head_wait
            and head_segment['id'] not in self._announced and head_down(o,self.settings)
            and self.policy.cooldown_remaining(o.timestamp,'head_down')<=0):
            identifier=head_segment['id']
            event=FeedbackEvent('head_down','低头已经有一会儿了。\n是在看书写题吗？也可以抬头活动一下。','care',identifier if self.settings.record_behaviors else None)
            self.policy._last_reminder=o.timestamp;self.policy._last_by_kind['head_down']=o.timestamp
        if event:
            if identifier:self._announced.add(identifier)
            self._last_notice_at=o.timestamp
            # A connected coach replaces this fallback with the real decision
            # (including deferral and withdrawal) in the same Qt signal call.
            self.notice.setText('刚刚提醒条件已满足，正在确认时机。');self.feedback_requested.emit(event)
        elif o.timestamp-self._last_notice_at>8:
            if self._video_mode:message='视频测试中：仅显示识别结果，不自动提醒。'
            elif paused:message='提醒已暂停，预览继续。'
            elif not visible:message='桌宠已隐藏，自动提醒暂停。'
            elif self.settings.focus_only and not focus_active:message='预览中。开始专注计时后，才会触发自动提醒。'
            elif o.person_fresh and o.primary_id is None and len(o.persons)>1:message='画面中多人距离相近，请让主用户靠近镜头或单独入镜。'
            elif o.user_state=='multiple':message='已确认多人入镜，自动提醒暂停。'
            elif not o.faces:message='已锁定主用户，等待面部可见。' if o.primary_body is not None else '等待主用户入镜。'
            elif not o.face_fresh:message='面部结果已过期，等待新的识别结果。'
            elif not o.has_primary:message='人脸暂不确定，暂停累计：'+FACE_REASONS.get(o.face_reason,'等待稳定主用户')
            elif self.gate.phone_paused:message='手机提醒暂时暂停，眉部关怀仍按设置工作。'
            elif o.phone_in_use and self.policy.phone_duration>0:message=f'持续看手机 {self.policy.phone_duration:.0f} / {self.settings.phone_seconds} 秒'
            elif self.policy.care_duration>0:message=f'眉部变化：{self.policy.care_duration:.0f} / {self.settings.care_seconds} 秒'
            else:message='正在安静陪伴，提醒之间会保留冷却时间。'
            self.notice.setText(message)
        self.update_diagnostics()

    def update_diagnostics(self,force=False):
        now=time.monotonic()
        if not force and now-self._last_diagnostics_at<.2:return
        o=self._observation
        if o is None:
            self.performance.setText(f'预览 {self._preview_fps:.0f} 帧/秒 · 等待识别结果')
            return
        self._last_diagnostics_at=now;o=o.freshened(now)
        attention = o.phone_attention
        status = PHONE_REASONS.get(attention.reason, '暂时无法判断') if attention else '等待判断'
        self.phone_state.setText('手机 · ' + status)
        style = 'color:#16604C;font-weight:600' if o.phone_in_use else ''
        if self.phone_state.styleSheet()!=style:
            self.phone_state.setStyleSheet(style)
        phone_text=('等待更新' if not o.phone_fresh else
            '未能关联主用户' if o.unassigned_phone else
            f'已识别 {max(p.score for p in o.phones):.0%}' if o.phones else '未识别')
        brow_text=f'{o.brow_score:.2f}' if o.brow_reliable else '等待确认'
        face_text=FACE_REASONS.get(o.face_reason,'单人' if o.has_primary else '等待确认') if o.face_fresh else '已过期'
        hand_text = '手部靠近' if o.phone_near_hand else '无手部关联'
        if attention and attention.holding is not None and attention.holding >= .65:
            hand_text = '疑似持机'
        self.details.setText(f'手机：{phone_text} · {hand_text} · 人脸候选 {len(o.faces)}（{face_text}）\n'
            f'手部 {len(o.hands) if o.face_fresh else 0} · 眉部分值 {brow_text} / 阈值 {self.settings.brow_threshold:.2f}')
        feature=o.primary_features
        if feature is not None:
            if feature.quality_reason:self.details.setText(self.details.text()+'\n'+feature.quality_reason)
            elif feature.yaw is not None and feature.pitch is not None:
                delta='尚未校准学习姿态' if self.settings.neutral_pitch is None else f'相对俯仰 {feature.pitch-self.settings.neutral_pitch:+.0f}°'
                self.details.setText(self.details.text()+f'\n当前左右 {feature.yaw:.0f}° · {delta}')
        visible=sum(score >= BODY_POINT_MIN_SCORE for _,_,score in o.body_points)
        body=f'{visible} / 17 个关键点' if visible else '等待主用户身体姿态'
        self.details.setText(self.details.text()+f'\n身体姿态：{body}')
        age=max(0.,(now-o.timestamp)*1000) if o.asynchronous else o.inference_ms
        body_speed=f' / 身体 {o.body_ms:.0f} ms' if o.body_ms>0 else ''
        self.performance.setText(f'预览 {self._preview_fps:.0f} 帧/秒 · 显示延迟 {self._preview_delay:.0f} ms · 面部结果 {age:.0f} ms\n'
            f'面部 {o.face_ms:.0f} / 手部 {o.hand_ms:.0f} / 物体 {o.phone_ms:.0f} ms{body_speed} · 检测 {o.face_fps:.1f} / {o.phone_fps:.1f} 次/秒')
        use_speed = f'\n本帧视线与持机分析 {attention.elapsed_ms:.0f} ms' if attention and attention.elapsed_ms else ''
        self.performance.setToolTip('显示延迟：应用读取画面到界面接收，不含摄像头硬件内部延迟。\n'
            '面部结果：对应画面被读取到现在的时间。\n检测频率依次为面部/手部、物体/身体。')
        if use_speed:
            self.performance.setToolTip(self.performance.toolTip()+use_speed)
        focus,visible=self.context();s=self.settings
        common=None
        if self._video_mode:common='视频测试，仅显示结果'
        elif self.calibration is not None:common='正在校准，暂停提醒'
        elif self.gate.snoozed:common='全部提醒已暂停'
        elif not visible:common='桌宠已隐藏'
        elif s.focus_only and not focus:common='尚未开始专注计时'
        elif not o.face_fresh:common='面部结果过期，等待更新'
        elif o.user_state=='multiple':common='已确认多人，暂停累计'
        elif not o.faces:common='没有检测到面部'
        elif not o.has_primary:common='暂不确定，暂停累计：'+FACE_REASONS.get(o.face_reason,'等待稳定主用户')
        def reason(kind):
            phone=kind=='phone'
            if not (s.phone_enabled if phone else s.care_enabled):return '开关已关闭'
            if common:return common
            if self.gate.phone_paused if phone else self.gate.care_paused:return '此类提醒已暂缓'
            if self.behaviors.event_id(kind) in self._announced:return '本次已提醒'
            if phone:
                if attention is not None and not o.phone_in_use:return status
                if not o.phone_fresh:return '手机结果未就绪或过期'
                if not o.phones:return '未识别到手机'
                if attention is None:return '已识别手机，等待视线判断'
                progress=f'{self.policy.phone_duration:.1f} / {s.phone_seconds} 秒'
            else:
                if not o.brow_reliable:return feature.quality_reason if feature is not None and feature.quality_reason else '等待主用户的可靠眉部特征'
                if o.brow_active is False or (o.brow_active is None and o.brow_score<s.brow_threshold):return f'分值 {o.brow_score:.2f}，未达到 {s.brow_threshold:.2f}'
                progress=f'{self.policy.care_duration:.1f} / {s.care_seconds} 秒'
            cooldown=self.policy.cooldown_remaining(o.timestamp,kind)
            if cooldown>0:return f'冷却剩余 {cooldown:.0f} 秒；累计 {progress}'
            return '持续累计 '+progress
        down=head_down(o,s)
        head_uncalibrated=s.neutral_pitch is None
        head_reason='请先校准学习姿态' if head_uncalibrated else '头部姿态无法判断' if down is None else '持续低头（不等于分心）' if down else '相对学习姿态正常'
        presence={'present':'在位','away':'离位','unknown':'无法判断'}[self.behaviors.state]
        cues=self.visual_cues.latest
        extra_cues=[]
        if cues.hand_face_seconds>=1.:extra_cues.append(f'托腮/扶额 {cues.hand_face_seconds:.0f}s')
        if cues.head_turn_seconds>=2.:extra_cues.append(f'侧头偏离 {cues.head_turn_seconds:.0f}s')
        if cues.yaw_switches_30s>=2:extra_cues.append(f'近期张望 {cues.yaw_switches_30s}次')
        if cues.perclos_30s>=.2:extra_cues.append(f'闭眼占比 {cues.perclos_30s:.0%}')
        elif cues.yawn_count_120s>=1:extra_cues.append(f'哈欠 {cues.yawn_count_120s}次')
        if cues.slouch_seconds>=3.:extra_cues.append(f'趴桌/下沉 {cues.slouch_seconds:.0f}s')
        if cues.too_close_seconds>=5.:extra_cues.append(f'离屏较近 {cues.too_close_seconds:.0f}s')
        cue_line='\n细粒度线索：'+(' · '.join(extra_cues) if extra_cues else f'微表情 {cues.expression_score:.2f}（平稳）')
        self.diagnostics.setText(f'手机提醒：{reason("phone")}\n眉部关怀：{reason("care")}\n头部：{head_reason}\n工位：{presence} · {self.behaviors.reason}{cue_line}')

    def showEvent(self,event):
        super().showEvent(event)
        self.update_reminder_controls()
        if not self._control_timer.isActive():self._control_timer.start()

    def hideEvent(self,event):
        self._control_timer.stop()
        super().hideEvent(event)

    def closeEvent(self,event):
        self._control_timer.stop()
        self.controller.stop();self.preview.clear();self.calibration=None
        self.hide();event.ignore()
