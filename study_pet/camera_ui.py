"""User-controlled local vision preview and reminder settings."""
import time
from dataclasses import replace

from PySide6.QtCore import QPointF, QRectF, Qt, Signal, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QAbstractSpinBox,QCheckBox,QComboBox,QDoubleSpinBox,QFileDialog,QFormLayout,
    QHBoxLayout,QLabel,QLayout,QPushButton,QScrollArea,QSizePolicy,QSpinBox,QVBoxLayout,QWidget,QGroupBox)

from .perception import BrowCalibration, ReminderPolicy, VisionSettings, ReminderGate, FeedbackEvent
from .vision_behavior import BrowSignal, BehaviorTracker, VisualCueTracker, head_down
from .face_tracking import FaceDiagnostics
from .vision_profiles import BODY_LINKS, BODY_POINT_MIN_SCORE, DEFAULT_VISION_PROFILE, VISION_PROFILES

FACE_REASONS={
    'acquiring_primary':'正在确认主用户','primary_missing':'等待重新看清主用户',
    'extra_face_pending':'额外人脸待确认','phone_unaligned':'手机与人脸时间未对齐',
    'phone_candidate_pending':'疑似手机假脸，正在验证',
    'single_recovery':'正在确认恢复单人','confirmed_multiple':'已确认多人',
    'stale_face':'面部结果过期','invalid_timestamp':'时间戳异常',
    'stable_primary':'主用户稳定','phone_attached_filtered':'已排除疑似手机假脸',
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
        self.image=None;self.observation=None;self.mirrored=True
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
        for phone in o.phones if o.phone_fresh else ():
            rect=box_rect(phone);p.setBrush(Qt.BrushStyle.NoBrush);p.setPen(QPen(QColor('#FFD36A'),2.5));p.drawRect(rect)
            label=QRectF(rect.left(),max(target.top(),rect.top()-24),100,23)
            p.fillRect(label,QColor('#FFD36A'));p.setPen(QColor('#3B3016'))
            p.drawText(label,Qt.AlignmentFlag.AlignCenter,f'手机 {phone.score:.0%}')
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
        self.video=QPushButton('视频测试');self.video.setToolTip('使用本地视频验证识别；测试视频不会自动触发桌宠提醒。')
        self.video.clicked.connect(self.open_video)
        devices.addWidget(self.devices,1);devices.addWidget(self.refresh);devices.addWidget(self.start);devices.addWidget(self.relock_btn);devices.addWidget(self.video)
        outer.addLayout(devices)
        models = QHBoxLayout()
        models.addWidget(QLabel('识别方案'))
        self.model_profile = QComboBox()
        self.model_profile.setAccessibleName('识别方案')
        for key, profile in VISION_PROFILES.items():
            self.model_profile.addItem(profile.label, key)
        self.model_profile.setCurrentIndex(max(0, self.model_profile.findData(self.settings.model_profile)))
        self.settings.model_profile = self.model_profile.currentData()
        self.model_profile.setToolTip('YOLO 检测人体和手机。MediaPipe Pose 或 RTMPose 绘制身体关键点。切换前请关闭当前采集。')
        models.addWidget(self.model_profile,1)
        outer.addLayout(models)
        columns=QHBoxLayout();columns.setSpacing(18)
        preview_col=QVBoxLayout();preview_col.setSpacing(6)
        self.preview=PreviewCanvas();preview_col.addWidget(self.preview,1)
        self.status=QLabel('摄像头已关闭');self.status.setWordWrap(True);preview_col.addWidget(self.status)
        self.details=QLabel('手机：—    手部：—    面部：—');self.details.setWordWrap(True);self.details.setObjectName('muted')
        preview_col.addWidget(self.details)
        self.performance=QLabel('预览帧率：— · 面部延迟：—');self.performance.setWordWrap(True)
        self.performance.setObjectName('muted');preview_col.addWidget(self.performance)
        self.mirror=QCheckBox('镜像预览');self.mirror.setChecked(True)
        self.mirror.toggled.connect(self.set_mirror);preview_col.addWidget(self.mirror)
        columns.addLayout(preview_col,1)
        settings_body=QWidget()
        side=QVBoxLayout(settings_body);side.setContentsMargins(0,0,0,0);side.setSpacing(12)
        side.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        self.settings_scroll=QScrollArea();self.settings_scroll.setWidgetResizable(True)
        self.settings_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.settings_scroll.setMinimumWidth(280);self.settings_scroll.setMaximumWidth(320)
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
        preview_col.insertWidget(3,self.diagnostics)
        self.snooze=QPushButton('暂停提醒 10 分钟');self.snooze.clicked.connect(self.toggle_snooze);side.addWidget(self.snooze)
        self.pause_status=QLabel('');self.pause_status.setWordWrap(True);self.pause_status.setObjectName('muted');side.addWidget(self.pause_status)
        self._control_timer=QTimer(self);self._control_timer.timeout.connect(self.update_reminder_controls)
        self._control_timer.setInterval(1000)
        hint=QLabel('侧置摄像头：按平常学习姿势做①，再做②；移动镜头后请重新校准。接近完全侧脸或眉眼被挡时显示无法判断。\n\n低头不等于分心。纸质 / 混合模式延后姿势关怀；手机关联也不能判断用途。\n\n暂停提醒仍可记录行为摘要；取消记录可停止保存。主用户被遮挡时，会等待重新确认。')
        hint.setWordWrap(True);hint.setObjectName('muted');side.addWidget(hint);side.addStretch()
        columns.addWidget(self.settings_scroll);outer.addLayout(columns,1)
        self.notice=QLabel('等待开启。你可以随时关闭摄像头或暂停提醒。');self.notice.setWordWrap(True)
        self.notice.setObjectName('warmPill')
        outer.addWidget(self.notice)
        for control in (self.phone,self.care,self.head,self.confused,self.distracted,self.focus_only,self.record):control.toggled.connect(self.save_settings)
        self.learning_mode.currentIndexChanged.connect(self.save_settings)
        self.model_profile.currentIndexChanged.connect(self.save_settings)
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
            options = self.model_options()
            alternatives=device.get('alternatives',())
            if alternatives:options['alternatives']=alternatives
            self.controller.start(device['index'],device['backend'],**options)

    def model_options(self):
        return {'model_profile': self.settings.model_profile}

    def relock_primary_user(self):
        if self.controller.state!='running':return
        if hasattr(self.controller,'relock'):
            self.controller.relock()
        self.policy.reset_evidence();self.brow_signal.reset();self.calibration=None
        self.notice.setText('正在重新锁定正前方的主用户…')

    def open_video(self):
        if self.controller.active:return
        path,_=QFileDialog.getOpenFileName(self,'选择本地视频进行识别测试','','视频文件 (*.mp4 *.avi *.mov *.mkv *.webm)')
        if path:
            self._video_mode=True;self.policy.reset_evidence();self.controller.start(path,**self.model_options())

    def on_state(self,state,text):
        active=self.controller.active or state in {'starting','previewing','running','stopping'}
        self.status.setText(text)
        self.start.setText('关闭视频' if self._video_mode and active else '关闭摄像头' if active else '开启摄像头')
        self.start.setEnabled(state!='stopping' and (active or self.devices.currentData() is not None))
        self.video.setEnabled(not active);self.refresh.setEnabled(not active);self.devices.setEnabled(not active)
        self.model_profile.setEnabled(not active)
        self.calibrate.setEnabled(state=='running' and not self._video_mode)
        self.calibrate_frown.setEnabled(state=='running' and not self._video_mode and self.settings.baseline is not None)
        self.relock_btn.setEnabled(state=='running')
        if state not in {'previewing','running'}:
            self.flush_behaviors();self.reset_behaviors()
            self.presence_changed.emit({'state':'unknown','timestamp':time.monotonic(),
                'reason':'摄像头未运行','text':'未观测 · '+text})
            self.preview.clear(text);self.details.setText('手机：—    手部：—    面部：—')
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
        s.model_profile=self.model_profile.currentData()
        if s.record_behaviors!=self.record.isChecked():self.flush_behaviors();self.reset_behaviors()
        s.record_behaviors=self.record.isChecked()
        s.phone_seconds=self.phone_duration.value();s.care_seconds=self.care_duration.value()
        s.cooldown_seconds=self.cooldown.value();s.brow_threshold=self.brow.value()
        self.policy.reset_evidence();self.brow_signal.reset();self.visual_cues.reset();self.settings_changed.emit(s.as_dict())
        self.update_baseline_label();self.update_diagnostics(force=True)

    def set_mirror(self,checked):self.preview.mirrored=checked;self.preview.update()

    def update_baseline_label(self):
        value=self.settings.baseline
        recommendation=self.settings.recommended_brow_threshold
        text='尚未校准。' if value is None else f'自然基线 {value:.2f} · 推荐阈值 {recommendation:.2f}。'
        frown=self.settings.frown_baseline
        if frown is not None:text+=f'\n皱眉样本 {frown:.2f}。'
        if self.settings.neutral_yaw is not None:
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
            if self.settings.record_behaviors:self.behavior_ready.emit(event)

    def reset_behaviors(self):
        self.behaviors.reset();self.brow_signal.reset();self.visual_cues.reset();self._announced.clear();self._presence_key=None
        self.policy.reset_evidence()

    def reminder_result(self,event,delivered):
        """The central coach acknowledges a candidate synchronously.

        Rejected candidates are reconsidered only from a fresh observation;
        they are neither queued nor marked as already shown for this episode.
        A small retry delay avoids hammering the UI while global snooze runs.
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
            evidence.duration=segment['duration'];evidence.active=segment['active'];evidence.last_seen=now

    def _emit_behavior_updates(self,o,focus_active):
        for event in self.behaviors.update(o,active=focus_active and not self._video_mode):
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
                if self._calibration_mode!='frown' and o.head_model_enabled and calibration.median_head_pitch() is None:
                    self.notice.setText('头部姿态样本不足，未应用校准。请保持头部完整入镜后重试。')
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
                    s.neutral_head_pitch=calibration.median_head_pitch() if o.head_model_enabled else None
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
        event=self.policy.update(o,focus_active=focus_active,pet_visible=visible,snoozed=paused or self._video_mode,
            phone_paused=self.gate.phone_paused,care_paused=self.gate.care_paused)
        identifier=None
        if event:
            identifier=self.behaviors.event_id(event.kind)
            if identifier and identifier in self._announced:event=None
            elif identifier:event=replace(event,behavior_id=identifier if self.settings.record_behaviors else None)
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
            self.notice.setText('刚刚提醒：'+event.text.replace('\n',' '));self.feedback_requested.emit(event)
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
            elif self.policy.phone_duration>0:message=f'手机靠近手部：{self.policy.phone_duration:.0f} / {self.settings.phone_seconds} 秒'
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
        phone_text=('等待更新' if not o.phone_fresh else
            f'已识别 {max(p.score for p in o.phones):.0%}' if o.phones else '未识别')
        brow_text=f'{o.brow_score:.2f}' if o.brow_reliable else '等待确认'
        face_text=FACE_REASONS.get(o.face_reason,'单人' if o.has_primary else '等待确认') if o.face_fresh else '已过期'
        self.details.setText(f'手机：{phone_text} · 手部 {len(o.hands) if o.face_fresh else 0} · 人脸候选 {len(o.faces)}（{face_text}）\n'
            f'手部关联：{"满足" if o.phone_near_hand else "不满足"} · 眉部分值 {brow_text} / 阈值 {self.settings.brow_threshold:.2f}')
        feature=o.primary_features
        if feature is not None:
            if feature.quality_reason:self.details.setText(self.details.text()+'\n'+feature.quality_reason)
            elif feature.yaw is not None and feature.pitch is not None:
                delta='尚未校准学习姿态' if self.settings.neutral_pitch is None else f'相对俯仰 {feature.pitch-self.settings.neutral_pitch:+.0f}°'
                self.details.setText(self.details.text()+f'\n当前左右 {feature.yaw:.0f}° · {delta}')
        if o.head_model_enabled:
            if o.head_pitch is None:
                head_text='等待主用户头部姿态'
            elif self.settings.neutral_head_pitch is None:
                head_text=f'俯仰 {o.head_pitch:+.0f}° · 请先校准学习姿态'
            else:
                difference=(o.head_pitch-self.settings.neutral_head_pitch+180.)%360.-180.
                head_text=f'俯仰 {o.head_pitch:+.0f}° · 相对校准 {difference:+.0f}°'
            self.details.setText(self.details.text()+f'\nSemiUHPE 头部：{head_text}')
        if VISION_PROFILES[self.settings.model_profile].body_model is not None:
            visible=sum(score >= BODY_POINT_MIN_SCORE for _,_,score in o.body_points)
            if visible:
                body=f'{visible} / 17 个关键点'
            else:
                body='等待主用户身体姿态'
            self.details.setText(self.details.text()+f'\n身体姿态：{body}')
        age=max(0.,(now-o.timestamp)*1000) if o.asynchronous else o.inference_ms
        body_speed=f' / 身体 {o.body_ms:.0f} ms' if o.body_ms>0 else ''
        self.performance.setText(f'预览 {self._preview_fps:.0f} 帧/秒 · 显示延迟 {self._preview_delay:.0f} ms · 面部结果 {age:.0f} ms\n'
            f'面部 {o.face_ms:.0f} / 手部 {o.hand_ms:.0f} / 物体 {o.phone_ms:.0f} ms{body_speed} · 检测 {o.face_fps:.1f} / {o.phone_fps:.1f} 次/秒')
        self.performance.setToolTip('显示延迟：应用读取画面到界面接收，不含摄像头硬件内部延迟。\n'
            '面部结果：对应画面被读取到现在的时间。\n检测频率依次为面部/手部、物体/身体。')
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
            if phone:
                if not o.phone_fresh:return '手机结果未就绪或过期'
                if not o.phones:return '未识别到手机'
                if not o.phone_near_hand:
                    return '已识别手机，未检测到手部或手腕关联' if not o.hands else '已识别手机，手部关联不满足'
                progress=f'{self.policy.phone_duration:.1f} / {s.phone_seconds} 秒'
            else:
                if not o.brow_reliable:return feature.quality_reason if feature is not None and feature.quality_reason else '等待主用户的可靠眉部特征'
                if o.brow_active is False or (o.brow_active is None and o.brow_score<s.brow_threshold):return f'分值 {o.brow_score:.2f}，未达到 {s.brow_threshold:.2f}'
                progress=f'{self.policy.care_duration:.1f} / {s.care_seconds} 秒'
            cooldown=self.policy.cooldown_remaining(o.timestamp,kind)
            if cooldown>0:return f'冷却剩余 {cooldown:.0f} 秒；累计 {progress}'
            return '持续累计 '+progress
        down=head_down(o,s)
        head_uncalibrated=(s.neutral_head_pitch is None) if o.head_model_enabled else (s.neutral_pitch is None)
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
