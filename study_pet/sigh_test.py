"""Standalone microphone test for the pet's Surround Sound classifier."""
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from threading import Event

from PySide6.QtCore import QStandardPaths, Qt, QThread, Signal, Slot
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFormLayout, QFrame, QHBoxLayout, QLabel, QPlainTextEdit,
    QProgressBar, QPushButton, QVBoxLayout, QWidget,
)

from .audio_sensing import _listen, microphone_choices
from .personal_sigh import PersonalSigh


class MicrophoneTest(QThread):
    message = Signal(str, object)

    def __init__(self, microphone, sensitivity, personal_sigh, parent):
        super().__init__(parent)
        self.microphone = microphone
        self.sensitivity = sensitivity
        self.personal_sigh = personal_sigh
        self.stop = Event()

    def run(self):
        try:
            _listen(self.stop, self.message.emit, microphone=self.microphone,
                    sensitivity=self.sensitivity, personal_sigh=self.personal_sigh,
                    diagnostics=True)
        except Exception as error:
            self.message.emit('error', f'测试未能运行：{error}')


class SighTestWindow(QWidget):
    def __init__(self, settings, personal_sigh_path=None):
        super().__init__()
        self.worker = None
        self.closing = False
        self.count = 0
        self.playback = False
        self.personal_sigh_path = Path(personal_sigh_path) if personal_sigh_path else None
        self.personal_sigh = (PersonalSigh(self.personal_sigh_path)
                              if self.personal_sigh_path else None)
        self.setObjectName('panel')
        self.setWindowTitle('叹气检测测试 · Surround Sound')
        self.resize(580, 520)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(12)

        title = QLabel('叹气检测实时测试')
        title.setObjectName('title')
        layout.addWidget(title)

        ctrl_card = QFrame()
        ctrl_card.setObjectName('card')
        ctrl_layout = QVBoxLayout(ctrl_card)
        ctrl_layout.setContentsMargins(16, 14, 16, 14)
        ctrl_layout.setSpacing(10)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        self.device = QComboBox()
        self.device.addItem('系统默认麦克风', '')
        try:
            import sounddevice
        except (ImportError, OSError):
            sounddevice = None
        if sounddevice is not None:
            try:
                for name in microphone_choices(sounddevice):
                    self.device.addItem(name, name)
            except sounddevice.PortAudioError:
                pass  # Starting capture reports the device error and permits a retry.
        saved = settings.get('sigh_microphone')
        if saved and self.device.findData(saved) < 0:
            self.device.addItem(f'{saved}（未连接）', saved)
        self.device.setCurrentIndex(max(0, self.device.findData(saved)))
        self.mode = QComboBox()
        for key, label in [('sensitive', '灵敏'), ('balanced', '均衡'), ('conservative', '保守')]:
            self.mode.addItem(label, key)
        index = self.mode.findData(settings.get('sigh_sensitivity', 'balanced'))
        self.mode.setCurrentIndex(index if index >= 0 else 1)
        form.addRow('输入设备', self.device)
        form.addRow('灵敏度', self.mode)
        ctrl_layout.addLayout(form)
        self.button = QPushButton('开始检测')
        self.button.setObjectName('primary')
        self.button.setMinimumWidth(104)
        self.button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.button.clicked.connect(self.toggle)
        self.status = QLabel('点击开始后，自然叹一口气。音频只在本机内存中分析。')
        self.status.setObjectName('muted')
        self.status.setWordWrap(True)
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(self.button)
        row.addWidget(self.status, 1)
        ctrl_layout.addLayout(row)
        layout.addWidget(ctrl_card)

        metric_card = QFrame()
        metric_card.setObjectName('card')
        metric_layout = QVBoxLayout(metric_card)
        metric_layout.setContentsMargins(16, 14, 16, 14)
        metric_layout.setSpacing(8)
        self.level = QProgressBar()
        self.level.setRange(-80, 0)
        self.level.setAccessibleName('麦克风输入音量')
        self.score = QLabel()
        self.personal_score = QLabel()
        self.verdict = QLabel()
        self.verdict.setWordWrap(True)
        metrics = QFormLayout()
        metrics.setContentsMargins(0, 0, 0, 0)
        metrics.setSpacing(8)
        metrics.addRow('输入音量', self.level)
        metrics.addRow('叹气峰值分数', self.score)
        metrics.addRow('个人样本匹配', self.personal_score)
        metrics.addRow('当前判断', self.verdict)
        metric_layout.addLayout(metrics)
        self.summary = QLabel()
        self.summary.setObjectName('warmPill')
        metric_layout.addWidget(self.summary)
        layout.addWidget(metric_card)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(150)
        self.log.setAccessibleName('叹气检测记录')
        self.log.setPlaceholderText('检测到叹气后，这里会显示时间和分数。')
        layout.addWidget(self.log, 1)
        self.reset_metrics()

    def _personal_idle_text(self):
        if self.personal_sigh is None:
            return '未启用'
        if self.personal_sigh.templates:
            return f'—（已加载 {len(self.personal_sigh.templates)} 段 256 维特征）'
        if self.personal_sigh.legacy_ignored:
            return '旧版特征已停用，请在桌宠陪伴设置重新录制'
        return '尚未录制（可在桌宠陪伴设置中录制）'

    def reset_metrics(self):
        self.count = 0
        self.playback = False
        self.level.setValue(-80)
        self.level.setFormat('—')
        self.score.setText('—')
        self.personal_score.setText(self._personal_idle_text())
        self.verdict.setText('等待采样')
        self.summary.setText('本次检测到 0 次叹气')
        self.log.clear()

    @Slot()
    def toggle(self):
        if self.worker is not None:
            self.worker.stop.set()
            self.button.setEnabled(False)
            self.status.setText('正在释放麦克风…')
            return
        if self.personal_sigh_path is not None:
            self.personal_sigh = PersonalSigh(self.personal_sigh_path)
        self.reset_metrics()
        self.status.setText('正在加载模型并打开麦克风…')
        self.device.setEnabled(False)
        self.mode.setEnabled(False)
        self.button.setText('停止检测')
        self.worker = MicrophoneTest(
            self.device.currentData(), self.mode.currentData(), self.personal_sigh, self,
        )
        self.worker.message.connect(self.update_display)
        self.worker.finished.connect(self.finished)
        self.worker.start()

    @Slot(str, object)
    def update_display(self, kind, data):
        if self.worker is None or self.worker.stop.is_set():
            return
        if kind == 'error':
            self.status.setText(data)
            self.verdict.setText('检测出错')
        elif kind == 'listening':
            name, rate = data
            self.status.setText(f'正在监听 {name} · {rate} Hz')
        elif kind == 'level':
            db = 20 * math.log10(max(1e-10, data))
            self.level.setValue(max(-80, min(0, round(db))))
            self.level.setFormat(f'{db:.0f} dBFS' if db > -80 else '低于 −80 dBFS')
        elif kind == 'playback':
            self.playback = data
        elif kind == 'window':
            peak, threshold, accepted, cooldown = data[:4]
            personal_score, personal_threshold, personal_matched = (
                data[4:7] if len(data) >= 7 else (None, None, False)
            )
            value = '—' if peak is None else f'{peak:.3f}'
            suffix = '（电脑正在播放声音）' if self.playback else ''
            self.score.setText(f'{value}　/　当前门槛 {threshold:.4f}{suffix}')
            if personal_threshold is None:
                self.personal_score.setText(self._personal_idle_text())
            elif self.playback:
                self.personal_score.setText(f'—　/　当前门槛 {personal_threshold:.3f}（外放暂停个人匹配）')
            else:
                pvalue = '—' if personal_score is None else f'{personal_score:.3f}'
                hit = '（命中）' if personal_matched else ''
                self.personal_score.setText(f'{pvalue}　/　当前门槛 {personal_threshold:.3f}{hit}')
            if peak is None:
                result = '声音太轻、变化太小或输入削波，跳过此窗口'
            elif accepted is not None:
                result = '符合叹气特征（Surround Sound）'
            elif personal_matched:
                result = '符合个人叹气特征（256 维向量）'
            else:
                result = '未达到叹气判定条件'
            if cooldown:
                result += f' · 距下次可记录还有 {math.ceil(cooldown)} 秒'
            self.verdict.setText(result)
        elif kind == 'candidate':
            self.count += 1
            self.summary.setText(f'本次检测到 {self.count} 次叹气')
            origin = '个人样本' if getattr(data, 'source', 'model') == 'personal' else 'Surround Sound'
            self.log.appendPlainText(f'{datetime.now():%H:%M:%S}　检测到叹气（{origin}）　分数 {data.score:.3f}')

    @Slot()
    def finished(self):
        worker = self.worker
        self.worker = None
        worker.deleteLater()
        if self.closing:
            self.close()
            return
        if worker.stop.is_set():
            self.status.setText('检测已停止，麦克风已释放。')
        self.level.setValue(-80)
        self.level.setFormat('—')
        self.button.setEnabled(True)
        self.button.setText('重新开始')
        self.device.setEnabled(True)
        self.mode.setEnabled(True)

    def closeEvent(self, event):
        if self.worker is not None:
            self.closing = True
            self.worker.stop.set()
            self.button.setEnabled(False)
            event.ignore()
            return
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setOrganizationName('Momo')
    app.setApplicationName('MomoStudyPet')
    folder = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
    try:
        settings = json.loads((Path(folder) / 'settings.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        settings = {}
    from .ui import apply_theme
    apply_theme(app)
    window = SighTestWindow(
        settings if isinstance(settings, dict) else {},
        personal_sigh_path=Path(folder) / 'personal_sigh.json',
    )
    window.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
