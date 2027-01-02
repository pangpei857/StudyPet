"""Play directly on the desktop without changing the system cursor or pet position."""
import time

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QCursor, QPainter, QPainterPath, QPen, QRadialGradient, QRegion
from PySide6.QtWidgets import QWidget

from .cat_animation import animations, draw_cat
from .cat_gait import run_pose, warm_gait
from .cat_play import CAT_SCALE, CatPlay
from .wand_art import draw_wand


def _draw_kitten(p, play):
    jump = play.pounce
    pose = run_pose(play.chase) if play.chase else None
    if pose:
        mirror = play.chase.heading == 'right'
        lift = pose.clearance * pose.scale
    else:
        mirror = jump.mirror if jump else play.mirror
        lift = jump.altitude if jump else 0.

    p.save()
    p.translate(play.cat_x, play.floor)
    if mirror:
        p.scale(-1., 1.)
    p.save()
    p.translate(0 if pose else 20, 0)
    p.scale(1.35 if pose and pose.sheet in ('bound', 'trot') else 1, .18)
    shadow = QRadialGradient(0, 0, 120 + lift * .15)
    shadow.setColorAt(0, QColor(67, 34, 18, int(140 / (1 + lift / 50))))
    shadow.setColorAt(1, QColor(67, 34, 18, 0))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(shadow)
    p.drawEllipse(QPointF(), 150, 150)
    p.restore()
    if not pose or not pose.draw(p):
        p.translate(0, -lift)
        p.scale(CAT_SCALE, CAT_SCALE)
        clip = jump.clip if jump else 'idle'
        sprite = animations()[clip]
        bounds = QRectF(-300, -sprite.floor, sprite.width, sprite.height)
        gx, gy = play.gaze
        seconds = jump.sprite_frame / sprite.fps if jump else play.time
        draw_cat(p, bounds, seconds, clip, (-gx if mirror else gx, gy))
    p.restore()


def _draw_reward(p, play):
    if not play.last_catch:
        return
    when, pos = play.last_catch
    t = (play.time - when) / .85
    if t >= 1:
        return
    p.save()
    p.setOpacity(min(1., (1 - t) * 3))
    p.translate(pos)
    p.setPen(QPen(QColor('#fff9df'), 1.8))
    p.setBrush(QColor('#ffbd34'))
    for i in range(6):
        p.rotate(60)
        r = 18 + 63 * (1 - (1 - t) ** 3)
        size = (9 if i % 2 else 6) * (1 - t)
        star = QPainterPath(QPointF(r, -size))
        star.quadTo(r, 0, r + size, 0)
        star.quadTo(r, 0, r, size)
        star.quadTo(r, 0, r - size, 0)
        star.quadTo(r, 0, r, -size)
        p.drawPath(star)
    p.translate(0, -30 - 57 * t)
    heart = QPainterPath(QPointF(0, 12))
    heart.cubicTo(-31, -7, -9, -21, 0, -10)
    heart.cubicTo(9, -21, 31, -7, 0, 12)
    p.setBrush(QColor('#ff6375'))
    p.drawPath(heart)
    p.restore()


class DesktopPlay(QWidget):
    finished = Signal()

    def __init__(self, pet):
        super().__init__(pet, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.NoDropShadowWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setWindowTitle('逗猫棒')
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.BlankCursor)
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self._tick)

    def start(self, area, paws, scale):
        warm_gait()
        self.factor = scale
        home = (paws - QPointF(area.topLeft())) / scale
        self.play = CatPlay(area.width() / scale, area.height() / scale, home)
        self.setGeometry(area)
        # Keep a single compact stop control where the original dock was.
        w, h = 260, 36
        left = max(6, min(self.width() - w - 6, self.play.cat_x * scale - w / 2))
        top = min(self.height() - h - 5, (self.play.floor + 26) * scale - h / 2)
        self.stop_rect = QRectF(left, top, w, h)
        self._stop_pressed = False
        self._last_region = QRegion()
        self.show()
        self.raise_()
        self.activateWindow()
        self._point(QPointF(self.mapFromGlobal(QCursor.pos())))
        self.last_tick = time.monotonic()
        self.timer.start(16)

    def _tick(self):
        now = time.monotonic()
        self.play.advance(now - self.last_tick)
        self.last_tick = now
        # Repaint only the old and new sprite bounds, even on a 4K desktop.
        play = self.play
        lift = play.pounce.altitude if play.pounce else 0
        radius = 280 if play.chase else 225
        bounds = [QRectF(play.cat_x - radius, play.floor - lift - 340, 2 * radius, 380 + lift)]
        if play.grip is not None:
            bounds.append(QRectF(play.grip.x() - 210, play.grip.y() - 185, 420, 335))
        if play.last_catch and play.time - play.last_catch[0] < .85:
            pos = play.last_catch[1]
            bounds.append(QRectF(pos.x() - 100, pos.y() - 115, 200, 215))
        region = QRegion(self.stop_rect.toAlignedRect().adjusted(-2, -2, 2, 2))
        for rect in bounds:
            region |= QRectF(rect.topLeft() * self.factor, rect.size() * self.factor).toAlignedRect()
        self.update(region | self._last_region)
        self._last_region = region

    def _point(self, pos, flick=False):
        if self.rect().contains(pos.toPoint()):
            self.play.point(pos / self.factor, flick=flick)
        else:
            self.play.leave()

    def enterEvent(self, event):
        self._point(event.position())

    def mouseMoveEvent(self, event):
        self._point(event.position())

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._stop_pressed = self.stop_rect.contains(event.position())
            if not self._stop_pressed:
                self._point(event.position(), flick=True)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton or (
                event.button() == Qt.MouseButton.LeftButton and self._stop_pressed
                and self.stop_rect.contains(event.position())):
            self.hide()
        self._stop_pressed = False

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.hide()
        else:
            super().keyPressEvent(event)

    def leaveEvent(self, event):
        self.play.leave()

    def event(self, event):
        if event.type() == QEvent.Type.WindowDeactivate and self.isVisible():
            QTimer.singleShot(0, self, self._exit_if_inactive)
        return super().event(event)

    def _exit_if_inactive(self):
        if self.isVisible() and not self.isActiveWindow():
            self.hide()

    def hideEvent(self, event):
        self.timer.stop()
        self.play.leave()
        self.finished.emit()
        super().hideEvent(event)

    def _draw_stop(self, p):
        hovering = self.play.grip is not None and self.stop_rect.contains(self.play.grip * self.factor)
        p.setPen(QPen(QColor('#d6ac57'), 1.2))
        p.setBrush(QColor('#ffe5a0' if hovering else '#fffaf0'))
        p.drawRoundedRect(self.stop_rect, 18, 18)
        p.setPen(QColor('#563521'))
        font = p.font()
        font.setPixelSize(14)
        p.setFont(font)
        p.drawText(self.stop_rect.adjusted(14, 0, -145, 0), Qt.AlignmentFlag.AlignCenter,
                   f'抓到 {self.play.score} 次')
        p.drawText(self.stop_rect.adjusted(150, 0, -10, 0), Qt.AlignmentFlag.AlignCenter,
                   '右键 / Esc 收起')

    def paintEvent(self, event):
        p = QPainter(self)
        # On Windows an alpha of zero lets clicks through to the app underneath.
        p.fillRect(self.rect(), QColor(0, 0, 0, 1))
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        p.save()
        p.scale(self.factor, self.factor)
        _draw_kitten(p, self.play)
        p.restore()
        self._draw_stop(p)
        p.scale(self.factor, self.factor)
        if self.play.grip is not None:
            draw_wand(p, self.play.grip, self.play.tip, self.play.lure, self.play.angle)
        _draw_reward(p, self.play)
        p.end()
