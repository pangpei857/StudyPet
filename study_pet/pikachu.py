"""Cat animation playback and desktop mouse interactions."""
from itertools import cycle
import random
import time
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QCursor, QImage, QPainter, QColor, QPen, QPolygonF
from PySide6.QtWidgets import QApplication, QWidget
from .cat_animation import animations, draw_cat, draw_idle_return, draw_peek, idle_returns, peek_sprites, warm_action
from .gaze import gaze_direction, smooth_gaze

ART_WIDTH, ART_HEIGHT = 280, 300
ACTION_LABELS = {
    "idle": "待机", "pet": "摸摸头", "poke": "戳肚子", "tail": "碰尾巴",
    "care": "关心", "remind": "提醒", "encourage": "鼓励", "rest": "蜷睡",
    "walk": "走两步", "stretch": "伸懒腰", "groom": "舔爪洗脸",
}
AMBIENT_INTERVAL = 60.
CROSSFADE_SECONDS = 0.16
FRAME_TICK_MS = 21  # ~48 Hz aligns cleanly with 24 fps sprite sheets for steady frame pacing.


class PetCanvas(QWidget):
    touched=Signal(str)
    double_clicked=Signal()
    dragged=Signal(QPointF)
    drag_finished=Signal()
    scale_requested=Signal(int)

    def __init__(self,parent=None):
        super().__init__(parent)
        self.setObjectName('catCanvas')
        self.setAccessibleName('猫咪桌宠，点击头部、肚子或尾巴，拖动移动，滚轮缩放')
        self.mood='idle';self.base_mood='idle';self.hovering=False
        self.peek_edge=None;self._peek_amount=1.0;self._peek_started=time.monotonic()
        self._blink_started=0.0;self._next_blink_at=self._peek_started+random.uniform(2.8,5.2)
        self._mood_started=time.monotonic();self._action_until=0.
        self.offering = None
        self._idle_return=None
        self._rest_phase=None
        self._rest_exit=None
        self._crossfade=None
        self._blend_a=None;self._blend_b=None
        self._last_frame=self._mood_started;self.gaze=(0.,0.)
        self._ambient_at=self._mood_started+AMBIENT_INTERVAL
        self._ambient_moves=cycle(('stretch','groom'))
        self.ambient_enabled=True
        self._origin=None;self._moved=False;self._double_release=False;self._touch_region='body'
        self.drag_enabled=True
        self._click_timer=QTimer(self);self._click_timer.setSingleShot(True)
        self._click_timer.timeout.connect(lambda:self.touched.emit(self._touch_region))
        self.setMouseTracking(True);self.setCursor(Qt.CursorShape.OpenHandCursor)
        self._animation=QTimer(self)
        self._animation.setTimerType(Qt.TimerType.PreciseTimer)
        self._animation.timeout.connect(self.advance);self._animation.start(FRAME_TICK_MS)

    def _has_clip(self, name):
        return name in animations()

    def _active_clip(self, now):
        if self._rest_exit is not None and self._has_clip('rest_exit'):
            started, _ = self._rest_exit
            return 'rest_exit', max(0., now - started), False
        if self.mood == 'rest' and self._rest_phase == 'enter' and self._has_clip('rest_enter'):
            return 'rest_enter', max(0., now - self._mood_started), False
        return self.mood, max(0., now - self._mood_started), self.hovering

    def _capture_outgoing(self, now):
        if self._idle_return is not None:
            transition, started = self._idle_return
            return ('return', transition, max(0., now - started))
        clip, sec, hover = self._active_clip(now)
        return ('cat', clip, sec, self.gaze, hover)

    def offer(self, prop):
        self.set_action('care', 3000)
        self.offering = prop

    def _draw_offering(self, p, bounds, now):
        if not self.offering or now >= self._action_until:
            return
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.scale(bounds.width()/280, bounds.height()/300)
        progress = min(1., (now - self._mood_started) * 3., (self._action_until - now) * 3.)
        p.setOpacity(max(0., progress))
        p.translate(165., 196. + (1-progress)*12)
        p.setPen(QPen(QColor('#674732'), 2.))
        if self.offering == 'offer_tissue':
            p.setBrush(QColor('#FFFEF5'))
            p.drawPolygon(QPolygonF([QPointF(6, 6), QPointF(3, -16), QPointF(16, -10),
                                     QPointF(28, -20), QPointF(25, 5)]))
            p.setBrush(QColor('#FFD29C'))
            p.drawRoundedRect(QRectF(-5, 1, 44, 23), 5, 5)
            p.drawLine(6, 6, 26, 6)
        else:
            p.setBrush(QColor('#BCE7E7'))
            p.drawEllipse(QRectF(20, -2, 19, 18))
            p.drawRoundedRect(QRectF(-4, -7, 33, 32), 7, 7)
            p.setBrush(QColor('#EAFBFA'))
            p.drawEllipse(QRectF(-4, -9, 33, 7))
        p.restore()

    def set_action(self, mood, milliseconds=None):
        self.offering = None
        if mood not in ACTION_LABELS:
            raise ValueError(f'Unknown action {mood}')
        clips = animations()
        animation = clips[mood]
        warm_action(mood)
        now = time.monotonic()
        entering_rest = mood == 'rest' and self._has_clip('rest_enter') and self.mood != 'rest'
        if milliseconds is None:
            duration = animation.milliseconds
            if entering_rest:
                duration += clips['rest_enter'].milliseconds
        else:
            duration = milliseconds
            if duration and not animation.loop:
                duration = min(duration, animation.milliseconds)
        if self.isVisible() and (self.mood != mood or self._idle_return is not None or self._rest_exit is not None):
            self._crossfade = (self._capture_outgoing(now), now, CROSSFADE_SECONDS)
        else:
            self._crossfade = None
        self._idle_return = None
        self._rest_exit = None
        if mood == 'rest':
            if entering_rest:
                self._rest_phase = 'enter'
            elif self._rest_phase is None:
                self._rest_phase = 'loop'
        else:
            self._rest_phase = None
        self.mood = mood
        self._mood_started = now
        self._action_until = now + duration / 1000 if duration else float('inf')
        self._ambient_at = now + AMBIENT_INTERVAL
        self.update()
        return duration

    def clear_action(self):
        self._action_until = 0.
        if self.mood != self.base_mood:
            now = time.monotonic()
            clips = animations()
            old = clips[self.mood]
            elapsed = now - self._mood_started
            outgoing = self._capture_outgoing(now) if self.isVisible() else None
            was_sleeping = self.mood == 'rest' and self._rest_phase == 'loop'
            self._idle_return = None
            self._rest_exit = None
            self._crossfade = None
            self._mood_started = now
            if was_sleeping and self.base_mood == 'idle' and self._has_clip('rest_exit') and self.isVisible():
                self._rest_phase = None
                self._rest_exit = (now, clips['rest_exit'].milliseconds / 1000)
                if outgoing is not None:
                    self._crossfade = (outgoing, now, 0.12)
                self.mood = 'idle'
                self.update()
                return
            if self.base_mood == 'rest' and self._has_clip('rest_enter'):
                self._rest_phase = 'enter'
                if outgoing is not None:
                    self._crossfade = (outgoing, now, CROSSFADE_SECONDS)
                self.mood = 'rest'
                self.update()
                return
            self._rest_phase = 'loop' if self.base_mood == 'rest' else None
            transition = idle_returns().get(self.mood) if self.base_mood == 'idle' and self.isVisible() else None
            if transition and elapsed >= (old.frames - 1) / old.fps:
                self._idle_return = (transition, now)
                idle_offset = transition.idle_frame / clips['idle'].fps
                self._mood_started += transition.duration - idle_offset
            elif outgoing is not None:
                self._crossfade = (outgoing, now, CROSSFADE_SECONDS)
            self.mood = self.base_mood
            self.update()

    def set_peek(self, edge, amount=1.0):
        edge = edge if edge in {'left', 'right', 'top'} else None
        now = time.monotonic()
        if edge != self.peek_edge:
            self.peek_edge = edge
            self._peek_started = now
            self._crossfade = None
            self._idle_return = None
            self._blink_started = 0.0
            self._next_blink_at = now + random.uniform(2.2, 4.5)
        self._peek_amount = max(0.0, min(1.12, float(amount)))
        self.update()

    def set_peek_amount(self, amount):
        self._peek_amount = max(0.0, min(1.12, float(amount)))
        self.update()

    def _blink_level(self, now):
        if self.peek_edge is None:
            return 0.0
        if self._blink_started > 0.0:
            elapsed = now - self._blink_started
            if elapsed < 0.16:
                return 1.0 - abs(elapsed / 0.08 - 1.0)
            self._blink_started = 0.0
            self._next_blink_at = now + random.uniform(3.2, 5.8)
        elif now >= self._next_blink_at:
            self._blink_started = now
        return 0.0

    def _peek_gaze_target(self):
        sprite = peek_sprites().get(self.peek_edge)
        local = QPointF(self.mapFromGlobal(QCursor.pos()))
        if sprite and sprite.eyes and self.width() > 0 and self.height() > 0:
            cx = sum(e[0] for e in sprite.eyes) / len(sprite.eyes) * self.width() / max(1, sprite.width)
            cy = sum(e[1] for e in sprite.eyes) / len(sprite.eyes) * self.height() / max(1, sprite.height)
        else:
            cx, cy = self.width() / 2.0, self.height() / 2.0
        dx, dy = (local.x() - cx) / 140.0, (local.y() - cy) / 140.0
        mag = (dx * dx + dy * dy) ** 0.5
        if mag > 1.0:
            dx, dy = dx / mag, dy / mag
        return dx, dy

    def set_base_mood(self, mood):
        self.base_mood = mood
        if not self._action_until:
            self.clear_action()

    def advance(self):
        now=time.monotonic()
        if self._action_until and now >= self._action_until:
            self.clear_action()
        if self.mood == 'rest' and self._rest_phase == 'enter' and self._has_clip('rest_enter'):
            enter_dur = animations()['rest_enter'].milliseconds / 1000
            if now - self._mood_started >= enter_dur:
                if self.isVisible():
                    self._crossfade = (self._capture_outgoing(now), now, 0.10)
                self._rest_phase = 'loop'
                self._mood_started = now
        if self._rest_exit is not None:
            exit_started, exit_dur = self._rest_exit
            if now - exit_started >= exit_dur:
                outgoing = self._capture_outgoing(now) if self.isVisible() else None
                self._rest_exit = None
                transition = idle_returns().get('rest_exit') if self.mood == 'idle' and self.isVisible() else None
                if transition is not None:
                    self._idle_return = (transition, now)
                    idle_offset = transition.idle_frame / animations()['idle'].fps
                    self._mood_started = now + transition.duration - idle_offset
                else:
                    self._mood_started = now
                    if outgoing is not None:
                        self._crossfade = (outgoing, now, CROSSFADE_SECONDS)
        if self._idle_return:
            transition, started = self._idle_return
            if now - started >= transition.duration:
                self._idle_return = None
        if self._crossfade:
            _, started, duration = self._crossfade
            if now - started >= duration:
                self._crossfade = None
        if (self.peek_edge is None and self.ambient_enabled and self.mood == 'idle' and not self._action_until
                and self._rest_exit is None and now >= self._ambient_at
                and self._origin is None and not self.hovering):
            self.set_action(next(self._ambient_moves))
        if self.peek_edge is not None:
            target = self._peek_gaze_target()
        else:
            cursor=self.canonical(self.mapFromGlobal(QCursor.pos()))
            target=gaze_direction(cursor.x(),cursor.y())
        self.gaze=smooth_gaze(self.gaze,target,now-self._last_frame)
        self._last_frame=now;self.update()

    def _draw_crossfade(self, painter, bounds, outgoing, now, progress):
        """Exact premultiplied RGBA linear blend (1 - s) * A + s * B without alpha dip."""
        dpr = max(1.0, float(self.devicePixelRatioF()))
        pw = max(1, int(round(bounds.width() * dpr)))
        ph = max(1, int(round(bounds.height() * dpr)))
        if self._blend_a is None or self._blend_a.width() != pw or self._blend_a.height() != ph:
            self._blend_a = QImage(pw, ph, QImage.Format.Format_ARGB32_Premultiplied)
            self._blend_b = QImage(pw, ph, QImage.Format.Format_ARGB32_Premultiplied)
        self._blend_a.setDevicePixelRatio(dpr)
        self._blend_b.setDevicePixelRatio(dpr)
        s = progress * progress * (3.0 - 2.0 * progress)

        # Pass 1: render outgoing pose cleanly into scratch buffer B, then scale by (1 - s) into A.
        self._blend_b.fill(Qt.GlobalColor.transparent)
        pb = QPainter(self._blend_b)
        if outgoing[0] == 'return':
            _, transition, elapsed = outgoing
            if not draw_idle_return(pb, bounds, transition, elapsed):
                draw_cat(pb, bounds, 0., 'idle', self.gaze, self.hovering)
        else:
            _, old_mood, old_sec, old_gaze, old_hover = outgoing
            draw_cat(pb, bounds, old_sec, old_mood, old_gaze, old_hover)
        pb.end()

        self._blend_a.fill(Qt.GlobalColor.transparent)
        pa = QPainter(self._blend_a)
        pa.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        pa.setOpacity(1.0 - s)
        pa.drawImage(QPointF(0, 0), self._blend_b)

        # Pass 2: render incoming pose cleanly into scratch buffer B, then add s * B into A.
        self._blend_b.fill(Qt.GlobalColor.transparent)
        pb = QPainter(self._blend_b)
        in_clip, in_sec, in_hover = self._active_clip(now)
        draw_cat(pb, bounds, in_sec, in_clip, self.gaze, in_hover)
        pb.end()

        pa.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        pa.setOpacity(s)
        pa.drawImage(QPointF(0, 0), self._blend_b)
        pa.end()

        painter.drawImage(QPointF(0, 0), self._blend_a)

    def paintEvent(self,event):
        p=QPainter(self)
        now = time.monotonic()
        bounds = QRectF(self.rect())
        if self.peek_edge is not None:
            draw_peek(p, bounds, self.peek_edge, max(0., now - self._peek_started),
                      self.gaze, self._peek_amount, self._blink_level(now))
            return
        if self._idle_return:
            transition, started = self._idle_return
            elapsed = now - started
            if elapsed < transition.duration and draw_idle_return(p, bounds, transition, elapsed):
                return
        if self._crossfade:
            outgoing, started, duration = self._crossfade
            elapsed = now - started
            if 0. <= elapsed < duration:
                raw_t = 0.20 + 0.80 * (elapsed / duration)
                self._draw_crossfade(p, bounds, outgoing, now, raw_t)
                return
            self._crossfade = None
        clip, sec, hover = self._active_clip(now)
        draw_cat(p,bounds,sec,clip,self.gaze,hover)
        self._draw_offering(p, bounds, now)

    def enterEvent(self,event):self.hovering=True;self.update()
    def leaveEvent(self,event):self.hovering=False;self.update()

    @staticmethod
    def canvas_size(factor):
        idle = animations()["idle"]
        return round(260 * factor * idle.width / idle.view_width), round(278 * factor * idle.height / idle.view_height)

    @staticmethod
    def bubble_overlap(factor, mood):
        clips = animations()
        idle = clips["idle"]
        extra_top = idle.height - idle.view_height
        if mood is not None:
            extra_top = min(extra_top, clips[mood].bounds[1])
        return int(278 * factor * extra_top / idle.view_height)

    def reference_bounds(self):
        return animations()["idle"].reference_rect(QRectF(self.rect()))

    def canonical(self,point):
        reference = self.reference_bounds()
        return QPointF(
            (point.x() - reference.x()) * ART_WIDTH / max(1, reference.width()),
            (point.y() - reference.y()) * ART_HEIGHT / max(1, reference.height()),
        )

    def cancel_pointer(self):
        self._click_timer.stop();self._origin=None;self._moved=False;self._double_release=False
        self.hovering=False
        if QWidget.mouseGrabber() is self:self.releaseMouse()
        self.setCursor(Qt.CursorShape.OpenHandCursor if self.drag_enabled else Qt.CursorShape.PointingHandCursor)

    def set_drag_enabled(self,enabled):
        self.drag_enabled=bool(enabled);self.cancel_pointer()

    def mousePressEvent(self,event):
        if event.button()==Qt.MouseButton.LeftButton:
            self._origin=event.globalPosition();self._window_origin=self.window().pos();self._moved=False;self._double_release=False
            if self.peek_edge is not None:
                self._touch_region='head'
            else:
                point=self.canonical(event.position())
                self._touch_region='tail' if point.x()>186 and point.y()>207 else 'head' if point.y()<169 else 'body'
            self.setCursor(Qt.CursorShape.ClosedHandCursor if self.drag_enabled else Qt.CursorShape.PointingHandCursor);event.accept()

    def mouseMoveEvent(self,event):
        if self._origin is not None and event.buttons() & Qt.MouseButton.LeftButton:
            delta=event.globalPosition()-self._origin
            if delta.manhattanLength()>=QApplication.startDragDistance():
                if not self._moved and self.peek_edge is not None and self.drag_enabled:
                    win=self.window()
                    if hasattr(win,'expand_for_drag'):
                        win.expand_for_drag(event.globalPosition())
                        self._window_origin=win.pos()
                        self._origin=event.globalPosition()
                        delta=QPointF(0,0)
                self._moved=True;self._click_timer.stop()
                if self.drag_enabled:self.dragged.emit(QPointF(self._window_origin)+delta)
        self.update()

    def mouseReleaseEvent(self,event):
        if event.button()==Qt.MouseButton.LeftButton:
            if self._origin is not None and not self._double_release:
                if self._moved and self.drag_enabled:self.drag_finished.emit()
                elif self._moved:pass
                else:self._click_timer.start(QApplication.doubleClickInterval()+25)
            self._origin=None
            self.setCursor(Qt.CursorShape.OpenHandCursor if self.drag_enabled else Qt.CursorShape.PointingHandCursor);event.accept()

    def mouseDoubleClickEvent(self,event):
        if event.button()==Qt.MouseButton.LeftButton:
            self._click_timer.stop();self._origin=None;self._double_release=True;self.double_clicked.emit();event.accept()

    def wheelEvent(self,event):
        delta=event.angleDelta().y() or event.pixelDelta().y()
        if delta:self.scale_requested.emit(1 if delta>0 else -1)
        event.accept()

    def hideEvent(self,event):
        self._animation.stop();self._idle_return=None;self._rest_exit=None;self._crossfade=None;self.cancel_pointer()
    def showEvent(self,event):
        self._last_frame=time.monotonic()
        self._ambient_at=self._last_frame+AMBIENT_INTERVAL
        self._animation.start(FRAME_TICK_MS)
