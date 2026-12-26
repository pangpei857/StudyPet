"""Paint aligned cat sprite sheets without decoding video on the desktop."""
from dataclasses import dataclass
from functools import lru_cache
import json
import logging
import math
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPainterPath, QPen, QRadialGradient


ASSETS = Path(__file__).resolve().parents[1] / "assets" / "cat-animations"


@dataclass(frozen=True)
class Animation:
    name: str
    width: int
    height: int
    view_width: int
    view_height: int
    floor: int
    fps: int
    columns: int
    frames: int
    loop: bool
    eyes: tuple
    bounds: tuple[int, int, int, int]

    @property
    def milliseconds(self):
        return math.ceil(self.frames * 1000 / self.fps)

    def frame_index(self, seconds):
        frame = max(0, int(seconds * self.fps))
        return frame % self.frames if self.loop else min(frame, self.frames - 1)

    def source_rect(self, index):
        row, column = divmod(index, self.columns)
        _, _, cell_width, cell_height = self.bounds
        return QRectF(column * cell_width, row * cell_height, cell_width, cell_height)

    def reference_rect(self, bounds):
        """The original idle viewport, centered at the bottom of the expanded canvas."""
        width = bounds.width() * self.view_width / self.width
        height = bounds.height() * self.view_height / self.height
        return QRectF(bounds.center().x() - width / 2, bounds.bottom() - height, width, height)


@dataclass(frozen=True)
class IdleReturn:
    name: str
    idle_frame: int
    fps: int
    frames: int
    bounds: tuple[int, int, int, int]

    @property
    def duration(self):
        return self.frames / self.fps


@lru_cache(maxsize=1)
def animations():
    metadata = json.loads((ASSETS / "clips.json").read_text(encoding="utf-8"))
    common = {key: metadata[key] for key in ("width", "height", "fps", "columns")}
    width, height = common["width"], common["height"]
    common.update(view_width=metadata.get("view_width", width), view_height=metadata.get("view_height", height),
                  floor=metadata.get("floor", height - 26))
    return {
        name: Animation(name=name, **common, frames=clip["frames"], loop=clip["loop"],
                        eyes=tuple(clip.get("eyes", ())), bounds=tuple(clip.get("bounds", (0, 0, width, height))))
        for name, clip in metadata["clips"].items()
    }


def _load_sheet(name):
    image = QImage(str(ASSETS / f"{name}.webp"))
    if image.isNull() or not image.hasAlphaChannel():
        logging.error("Unable to load transparent animation for %s", name)
        return QImage()
    return image.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)


_base_sheet = lru_cache(maxsize=2)(_load_sheet)
_action_sheet = lru_cache(maxsize=6)(_load_sheet)
_return_sheet = lru_cache(maxsize=12)(_load_sheet)


def _sheet(name):
    return (_base_sheet if animations()[name].loop else _action_sheet)(name)


@lru_cache(maxsize=1)
def idle_returns():
    data = json.loads((ASSETS / "returns.json").read_text(encoding="utf-8"))
    idle = animations()["idle"]
    full_bounds = (0, 0, idle.width, idle.height)
    return {
        name: IdleReturn(name, entry["idle_frame"], data["fps"], entry.get("frames", data["frames"]),
                         tuple(entry.get("bounds", full_bounds)))
        for name, entry in data["clips"].items()
    }


def warm_action(name):
    """Avoid loading an action or its return frames after the motion clock starts."""
    clips = animations()
    returns = idle_returns()
    _sheet(name)
    if name in returns:
        _return_sheet(f"{name}-to-idle")
    if name == "rest":
        for stage in ("rest_enter", "rest_exit"):
            if stage in clips:
                _sheet(stage)
            if stage in returns:
                _return_sheet(f"{stage}-to-idle")


def draw_idle_return(painter, bounds, transition, elapsed):
    sheet = _return_sheet(f"{transition.name}-to-idle")
    if sheet.isNull():
        return False
    idle = animations()["idle"]
    frame = min(transition.frames - 1, max(0, int(elapsed * transition.fps)))
    x, y, width, height = transition.bounds
    sx, sy = bounds.width() / idle.width, bounds.height() / idle.height
    target = QRectF(bounds.x() + x * sx, bounds.y() + y * sy, width * sx, height * sy)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    painter.drawImage(target, sheet, QRectF(width * frame, 0, width, height))
    return True


@lru_cache(maxsize=1)
def portrait():
    return QImage(str(ASSETS / "portrait.png"))


def pet_icon():
    return QIcon(str(ASSETS.parent / "cat.ico"))


def _draw_eyes(painter, sheet, source, target, eyes, gaze):
    """Move the open-eye texture slightly and feather it into the video frame."""
    dx, dy = gaze[0] * 2.7, gaze[1] * 2.4
    if abs(dx) + abs(dy) < .16:
        return
    width, height = 23, 20
    gradient = QRadialGradient(QPointF(1, 1), 1)
    gradient.setColorAt(.50, QColor(0, 0, 0, 255))
    gradient.setColorAt(1, QColor(0, 0, 0, 0))
    patch = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
    for cx, cy in eyes:
        x, y = cx - width / 2, cy - height / 2
        patch.fill(Qt.GlobalColor.transparent)
        eye_painter = QPainter(patch)
        eye_painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        eye_painter.drawImage(
            QRectF(0, 0, width, height), sheet,
            QRectF(source.x() + x - target.x() - dx, source.y() + y - target.y() - dy, width, height),
        )
        eye_painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
        eye_painter.scale(width / 2, height / 2)
        eye_painter.fillRect(QRectF(0, 0, 2, 2), gradient)
        eye_painter.end()
        painter.drawImage(QPointF(x, y), patch)


def draw_cat(painter, bounds, seconds=0., mood="idle", gaze=(0., 0.), hovering=False):
    animation = animations()[mood]
    sheet = _sheet(animation.name)
    if sheet.isNull():
        painter.drawImage(bounds, portrait())
        return
    index = animation.frame_index(seconds)
    source = animation.source_rect(index)
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    painter.translate(bounds.topLeft())
    painter.scale(bounds.width() / animation.width, bounds.height() / animation.height)
    if hovering and mood == "idle":
        foot = QPointF(animation.width / 2, animation.floor)
        painter.translate(foot)
        painter.rotate(math.sin(seconds * 3) * .8)
        painter.translate(-foot)
    target = QRectF(*animation.bounds)
    painter.drawImage(target, sheet, source)
    if animation.eyes and animation.eyes[index]:
        _draw_eyes(painter, sheet, source, target, animation.eyes[index], gaze)
    painter.restore()


@dataclass(frozen=True)
class PeekSprite:
    edge: str
    width: int
    height: int
    display_width: int
    display_height: int
    eyes: tuple[tuple[float, float], ...]


@lru_cache(maxsize=1)
def peek_sprites():
    path = ASSETS / "peek.json"
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    result = {}
    for edge in ("right", "top"):
        entry = raw.get(edge)
        if not entry:
            continue
        result[edge] = PeekSprite(
            edge=edge,
            width=int(entry["width"]),
            height=int(entry["height"]),
            display_width=int(entry["display_width"]),
            display_height=int(entry["display_height"]),
            eyes=tuple((float(cx), float(cy)) for cx, cy in entry.get("eyes", ())),
        )
    if "right" in result:
        r = result["right"]
        result["left"] = PeekSprite(
            edge="left",
            width=r.width,
            height=r.height,
            display_width=r.display_width,
            display_height=r.display_height,
            eyes=tuple((r.width - cx, cy) for cx, cy in r.eyes),
        )
    return result


@lru_cache(maxsize=4)
def _peek_image(edge):
    key = "right" if edge == "left" else edge
    image = _load_sheet(f"peek_{key}")
    if image.isNull() or edge != "left":
        return image
    return image.flipped(Qt.Orientation.Horizontal) if hasattr(image, "flipped") else image.mirrored(True, False)


def _draw_peek_eyes(painter, image, eyes, gaze):
    """Feathered pupil tracking scaled for the close-up peeking sprite eyes."""
    dx, dy = gaze[0] * 4.0, gaze[1] * 3.4
    if abs(dx) + abs(dy) < .16:
        return
    width, height = 34, 30
    gradient = QRadialGradient(QPointF(1, 1), 1)
    gradient.setColorAt(.46, QColor(0, 0, 0, 255))
    gradient.setColorAt(1, QColor(0, 0, 0, 0))
    patch = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
    for cx, cy in eyes:
        x, y = cx - width / 2, cy - height / 2
        patch.fill(Qt.GlobalColor.transparent)
        eye_painter = QPainter(patch)
        eye_painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        eye_painter.drawImage(
            QRectF(0, 0, width, height), image,
            QRectF(x - dx, y - dy, width, height),
        )
        eye_painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
        eye_painter.scale(width / 2, height / 2)
        eye_painter.fillRect(QRectF(0, 0, 2, 2), gradient)
        eye_painter.end()
        painter.drawImage(QPointF(x, y), patch)


def _draw_peek_blink(painter, image, eyes, blink):
    if blink <= 0.05 or not eyes:
        return
    ordered = sorted(eyes, key=lambda pt: pt[0])
    tilt_rad = (math.atan2(ordered[1][1] - ordered[0][1], ordered[1][0] - ordered[0][0])
                if len(ordered) >= 2 else 0.0)
    tilt_deg = math.degrees(tilt_rad)
    # Local head-up unit vector in sprite space (perpendicular above the eye line).
    ux, uy = math.sin(tilt_rad), -math.cos(tilt_rad)
    pw, ph = 46, 38
    mask = QRadialGradient(QPointF(1, 1), 1)
    mask.setColorAt(0.55, QColor(0, 0, 0, 255))
    mask.setColorAt(1.0, QColor(0, 0, 0, 0))
    lid_patch = QImage(pw, ph, QImage.Format.Format_ARGB32_Premultiplied)
    for cx, cy in eyes:
        # Sample real surrounding fur slightly above each eye so the eyelid matches fur texture & lighting.
        lid_patch.fill(Qt.GlobalColor.transparent)
        lp = QPainter(lid_patch)
        lp.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        lp.setRenderHint(QPainter.RenderHint.Antialiasing)
        lp.translate(pw / 2, ph / 2)
        lp.rotate(-tilt_deg)
        lp.translate(-(cx + ux * 19.0), -(cy + uy * 19.0))
        lp.drawImage(QPointF(0, 0), image)
        lp.resetTransform()
        # Clip to descending upper eyelid region before soft radial feathering.
        lid_bottom = 5.0 + 27.0 * min(1.0, blink)
        lp.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
        lp.fillRect(QRectF(0, 0, pw, lid_bottom), QColor(0, 0, 0, 255))
        lp.scale(pw / 2, ph / 2)
        lp.fillRect(QRectF(0, 0, 2, 2), mask)
        lp.end()

        painter.save()
        painter.translate(cx, cy)
        painter.rotate(tilt_deg)
        painter.setOpacity(min(1.0, blink * 1.15))
        painter.drawImage(QPointF(-pw / 2, -ph / 2), lid_patch)
        if blink >= 0.35:
            y = -ph / 2 + lid_bottom - 1.5
            arc = QPainterPath()
            arc.moveTo(-13.5, y - 2.0)
            arc.quadTo(0.0, y + 3.2, 13.5, y - 2.0)
            painter.setPen(QPen(QColor(74, 55, 42, int(200 * blink)), 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(arc)
        painter.restore()


def draw_peek(painter, bounds, edge, seconds=0., gaze=(0., 0.), peek_amount=1.0, blink=0.0):
    sprite = peek_sprites().get(edge)
    image = _peek_image(edge) if sprite else QImage()
    if sprite is None or image.isNull():
        draw_cat(painter, bounds, seconds, "idle", gaze, False)
        return
    amount = max(0.0, min(1.12, float(peek_amount)))
    # Gentle shy breathing + curious tiny peek-out / tuck-in wave while resting at edge.
    # Keep a small floor on `slide` so OutBack bounce and subtle sway never expose the straight edge cut.
    shy_wave = 0.5 * (1.0 - math.cos(seconds * 1.5))
    pop_tilt = (amount - 1.0) * (16.0 if edge == "left" else -16.0 if edge == "right" else 0.0)
    sway_deg = math.sin(seconds * 1.85) * 1.15 * min(1.0, amount) + pop_tilt
    base_slide = max(0.018, 1.0 - amount * 0.96)
    slide = base_slide + 0.024 * shy_wave * min(1.0, amount)

    painter.save()
    painter.setClipRect(bounds)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.translate(bounds.topLeft())
    sx = bounds.width() / max(1, sprite.width)
    sy = bounds.height() / max(1, sprite.height)
    painter.scale(sx, sy)

    if edge == "right":
        painter.translate(slide * sprite.width, 0.0)
        pivot = QPointF(sprite.width, sprite.height * 0.56)
    elif edge == "left":
        painter.translate(-slide * sprite.width, 0.0)
        pivot = QPointF(0.0, sprite.height * 0.56)
    else:
        painter.translate(0.0, -slide * sprite.height)
        pivot = QPointF(sprite.width * 0.5, 0.0)

    painter.translate(pivot)
    painter.rotate(sway_deg)
    painter.translate(-pivot)

    full = QRectF(0, 0, sprite.width, sprite.height)
    painter.drawImage(full, image, full)
    if sprite.eyes and blink < 0.75:
        _draw_peek_eyes(painter, image, sprite.eyes, gaze)
    if blink > 0.05:
        _draw_peek_blink(painter, image, sprite.eyes, blink)
    painter.restore()
