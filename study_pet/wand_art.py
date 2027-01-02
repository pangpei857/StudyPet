"""Paint the feather wand in the play scene's logical coordinates."""
import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient


def _pen(color, width):
    return QPen(QColor(color), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin)


def _rod(p, length):
    # Draw along the local x-axis, with the pointer in the middle of the wrap.
    shaft = QPainterPath(QPointF(12, -2.8))
    shaft.lineTo(length, -1.1)
    shaft.lineTo(length, 1.1)
    shaft.lineTo(12, 2.8)
    shaft.closeSubpath()
    p.setBrush(QColor("#D48B52"))
    p.setPen(_pen("#673737", 1.5))
    p.drawPath(shaft)
    p.setPen(_pen("#FFE2A2", 1.3))
    p.drawLine(QPointF(16, -1.3), QPointF(length, -0.3))

    wrap = QLinearGradient(0, -5, 0, 5)
    wrap.setColorAt(0, QColor("#FFAD8C"))
    wrap.setColorAt(.5, QColor("#FA695B"))
    wrap.setColorAt(1, QColor("#BC3749"))
    p.setBrush(wrap)
    p.setPen(_pen("#71353A", 1.6))
    p.drawRoundedRect(QRectF(-16, -5, 36, 10), 4, 4)
    p.setPen(_pen("#FFD7A6", 1.4))
    for x in range(-10, 15, 6):
        p.drawLine(x, 3, x + 3, -3)
    p.setBrush(QColor("#FFD575"))
    p.setPen(_pen("#743B32", 1.3))
    p.drawRoundedRect(QRectF(16, -5, 4, 10), 1, 1)
    p.drawEllipse(QPointF(length, 0), 3.1, 3.1)


def _plume(p, turn, size, edge, light, dark):
    p.save()
    p.rotate(turn)
    p.scale(size, size)
    shape = QPainterPath(QPointF(0, 0))
    shape.cubicTo(-7, 4, -10, 13, -7, 21)
    shape.lineTo(-3, 17)
    shape.lineTo(-6, 24)
    shape.cubicTo(-4, 31, 2, 39, 9, 43)
    shape.cubicTo(7, 36, 10, 30, 9, 24)
    shape.lineTo(5, 20)
    shape.lineTo(9, 21)
    shape.cubicTo(9, 12, 7, 5, 0, 0)
    gradient = QLinearGradient(-7, 20, 10, 18)
    gradient.setColorAt(0, QColor(light))
    gradient.setColorAt(1, QColor(dark))
    p.setPen(_pen(edge, 1.4))
    p.setBrush(gradient)
    p.drawPath(shape)
    spine = QPainterPath(QPointF(0, 2))
    spine.cubicTo(-3, 13, 0, 28, 6, 38)
    p.setPen(_pen("#FFF2C8", 1.2))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(spine)
    p.restore()


def draw_wand(p: QPainter, grip: QPointF, tip: QPointF, lure: QPointF, angle: float) -> None:
    """Draw with the lure centered on the catch point. Angle is clockwise from down in degrees."""
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    # Attach the cord to the top of the bell and let it sag until pulled taut.
    radians = math.radians(angle)
    knot = lure + QPointF(math.sin(radians), -math.cos(radians)) * 18
    slack = math.sqrt(max(0, 76**2 - QPointF.dotProduct(knot - tip, knot - tip)))
    cord = QPainterPath(tip)
    cord.quadTo((tip + knot) * .5 + QPointF(.48, .95) * slack, knot)
    p.setBrush(Qt.BrushStyle.NoBrush)
    for color, width in (("#FFEABF", 3.6), ("#783C48", 1.8)):
        p.setPen(_pen(color, width))
        p.drawPath(cord)

    rod = tip - grip
    p.save()
    p.translate(grip)
    p.rotate(math.degrees(math.atan2(rod.y(), rod.x())))
    _rod(p, math.hypot(rod.x(), rod.y()))
    p.restore()

    p.translate(lure)
    p.rotate(angle)
    p.translate(0, -11)
    _plume(p, 35, .92, "#91304A", "#FF9C97", "#F22C67")
    _plume(p, -12, 1, "#135669", "#76FFEA", "#0294A9")
    gold = QRadialGradient(QPointF(-2, -3), 10)
    gold.setColorAt(0, QColor("#FFFFD6"))
    gold.setColorAt(.55, QColor("#FFCF43"))
    gold.setColorAt(1, QColor("#DE6E13"))
    p.setBrush(gold)
    p.setPen(_pen("#853F26", 1.4))
    p.drawEllipse(QPointF(0, 0), 7, 7)
    p.drawLine(0, 2, 0, 7)
    p.setBrush(QColor("#663122"))
    p.drawEllipse(QPointF(0, 2), 1.3, 1.3)
    p.restore()
