"""Foot and body registration for the desktop kitten's running poses."""
from dataclasses import dataclass
from functools import lru_cache

from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage

from .cat_animation import ASSETS


@lru_cache(maxsize=4)
def _sheet(name):
    image = QImage(str(ASSETS / f'{name}.png'))
    return image.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)


def warm_gait():
    for name in ('ready', 'trot', 'bound', 'depth'):
        _sheet(name)


@dataclass(frozen=True)
class Pose:
    sheet: str
    source: QRectF
    pivot_x: int
    floor: int
    scale: float
    clearance: int = 0

    def draw(self, painter):
        image = _sheet(self.sheet)
        if image.isNull():
            return False
        target = QRectF(-self.pivot_x * self.scale, -self.floor * self.scale,
                        self.source.width() * self.scale, self.source.height() * self.scale)
        painter.drawImage(target, image, self.source)
        return True


def _ready_cell(i):
    # The last two silhouettes share an off-centre gutter.
    row, col = divmod(i, 3)
    edges = (0, 512, 1008 if row == 2 else 1024, 1536)
    return QRectF(edges[col], row * 341, edges[col + 1] - edges[col], 341)


READY = tuple(
    Pose('ready', _ready_cell(i), x, y, scale)
    for i, (x, y, scale) in enumerate((
        (256, 331, .76), (226, 330, .76), (221, 330, .78),
        (238, 313, .80), (218, 305, .81), (209, 300, .82),
        (216, 295, .82), (215, 278, .84), (235, 287, .83),
    ))
)

TROT = tuple(
    Pose('trot', QRectF(i % 2 * 627, round(i // 2 * 313.5), 627, 313), x, y, .70)
    for i, (x, y) in enumerate((
        (270, 292), (276, 294), (282, 298), (279, 296),
        (275, 293), (278, 293), (269, 297), (280, 296),
    ))
)

# Register the supporting paw through each contact. Both stretched and tucked
# airborne poses already have their lift in the image, above the virtual floor.
BOUND = tuple(
    Pose('bound', QRectF(i % 2 * 512, i // 2 * 256, 512, 256), x, y, .94, air)
    for i, (x, y, air) in enumerate((
        (235, 237, 0), (241, 241, 5), (243, 239, 40), (224, 237, 4),
        (230, 233, 0), (218, 233, 0), (218, 227, 0), (218, 229, 14),
        (222, 232, 23), (218, 228, 29), (214, 224, 0), (230, 229, 0),
    ))
)

DEPTH = tuple(
    Pose('depth', QRectF(i % 4 * 313, i // 4 * 313, 313, 313), 156, y, .82, air)
    for i, (y, air) in enumerate((
        (288, 0), (288, 12), (288, 30), (291, 0), (288, 0), (288, 14), (288, 39), (288, 4),
        (295, 0), (291, 2), (291, 32), (291, 39), (291, 12), (291, 0), (291, 6), (291, 5),
    ))
)


def run_pose(chase):
    if chase.heading in ('up', 'down'):
        if chase.extension < .28:
            return READY[int(chase.extension * 10)]
        return DEPTH[(8 if chase.heading == 'up' else 0) + int(chase.phase * 8) % 8]
    if chase.extension < 1:
        if not chase.spring:
            return READY[int(chase.extension * 7)]
        # Let the crouch register before springing forward on a long chase.
        # On a short approach finish the step without winding up to jump.
        launch = (0, 1, 2, 3, 4, 5, 6, 7, 7, 7, 8)
        return READY[launch[int(chase.extension * len(launch))]]
    cycle = BOUND if chase.gallop else TROT
    return cycle[int(chase.phase * len(cycle)) % len(cycle)]
