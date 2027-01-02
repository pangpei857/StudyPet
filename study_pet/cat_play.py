"""Cat and feather motion in desktop coordinates scaled to the user's pet."""
from dataclasses import dataclass
import math

from PySide6.QtCore import QLineF, QPointF

from .gaze import EYE_MID_X, EYE_MID_Y, gaze_direction, smooth_gaze


CAT_SCALE = .70
CORD = 94
CONTACT = .42


def _clamp(value, low, high):
    return max(low, min(value, high))


@dataclass
class Pounce:
    """The paw aims at the feather's position at takeoff. The player can dodge."""
    clip: str
    frame: int
    mirror: bool
    start_x: float
    end_x: float
    lift: float
    paw: QPointF
    age: float = 0.
    caught: bool = False

    @classmethod
    def aim(cls, x, floor, width, lure):
        # Contact frames and paw offsets from the seated cat's centre, in sprite pixels.
        above_paws = floor - lure.y()
        if above_paws > 185:
            clip, frame, reach, height = 'encourage', 52, 100, 281
        elif above_paws > 128:
            clip, frame, reach, height = 'remind', 31, 76, 211
        elif above_paws > 68:
            clip, frame, reach, height = 'poke', 36, 100, 156
        else:
            clip, frame, reach, height = 'poke', 21, 56, 53
        right = lure.x() > x
        if lure.x() < 155 or lure.x() > width - 155:
            right = lure.x() > width / 2
        offset = reach * CAT_SCALE * (1 if right else -1)
        end = _clamp(lure.x() - offset, 116, width - 116)
        lift = max(0., above_paws - height * CAT_SCALE)
        paw = QPointF(end + offset, floor - height * CAT_SCALE - lift)
        return cls(clip, frame, right != (clip == 'poke'), x, end, lift, paw)

    @property
    def altitude(self):
        # Leave a few frames to gather before lifting off, then land under gravity.
        height = self.lift * max(0., 1 - ((self.age - CONTACT) / .33) ** 2)
        # A low, forward pounce should clear the ground, then meet the feather
        # at the same height and instant used by the catch test.
        if self.age < CONTACT and self.lift < 20:
            t = self.age / CONTACT
            reach = max(0., abs(self.end_x - self.start_x) - 45)
            height += 4 * t * (1 - t) * min(20 - self.lift, reach * .28)
        return height

    @property
    def sprite_frame(self):
        if self.age < CONTACT:
            return self.frame * self.age / CONTACT
        return self.frame + (91 - self.frame) * (self.age - CONTACT) / .56


class Chase:
    """Steer with inertia. Phase measures distance in strides, not time in a clip."""

    def __init__(self):
        self.velocity = QPointF()
        self.heading = ''
        self.phase = 0.
        self.extension = 0.
        self.spring = False
        self.gallop = False

    @property
    def speed(self):
        return math.hypot(self.velocity.x(), self.velocity.y())

    def _heading(self):
        vx, vy = self.velocity.toTuple()
        # Switch views only after crossing a diagonal by a clear margin.
        ratio = .82 if self.heading in ('up', 'down') else 1.32
        if abs(vy) > abs(vx) * ratio:
            return 'down' if vy > 0 else 'up'
        return 'right' if vx > 0 else 'left'

    def step(self, target, dt):
        distance = math.hypot(target.x(), target.y())
        # Limit the approach speed to what can be braked in the remaining distance.
        desired = min(1120., math.sqrt(2 * 4800 * distance))
        delta = target * (desired / distance) - self.velocity if distance else -self.velocity
        braking = QPointF.dotProduct(delta, self.velocity) < 0
        limit = (6800 if braking else 5000) * dt
        change = math.hypot(delta.x(), delta.y())
        old = self.velocity
        old_speed = self.speed
        self.velocity = old + delta * min(1., limit / change) if change else old
        move = (old + self.velocity) * (.5 * dt)

        speed = self.speed
        if speed > 75 or not self.heading:
            heading = self._heading()
            if heading != self.heading:
                self.spring = not self.heading and distance > 150
                self.heading = heading
                self.phase = 0.
        # Slight corrections while following a moving feather should keep the
        # paws cycling. Only a decisive stop or turn calls for planting them.
        if old_speed - speed > 3450 * dt or not distance:
            self.extension = min(self.extension, speed / 760)
        elif speed < 180 and old_speed - speed > 450 * dt:
            # Ease out of a slow trot as the last paw plants.
            self.extension = min(self.extension, max(0., (speed - 80) / 100))
        else:
            self.extension = min(1., self.extension + dt / (.19 if self.spring else .16))
        self.gallop = speed > (720 if self.gallop else 950)
        vertical = self.heading in ('up', 'down')
        if vertical or self.extension >= 1:
            self.spring = False
            length = 275 if vertical else (345 if self.gallop else 280)
            self.phase += math.hypot(move.x(), move.y()) / length
        return move


class CatPlay:
    def __init__(self, width, height, paws):
        self.width, self.height = width, height
        self.cat_x = _clamp(paws.x(), 116, width - 116)
        self.floor = _clamp(paws.y(), 312, height - 18)
        self.time = 0.
        self.grip = None
        self.tip = QPointF()
        self.lure = QPointF()
        self.swing = 0.
        self.flick = 0.
        self.chase = None
        self.mirror = self.cat_x > width - 205
        self.pounce = None
        self.gaze = (0., 0.)
        self.score = 0
        self.last_catch = None
        self._caught_grip = None
        self._ready_at = 0.

    def point(self, pos, *, flick=False):
        entering = self.grip is None
        self.grip = pos
        if entering:
            self._ready_at = self.time + .22
        if flick:
            self._caught_grip = None
            self.flick = .32
            self.swing = 470 if pos.x() < self.width / 2 else -470
        self._move_wand(0., entering)

    def leave(self):
        self.grip = None
        self.flick = self.swing = 0.

    def _move_wand(self, dt, entering=False):
        self.flick = max(0., self.flick - dt)
        kick = math.sin(math.pi * self.flick / .32)
        x, y = self.grip.x(), self.grip.y()
        # Turn the rod inwards near the left edge.
        dx = _clamp(68 - x * .48, -76, 68)
        # Let the rod extend past the top edge instead of collapsing into the grip.
        tip_y = _clamp(y - math.sqrt(116**2 - dx**2), min(20, y - 64), self.height - 97)
        self.tip = QPointF(x + dx, tip_y - 42 * kick)

        # Damped pendulum. Keep horizontal momentum when the handle changes direction.
        offset = 0. if entering else self.lure.x() - self.tip.x()
        self.swing += (-68 * offset - 7 * self.swing) * dt
        offset = _clamp(offset + self.swing * dt, -80, 80)
        bell_x = _clamp(self.tip.x() + offset, 35, self.width - 35)
        bell_y = _clamp(self.tip.y() + math.sqrt(CORD**2 - offset**2), 106, self.height - 38)
        self.lure = QPointF(bell_x, bell_y)

    @property
    def angle(self):
        return -math.degrees(math.asin((self.lure.x() - self.tip.x()) / CORD))

    def advance(self, elapsed):
        dt = _clamp(elapsed, 0., .05)
        self.time += dt
        if self.grip is not None:
            self._move_wand(dt)
            if self._caught_grip is not None and (self.grip - self._caught_grip).manhattanLength() > 48:
                self._caught_grip = None
        if self.pounce:
            self._jump(dt)
        elif self.grip is not None:
            self._track(dt)
        else:
            if self.chase:
                self._move(QPointF(), dt)
            self.gaze = smooth_gaze(self.gaze, (0., 0.), dt)

    def _move(self, target, dt):
        target = QPointF(_clamp(self.cat_x + target.x(), 116, self.width - 116) - self.cat_x,
                         _clamp(self.floor + target.y(), 312, self.height - 18) - self.floor)
        move = self.chase.step(target, dt)
        self.cat_x = _clamp(self.cat_x + move.x(), 116, self.width - 116)
        self.floor = _clamp(self.floor + move.y(), 312, self.height - 18)
        if self.chase.speed < 100 and target.manhattanLength() < 6:
            self.mirror = self.chase.heading == 'right'
            self.chase = None

    def _track(self, dt):
        dx = self.lure.x() - self.cat_x
        dy = self.lure.y() - (self.floor - 246 * CAT_SCALE)
        self.gaze = smooth_gaze(self.gaze, gaze_direction(EYE_MID_X + dx * 2, EYE_MID_Y + dy * 2), dt)
        # Approach distant targets in both axes, leaving a short final leap.
        gap = self.floor - self.lure.y()
        # In profile the nose is about 150 pixels ahead of the body centre.
        # Keep the feather just ahead while trotting, then reach with a paw.
        travel_x = dx - _clamp(dx, -170, 170)
        travel_y = _clamp(gap, 20, 320) - gap
        if not self.chase and (abs(dx) > 195 or gap < 0 or gap > 355):
            self.chase = Chase()
        if self.chase:
            self._move(QPointF(travel_x, travel_y), dt)
            return
        if self._caught_grip is None and self.time >= self._ready_at:
            self.pounce = Pounce.aim(self.cat_x, self.floor, self.width, self.lure)

    def _jump(self, dt):
        jump = self.pounce
        jump.age += dt
        t = min(1., jump.age / CONTACT)
        self.cat_x = jump.start_x + (jump.end_x - jump.start_x) * (t * t * (3 - 2 * t))
        if (self.grip is not None and not jump.caught and CONTACT <= jump.age <= CONTACT + .065
                and QLineF(self.lure, jump.paw).length() < 48):
            jump.caught = True
            self.score += 1
            self._caught_grip = self.grip
            self.last_catch = self.time, QPointF(self.lure)
            self.swing = 320 if self.lure.x() < self.cat_x else -320
        if jump.age >= .98:
            self.mirror = self.cat_x > self.width - 205 or (self.cat_x > 205 and jump.mirror)
            self.pounce = None
            self._ready_at = self.time + .18
