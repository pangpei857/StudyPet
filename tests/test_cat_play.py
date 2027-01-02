import unittest

from PySide6.QtCore import QPointF
from PySide6.QtGui import QImage, QPainter

from study_pet.cat_gait import BOUND, DEPTH, READY, TROT, run_pose
from study_pet.cat_play import CONTACT, CatPlay, Chase, Pounce
from study_pet.desktop_play import _draw_kitten


WIDTH, HEIGHT = 900, 600


def start_play():
    return CatPlay(WIDTH, HEIGHT, QPointF(WIDTH / 2, 470))


def advance(play, seconds):
    for _ in range(round(seconds * 60)):
        play.advance(1 / 60)


class GaitTests(unittest.TestCase):
    def test_start_and_stop_take_multiple_steps(self):
        play = CatPlay(1800, 900, QPointF(210, 520))
        play.point(QPointF(1620, 340))
        speeds = []
        poses = []
        for _ in range(120):
            x = play.cat_x
            play.advance(1 / 60)
            if not play.chase:
                break
            self.assertGreater(play.cat_x, x)
            speeds.append(play.chase.speed)
            poses.append(run_pose(play.chase))
        self.assertIsNone(play.chase)
        self.assertLess(speeds[0], speeds[5])
        self.assertLess(speeds[-1], speeds[-5])
        self.assertIn(poses[0], READY)
        self.assertIn(poses[-1], READY)
        self.assertIn(BOUND[2], poses)
        self.assertIn(BOUND[9], poses)

    def test_stride_advances_in_order_by_distance_at_different_refresh_rates(self):
        for hz in (30, 60, 120):
            chase = Chase()
            for _ in range(hz):
                chase.step(QPointF(-1500, 0), 1 / hz)
            self.assertEqual(chase.heading, 'left')
            self.assertTrue(chase.gallop)
            phase = chase.phase
            distance = 0.
            for _ in range(hz):
                move = chase.step(QPointF(-1500, 0), 1 / hz)
                distance -= move.x()
                self.assertAlmostEqual(chase.phase - phase, distance / 345)
                self.assertEqual(run_pose(chase), BOUND[int(chase.phase * len(BOUND)) % len(BOUND)])

    def test_a_slowly_moving_feather_does_not_freeze_the_paws(self):
        play = CatPlay(2200, 850, QPointF(200, 560))
        poses = []
        for i in range(120):
            play.point(QPointF(470 + i * 5, 416))
            play.advance(1 / 60)
            if i >= 60:
                self.assertFalse(play.chase.gallop)
                self.assertGreater(play.lure.x() - play.cat_x, 150)
                poses.append(run_pose(play.chase))
        for pose in TROT:
            self.assertIn(pose, poses)

    def test_fast_reversal_brakes_before_the_cat_changes_direction(self):
        chase = Chase()
        for _ in range(30):
            chase.step(QPointF(1000, 0), 1 / 60)
        coast = chase.step(QPointF(-1000, 0), 1 / 60)
        self.assertGreater(coast.x(), 0)
        self.assertEqual(chase.heading, 'right')
        for _ in range(30):
            chase.step(QPointF(-1000, 0), 1 / 60)
            if chase.heading == 'left':
                break
        self.assertEqual(chase.heading, 'left')
        self.assertLess(chase.speed, 200)
        self.assertIn(run_pose(chase), READY)

    def test_vertical_chases_face_the_direction_of_motion(self):
        for y, frames in ((-700, DEPTH[8:]), (700, DEPTH[:8])):
            chase = Chase()
            for i in range(40):
                chase.step(QPointF(45, y), 1 / 60)
                if i > 12:
                    self.assertIn(run_pose(chase), frames)

    def test_leaving_the_screen_coasts_to_a_stop(self):
        play = CatPlay(2200, 850, QPointF(200, 560))
        play.point(QPointF(2100, 400))
        advance(play, .5)
        x = play.cat_x
        play.leave()
        advance(play, .4)
        self.assertGreater(play.cat_x, x)
        self.assertIsNone(play.chase)
        stopped = play.cat_x
        advance(play, .5)
        self.assertEqual(play.cat_x, stopped)

    def test_run_paints_a_silhouette_on_a_transparent_desktop(self):
        play = CatPlay(2200, 850, QPointF(200, 560))
        play.point(QPointF(2100, 400))
        advance(play, .5)
        canvas = QImage(600, 400, QImage.Format.Format_ARGB32_Premultiplied)
        canvas.fill(0)
        with QPainter(canvas) as painter:
            painter.translate(300 - play.cat_x, 350 - play.floor)
            _draw_kitten(painter, play)
        self.assertGreater(canvas.pixelColor(300, 250).alpha(), 200)
        self.assertEqual(canvas.pixelColor(5, 5).alpha(), 0)

    def test_every_pose_has_a_body_and_transparent_margins(self):
        canvas = QImage(560, 380, QImage.Format.Format_ARGB32_Premultiplied)
        for pose in READY + TROT + BOUND + DEPTH:
            with self.subTest(sheet=pose.sheet, cell=pose.source):
                canvas.fill(0)
                with QPainter(canvas) as painter:
                    painter.translate(280, 340)
                    self.assertTrue(pose.draw(painter))
                self.assertGreater(canvas.pixelColor(280, 230).alpha(), 200)
                self.assertLess(canvas.pixelColor(280, 340 - int(pose.floor * pose.scale) + 2).alpha(), 30)


class CatPlayTests(unittest.TestCase):
    def start_pounce(self, y):
        play = start_play()
        play.point(QPointF(WIDTH / 2, y))
        for _ in range(120):
            play.advance(1 / 60)
            if play.pounce:
                return play
        self.fail("The cat never pounced")

    def test_high_middle_and_low_targets_change_pose_and_lift(self):
        jumps = [self.start_pounce(y).pounce for y in (100, 300, 500)]
        self.assertEqual(len({jump.clip for jump in jumps}), 3)
        self.assertGreater(jumps[0].lift, jumps[1].lift)
        self.assertGreater(jumps[1].lift, jumps[2].lift)

    def test_low_forward_pounce_clears_ground_and_lands_at_contact(self):
        jump = Pounce.aim(300, 460, WIDTH, QPointF(470, 425))
        self.assertEqual(jump.altitude, 0)
        jump.age = CONTACT / 2
        self.assertGreater(jump.altitude, 0)
        jump.age = CONTACT
        self.assertEqual(jump.altitude, jump.lift)

    def test_stationary_feather_is_catchable_once_even_between_poses(self):
        for y in range(0, HEIGHT + 1, 10):
            with self.subTest(y=y):
                play = start_play()
                play.point(QPointF(WIDTH / 2, y))
                advance(play, 4)
                self.assertEqual(play.score, 1)

    def test_small_jitter_does_not_rearm_but_moving_away_does(self):
        play = start_play()
        play.point(QPointF(400, 300))
        advance(play, 3)
        play.point(QPointF(405, 301))
        advance(play, 3)
        self.assertEqual(play.score, 1)
        play.point(QPointF(750, 300))
        advance(play, 3)
        self.assertEqual(play.score, 2)

    def test_click_lifts_the_feather_and_invites_another_catch(self):
        play = start_play()
        grip = QPointF(450, 300)
        play.point(grip)
        advance(play, 3)
        resting_y = play.lure.y()
        play.point(grip, flick=True)
        advance(play, .15)
        self.assertLess(play.lure.y(), resting_y)
        advance(play, 3)
        self.assertEqual(play.score, 2)

    def test_leaving_mid_jump_prevents_a_catch_until_reentry(self):
        play = self.start_pounce(150)
        play.leave()
        advance(play, 3)
        self.assertIsNone(play.pounce)
        self.assertEqual(play.score, 0)
        play.point(QPointF(450, 150))
        advance(play, 3)
        self.assertEqual(play.score, 1)

    def test_quick_dodge_misses_first_jump_then_cat_chases(self):
        play = self.start_pounce(300)
        jump = play.pounce
        play.point(QPointF(WIDTH, 300))
        advance(play, 3)
        self.assertFalse(jump.caught)
        self.assertGreater(play.cat_x, WIDTH / 2)
        self.assertEqual(play.score, 1)

    def test_corners_keep_the_feather_in_reach(self):
        for x in (0, WIDTH):
            for y in (0, HEIGHT):
                with self.subTest(x=x, y=y):
                    play = start_play()
                    play.point(QPointF(x, y))
                    advance(play, 3)
                    self.assertTrue(0 < play.lure.x() < WIDTH)
                    self.assertTrue(0 < play.lure.y() < HEIGHT)
                    self.assertEqual(play.score, 1)

    def test_chases_across_wide_desktop_and_back_down_without_a_screen_high_jump(self):
        play = CatPlay(2560, 1440, QPointF(2300, 1300))
        self.assertEqual((play.cat_x, play.floor), (2300, 1300))
        for score, target in enumerate((QPointF(120, 60), QPointF(2500, 1430)), 1):
            play.point(target)
            for _ in range(360):
                play.advance(1 / 60)
                if play.pounce:
                    self.assertLess(play.pounce.lift, 160)
            self.assertEqual(play.score, score)
            self.assertLess(abs(play.cat_x - target.x()), 180)
            self.assertLess(abs(play.floor - target.y()), 400)
