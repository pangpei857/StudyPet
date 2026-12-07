from dataclasses import replace
import unittest

import numpy as np

from study_pet.face_tracking import PrimaryFaceTracker
from study_pet.perception import Box, FaceFeatures, Observation, ReminderPolicy, VisionSettings
from study_pet.person_tracking import PrimaryPersonTracker, scope_interaction
from study_pet.vision_behavior import BehaviorTracker


OWNER = Box(.10, .10, .45, .95)
PEER = Box(.54, .02, .98, .99)
FACE = Box(.18, .13, .36, .37)
OTHER_FACE = Box(.66, .07, .86, .35)
BLUE, RED = (180, 70, 40), (30, 45, 200)


def frame(*people):
    image = np.full((200, 200, 3), 120, np.uint8)
    for box, colour in people:
        image[round(box.y1*200):round(box.y2*200), round(box.x1*200):round(box.x2*200)] = colour
    return image


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.body = PrimaryPersonTracker()
        self.face = PrimaryFaceTracker()

    def observe(self, t, people, faces=(), hands=(), phones=()):
        persons = tuple(box for box, _ in people)
        state, index = self.body.update(frame(*people), persons, t)
        features = tuple(FaceFeatures(box, (('browDownLeft', value), ('browDownRight', value)))
                         for box, value in faces)
        observation = Observation(t, faces=tuple(box for box, _ in faces), face_features=features,
                                  persons=persons, person_state=state, person_fresh=True,
                                  primary_id=1 if self.body.box is not None else None, primary_person=index,
                                  hands=hands, phones=phones, phone_timestamp=t)
        return scope_interaction(self.face.update(observation))

    def test_first_body_can_face_away_and_passerby_is_never_the_primary_face(self):
        self.assertEqual(self.observe(0., [(OWNER, BLUE)]).primary_body, OWNER)
        people = [(PEER, RED), (OWNER, BLUE)]
        for t in (.3, .6, .9):
            o = self.observe(t, people, [(OTHER_FACE, .95)])
            self.assertEqual(o.primary_body, OWNER)
            self.assertFalse(o.has_primary)
        for t in (1.2, 1.5, 1.8):
            o = self.observe(t, people, [(OTHER_FACE, .95), (FACE, .05)])
        self.assertEqual((o.primary_person, o.primary_face, o.brow_score), (1, 1, .05))

    def test_unattributed_start_and_independent_new_capture(self):
        both = [(PEER, RED), (OWNER, BLUE)]
        self.assertIsNone(self.observe(0., both).primary_id)
        self.assertEqual(self.observe(.3, [(OWNER, BLUE)]).primary_body, OWNER)
        other = PrimaryPersonTracker()
        self.assertEqual(other.update(frame((PEER, RED)), (PEER,), .3), ('tracked', 0))

    def test_first_entrant_moves_in_from_the_edge(self):
        entering = [Box(0., .1, .12, .95), Box(.01, .1, .34, .95), OWNER]
        for i, box in enumerate(entering):
            o = self.observe(i*.3, [(box, BLUE)])
            self.assertEqual((o.primary_body, o.primary_id), (box, 1))

    def test_passerby_in_same_seat_gap_and_confirmed_return(self):
        self.observe(0., [(OWNER, BLUE)])
        self.observe(.3, [(OWNER, BLUE), (PEER, RED)])
        self.assertIsNone(self.observe(.6, [(PEER, RED)]).primary_body)
        for t in (.9, 1.2, 2.5, 5.):
            o = self.observe(t, [(OWNER, RED)], [(FACE, .99)])
            self.assertIsNone(o.primary_body)
            self.assertFalse(o.has_primary)
            self.assertEqual(o.primary_id, 1)
        self.assertIsNone(self.observe(5.3, [(OWNER, BLUE)]).primary_body)
        self.assertEqual(self.observe(5.6, [(OWNER, BLUE)]).primary_body, OWNER)

    def test_overlap_holds_lock_until_people_separate(self):
        self.observe(0., [(OWNER, BLUE)])
        self.observe(.3, [(PEER, RED), (OWNER, BLUE)])
        crossing = Box(.17, .10, .53, .95)
        o = self.observe(.6, [(OWNER, BLUE), (crossing, RED)])
        self.assertEqual(o.person_state, 'ambiguous')
        self.assertIsNone(o.primary_body)
        for t in (.9, 1.2, 1.5):
            o = self.observe(t, [(PEER, RED), (OWNER, BLUE)])
        self.assertEqual((o.primary_person, o.primary_id), (1, 1))

    def test_delayed_body_results_allow_current_face_but_expire_pose_and_phone(self):
        for t in (1., 1.2, 1.4):
            o = self.observe(t, [(OWNER, BLUE)], [(FACE, .05)])
        self.assertTrue(o.has_primary)
        delayed = replace(o, asynchronous=True, torso_verified=True, phone_timestamp=.3,
                          body_points=((.2, .5, .9),), phones=(Box(.2,.5,.3,.7),))
        current = scope_interaction(delayed.freshened(1.45))
        self.assertTrue(current.has_primary)
        self.assertFalse(current.person_fresh)
        self.assertEqual((current.phones, current.body_points), ((), ()))
        self.assertIsNone(current.freshened(2.3).primary_body)
        hidden = scope_interaction(replace(delayed.freshened(1.45), primary_face=None))
        self.assertIsNone(hidden.primary_body)

    def test_similarly_dressed_foreground_crossing_pauses_then_recovers_without_deadlock(self):
        self.observe(0., [(OWNER, BLUE)])
        self.observe(.3, [(OWNER, BLUE), (PEER, BLUE)])
        crossing = Box(.16, .10, .51, .95)
        self.assertIsNone(self.observe(.6, [(OWNER, BLUE), (crossing, BLUE)]).primary_body)
        # First frame back holds pending confirmation, then recovers instead of deadlocking forever.
        self.assertIsNone(self.observe(.9, [(OWNER, BLUE)]).primary_body)
        self.assertEqual(self.observe(1.2, [(OWNER, BLUE)]).primary_body, OWNER)

    def test_background_passerby_behind_primary_never_pauses_tracking_or_face_or_hands(self):
        desk_owner = Box(.20, .15, .75, .98)
        desk_face = Box(.36, .22, .56, .48)
        own_phone = Box(.34, .58, .45, .74)
        own_hand = ((.39, .65),) * 8
        # Warm up lock & face
        for t in (0., .15, .30):
            o = self.observe(t, [(desk_owner, BLUE)], [(desk_face, .08)], (own_hand,), (own_phone,))
        self.assertEqual(o.primary_body, desk_owner)
        self.assertTrue(o.has_primary)
        self.assertTrue(o.phone_near_hand)

        # Passerby walks directly behind owner wearing the EXACT same shirt colour!
        passer_positions = [
            (Box(.05, .06, .25, .66), Box(.10, .10, .18, .21)),
            (Box(.28, .06, .50, .66), Box(.34, .10, .42, .21)),
            (Box(.42, .06, .64, .66), Box(.48, .10, .56, .21)),
            (Box(.76, .06, .95, .66), Box(.82, .10, .90, .21)),
        ]
        for idx, (passer_body, passer_face) in enumerate(passer_positions, start=1):
            t = .30 + idx * .25
            o = self.observe(
                t,
                [(passer_body, BLUE), (desk_owner, BLUE)],
                [(passer_face, .99), (desk_face, .08)],
                (own_hand,),
                (own_phone,),
            )
            self.assertEqual(o.primary_body, desk_owner)
            self.assertTrue(o.has_primary)
            self.assertEqual(o.primary_face, 1)
            self.assertAlmostEqual(o.brow_score, .08)
            self.assertTrue(o.phone_near_hand)
        # After passerby leaves, tracking remains seamlessly locked.
        after = self.observe(1.60, [(desk_owner, BLUE)], [(desk_face, .08)], (own_hand,), (own_phone,))
        self.assertEqual(after.primary_body, desk_owner)
        self.assertTrue(after.has_primary)

    def test_startup_locks_immediately_onto_dominant_foreground_user_with_background_coworker(self):
        desk_owner = Box(.20, .15, .75, .98)  # area ~0.46
        bg_coworker = Box(.02, .08, .22, .62)  # area ~0.11
        o = self.observe(0., [(bg_coworker, RED), (desk_owner, BLUE)])
        self.assertEqual(o.primary_body, desk_owner)
        self.assertEqual(o.primary_person, 1)
        self.assertEqual(o.primary_id, 1)

    def test_auto_exposure_brightness_shift_and_partial_chest_occlusion_keep_lock(self):
        shirt = (45, 55, 65)
        brighter_shirt = (90, 100, 110)
        self.assertEqual(self.observe(0., [(OWNER, shirt)]).primary_body, OWNER)
        # Simulate +45 auto-exposure lift and a hand covering the upper chest band.
        img = frame((OWNER, brighter_shirt))
        img[round((OWNER.y1 + .40 * (OWNER.y2 - OWNER.y1)) * 200):round((OWNER.y1 + .60 * (OWNER.y2 - OWNER.y1)) * 200),
            round(OWNER.x1 * 200):round(OWNER.x2 * 200)] = (140, 170, 210)
        state, idx = self.body.update(img, (OWNER,), .3)
        self.assertEqual((state, idx), ('tracked', 0))
        # Genuinely different bright red shirt after a gap is still rejected.
        self.assertEqual(self.body.update(frame((OWNER, RED)), (OWNER,), 3.0), ('ambiguous', None))

    def test_fast_head_movement_and_lowered_closeup_face_stay_tracked(self):
        desk_owner = Box(.15, .10, .85, 1.0)
        face1 = Box(.36, .22, .54, .44)
        face2 = Box(.56, .58, .74, .82)  # Large jump + lower y (~0.70, 67%..73% down)
        for t in (0., .15, .30):
            o = self.observe(t, [(desk_owner, BLUE)], [(face1, .05)])
        self.assertTrue(o.has_primary)
        moved = self.observe(.45, [(desk_owner, BLUE)], [(face2, .12)])
        self.assertTrue(moved.has_primary)
        self.assertEqual(moved.primary_face, 0)
        self.assertAlmostEqual(moved.brow_score, .12)

    def test_distant_face_without_body_box_does_not_wipe_primary_hands_and_phone(self):
        own_phone = Box(.23, .53, .32, .66)
        own_hand = ((.27, .60),) * 8
        for t in (0., .15, .30):
            o = self.observe(t, [(OWNER, BLUE)], [(FACE, .05)], (own_hand,), (own_phone,))
        self.assertTrue(o.has_primary)
        self.assertTrue(o.phone_near_hand)
        # Colleague's face peeks over cubicle outside OWNER while YOLO hasn't detected their body.
        o = self.observe(.45, [(OWNER, BLUE)], [(FACE, .05), (OTHER_FACE, .95)], (own_hand,), (own_phone,))
        self.assertTrue(o.has_primary)
        self.assertEqual(o.primary_face, 0)
        self.assertTrue(o.phone_near_hand)

    def test_secondary_phone_and_expression_do_not_trigger_reminders_or_mask_absence(self):
        settings = VisionSettings(phone_seconds=3, care_seconds=2, presence_seconds=5)
        policy = ReminderPolicy(settings)
        presence = BehaviorTracker(settings)
        own = (OWNER, BLUE)
        passer = (PEER, RED)
        peer_phone = Box(.66, .55, .77, .7)
        own_phone = Box(.23, .53, .32, .66)
        peer_hand = ((.7, .6),) * 8
        own_hand = ((.27, .6),) * 8
        for i in range(25):
            others = i >= 3
            o = self.observe(i*.3, [passer, own] if others else [own],
                             [(OTHER_FACE, .99), (FACE, .05)] if others else [(FACE, .05)],
                             (peer_hand,) if others else (), (peer_phone,) if others else ())
            presence.update(o)
            self.assertIsNone(policy.update(o, focus_active=True))
            self.assertEqual(presence.state, 'present')
            if others:
                self.assertTrue(o.has_primary)
                self.assertFalse(o.phone_near_hand)
        o = self.observe(7.5, [own, passer], [(FACE, .05), (OTHER_FACE, .99)],
                         (peer_hand, own_hand), (peer_phone, own_phone))
        self.assertEqual((o.phones, o.hands), ((own_phone,), (own_hand,)))
        self.assertTrue(o.phone_near_hand)
        for i in range(26, 48):
            o = self.observe(i*.3, [passer], [(OTHER_FACE, .99)], (peer_hand,), (peer_phone,))
            self.assertFalse(o.has_primary)
            self.assertFalse(o.phone_near_hand)
            presence.update(o)
        self.assertEqual(presence.state, 'away')
        self.assertIsNone(replace(o, person_fresh=False).primary_body)
