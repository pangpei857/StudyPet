"""Interaction regressions for hit areas, click-vs-drag and persistent view settings."""
from pathlib import Path
import tempfile
import unittest
import time
from unittest.mock import patch
from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt
from PySide6.QtGui import QImage, QMouseEvent, QPainter, QWheelEvent
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QSystemTrayIcon
from study_pet.cat_animation import animations, draw_cat, draw_peek, idle_returns, peek_sprites, portrait
from study_pet.pikachu import ACTION_LABELS, ART_WIDTH, ART_HEIGHT
from study_pet.gaze import EYE_MID_X, EYE_MID_Y, gaze_direction
from study_pet.storage import Store
from study_pet.ui import Companion, STYLE

APP=QApplication.instance() or QApplication([])
APP.setQuitOnLastWindowClosed(False);APP.setStyleSheet(STYLE)


class PetInteractions(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix="cat-pet-test-")
        self.c=Companion(Store(Path(self.temp.name)),tray_enabled=False)
        self.c.panel.hide();APP.processEvents()

    def tearDown(self):
        c=self.c
        for timer in (c.timer,c.pet.canvas._animation,c.pet.canvas._click_timer,c.pet._bubble_timer,c.pet._mood_timer,c.pet._screen_timer,c.pet._dock_hide_timer,c.pet._dock_hover_timer):timer.stop()
        c.pet._stop_dock_motion()
        c.pet.hide();c.panel.hide();c.pet.deleteLater();c.panel.deleteLater()
        APP.sendPostedEvents(None,QEvent.Type.DeferredDelete)
        APP.processEvents();self.temp.cleanup()

    def point(self,x,y):
        view=self.c.pet.canvas.reference_bounds()
        return QPoint(round(view.x()+x/ART_WIDTH*view.width()),round(view.y()+y/ART_HEIGHT*view.height()))

    def click_canvas(self,point):
        canvas=self.c.pet.canvas
        local=QPointF(point);global_point=QPointF(canvas.mapToGlobal(point))
        for kind,buttons in ((QMouseEvent.Type.MouseButtonPress,Qt.MouseButton.LeftButton),
                             (QMouseEvent.Type.MouseButtonRelease,Qt.MouseButton.NoButton)):
            event=QMouseEvent(kind,local,global_point,Qt.MouseButton.LeftButton,buttons,Qt.KeyboardModifier.NoModifier)
            APP.sendEvent(canvas,event)

    def test_different_body_parts_and_scaled_hits(self):
        for scale in (70,125):
            self.c.pet.set_scale(scale);APP.processEvents()
            for x,y,mood in ((138,100,"pet"),(142,233,"poke"),(230,224,"tail")):
                image=portrait()
                view=animations()['idle'].reference_rect(QRectF(image.rect()))
                self.assertGreater(image.pixelColor(round(view.x()+x/ART_WIDTH*view.width()),
                                                    round(view.y()+y/ART_HEIGHT*view.height())).alpha(),200)
                self.click_canvas(self.point(x,y))
                QTest.qWait(APP.doubleClickInterval()+65)
                self.assertEqual(self.c.pet.canvas.mood,mood,(scale,x,y,self.c.pet.canvas._touch_region,self.c.pet.canvas.size()))
                self.assertTrue(self.c.pet.bubble.isVisible())

    def test_drag_does_not_trigger_touch(self):
        pet=self.c.pet;canvas=pet.canvas;before=pet.pos()
        local=QPointF(self.point(140,210));global_point=QPointF(canvas.mapToGlobal(local.toPoint()))
        press=QMouseEvent(QMouseEvent.Type.MouseButtonPress,local,global_point,Qt.MouseButton.LeftButton,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier)
        APP.sendEvent(canvas,press)
        move=QMouseEvent(QMouseEvent.Type.MouseMove,local+QPointF(-60,-30),global_point+QPointF(-60,-30),Qt.MouseButton.NoButton,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier)
        APP.sendEvent(canvas,move)
        release=QMouseEvent(QMouseEvent.Type.MouseButtonRelease,local,global_point+QPointF(-60,-30),Qt.MouseButton.LeftButton,Qt.MouseButton.NoButton,Qt.KeyboardModifier.NoModifier)
        APP.sendEvent(canvas,release);QTest.qWait(APP.doubleClickInterval()+60)
        self.assertNotEqual(before,pet.pos())
        self.assertEqual(canvas.mood,"idle")
        self.assertEqual(self.c.store.get("position"),[pet.x(),pet.y()])

    def test_startup_is_pet_only_and_panel_settings_open_same_menu(self):
        self.assertTrue(self.c.pet.isVisible())
        self.assertFalse(self.c.panel.isVisible())
        self.assertIs(self.c.panel.pet_settings.menu(),self.c.tray_menu)

    def test_hide_cancels_pending_touch_and_passive_feedback_stays_hidden(self):
        canvas=self.c.pet.canvas
        self.click_canvas(self.point(138,100))
        self.assertTrue(canvas._click_timer.isActive())
        self.c.pet.hide()
        QTest.qWait(APP.doubleClickInterval()+70)
        self.c.feedback('提醒内容','remind',notify=True)
        self.assertFalse(self.c.pet.isVisible())
        self.assertFalse(canvas._click_timer.isActive())
        self.assertFalse(canvas._animation.isActive())
        self.assertIsNone(canvas._origin)
        self.c.perform_action('care')
        self.assertTrue(self.c.pet.isVisible())
        self.assertEqual(canvas.mood,'care')

    def test_position_lock_still_allows_clicks_and_zoom(self):
        self.c.toggle_locked(True)
        canvas=self.c.pet.canvas;pet=self.c.pet;before=pet.pos()
        local=QPointF(self.point(140,210));global_point=QPointF(canvas.mapToGlobal(local.toPoint()))
        for kind,point,buttons in ((QMouseEvent.Type.MouseButtonPress,global_point,Qt.MouseButton.LeftButton),
                                  (QMouseEvent.Type.MouseMove,global_point+QPointF(-80,-40),Qt.MouseButton.LeftButton),
                                  (QMouseEvent.Type.MouseButtonRelease,global_point+QPointF(-80,-40),Qt.MouseButton.NoButton)):
            button=Qt.MouseButton.NoButton if kind==QMouseEvent.Type.MouseMove else Qt.MouseButton.LeftButton
            APP.sendEvent(canvas,QMouseEvent(kind,local,point,button,buttons,Qt.KeyboardModifier.NoModifier))
        QTest.qWait(APP.doubleClickInterval()+60)
        self.assertEqual(before,pet.pos())
        self.assertEqual(canvas.mood,'idle')
        self.click_canvas(self.point(138,100));QTest.qWait(APP.doubleClickInterval()+60)
        self.assertEqual(canvas.mood,'pet')
        pet.set_scale(110)
        self.assertEqual(pet.scale_percent,110)
        self.assertTrue(self.c.store.get('locked'))

    def test_long_bubble_keeps_character_anchor_and_text_clear_of_close(self):
        pet=self.c.pet
        text='这是一段较长的陪伴提示，需要在小尺寸下完整折行，避免被关闭按钮遮挡。'*12
        for scale in (70,100,160):
            pet.set_scale(scale);before=pet.foot_anchor()
            pet.say(text,'care');APP.processEvents()
            self.assertAlmostEqual(before.x(),pet.foot_anchor().x(),delta=1)
            self.assertAlmostEqual(before.y(),pet.foot_anchor().y(),delta=1)
            self.assertLessEqual(len(pet.bubble.label.text().splitlines()),6)
            self.assertTrue(pet.bubble.label.text().endswith('…'))
            self.assertEqual(pet.bubble.label.toolTip(),text)
            self.assertFalse(pet.bubble.label.geometry().intersects(pet.bubble.close_button.geometry()))
            self.assertGreaterEqual(pet.bubble.label.height(),pet.bubble.label.fontMetrics().lineSpacing()*len(pet.bubble.label.text().splitlines()))
            pet.dismiss_bubble()

    def test_bubble_hover_pauses_timeout_and_bubble_setting_keeps_action(self):
        pet=self.c.pet;pet.say('等你读完再收起','care')
        APP.sendEvent(pet.bubble,QEvent(QEvent.Type.Enter))
        self.assertFalse(pet._bubble_timer.isActive())
        APP.sendEvent(pet.bubble,QEvent(QEvent.Type.Leave))
        self.assertTrue(pet._bubble_timer.isActive())
        self.c.toggle_bubbles(False);self.c.perform_action('encourage')
        self.assertFalse(pet.bubble.isVisible())
        self.assertEqual(pet.canvas.mood,'encourage')
        self.assertFalse(self.c.store.get('bubbles'))

    def test_short_bubble_shrinks_and_centers_text(self):
        pet=self.c.pet;pet.set_scale(70)
        pet.say('呼噜……好舒服。','care');APP.processEvents()
        short_width=pet.bubble.width()
        self.assertLess(short_width,round(294*.7))
        self.assertFalse(pet.bubble.close_button.isVisible())
        body_center=(pet.bubble.height()-17)/2
        self.assertAlmostEqual(pet.bubble.label.geometry().center().y(),body_center,delta=5)
        pet.say('你昨天说感冒了，今天感觉好一些了吗？需要先休息一会儿吗？','care')
        self.assertGreater(pet.bubble.width(),short_width)

    def test_expired_long_bubble_compacts_without_moving_character(self):
        pet=self.c.pet;pet.dismiss_bubble();compact_height=pet.height()
        pet.say('这是一段需要多行显示的陪伴提示。'*30,'care')
        self.assertGreater(pet.height(),compact_height)
        anchor=pet.foot_anchor()
        QTest.mouseMove(pet.canvas,self.point(140,233))
        APP.processEvents()
        timeout=QSignalSpy(pet._bubble_timer.timeout)
        pet.bubble.hovering=False;pet._bubble_timer.start(15)
        self.assertTrue(timeout.wait(1000))
        self.assertFalse(pet.bubble.isVisible())
        self.assertEqual(pet.height(),compact_height)
        self.assertEqual(pet.bubble.raw_text,'')
        self.assertAlmostEqual(anchor.x(),pet.foot_anchor().x(),delta=1)
        self.assertAlmostEqual(anchor.y(),pet.foot_anchor().y(),delta=1)

    def test_topmost_change_preserves_character_anchor(self):
        pet=self.c.pet;pet.say('长一点的提示文字，切换置顶时应保持脚下的位置。'*5,'care')
        before=pet.foot_anchor()
        self.c.toggle_topmost(False);APP.processEvents()
        self.assertAlmostEqual(before.x(),pet.foot_anchor().x(),delta=1)
        self.assertAlmostEqual(before.y(),pet.foot_anchor().y(),delta=1)
        self.assertTrue(pet.isVisible())

    def test_recovery_and_screen_repair_do_not_reset_task(self):
        self.c.session.start(1,'原来的任务')
        self.c.pet.move(-100000,-100000)
        self.c.pet.schedule_screen_repair();QTest.qWait(200)
        self.assertTrue(self.c.pet.screen().availableGeometry().contains(self.c.pet.geometry()))
        self.c.pet.hide();self.c.recover_pet()
        self.assertTrue(self.c.pet.isVisible())
        self.assertEqual(self.c.session.task,'原来的任务')
        self.assertEqual(self.c.session.status.value,'running')
        anchor=self.c.store.get('anchor')
        self.assertEqual(anchor,[self.c.pet.foot_anchor().x(),self.c.pet.foot_anchor().y()])

    def test_single_tray_click_restores_only_pet(self):
        self.c.pet.hide();self.c.panel.hide()
        self.c.tray_activated(QSystemTrayIcon.ActivationReason.Trigger)
        self.assertTrue(self.c.pet.isVisible());self.assertFalse(self.c.panel.isVisible())
        self.c.tray_activated(QSystemTrayIcon.ActivationReason.DoubleClick)
        self.assertTrue(self.c.panel.isVisible())

    def test_wheel_zoom_limits_and_settings(self):
        pet=self.c.pet;canvas=pet.canvas;local=QPointF(self.point(140,210))
        wheel=QWheelEvent(local,QPointF(canvas.mapToGlobal(local.toPoint())),QPoint(),QPoint(0,120),
                          Qt.MouseButton.NoButton,Qt.KeyboardModifier.NoModifier,Qt.ScrollPhase.NoScrollPhase,False)
        APP.sendEvent(canvas,wheel)
        self.assertEqual(pet.scale_percent,110)
        self.assertEqual(self.c.store.get("scale"),110)
        pet.set_scale(999);self.assertLessEqual(pet.scale_percent,160)
        pet.set_scale(-10);self.assertEqual(pet.scale_percent,70)
        self.assertTrue(pet.screen().availableGeometry().contains(pet.geometry()))

    def test_double_click_has_no_delayed_single_click(self):
        pet=self.c.pet
        QTest.mouseDClick(pet.canvas,Qt.MouseButton.LeftButton,pos=self.point(140,110))
        QTest.qWait(APP.doubleClickInterval()+65)
        self.assertTrue(self.c.panel.isVisible())
        self.assertEqual(pet.canvas.mood,"idle")

    def test_cursor_below_widget_updates_gaze_at_each_scale(self):
        canvas=self.c.pet.canvas
        for scale in (70,100,150):
            self.c.pet.set_scale(scale);APP.processEvents()
            canvas.gaze=(0.,0.)
            below=QPoint(self.point(EYE_MID_X,EYE_MID_Y).x(),canvas.height()*2)
            with patch("study_pet.pikachu.QCursor.pos",return_value=canvas.mapToGlobal(below)):
                canvas._last_frame=time.monotonic()-.2
                canvas.advance()
            self.assertGreater(canvas.gaze[1],.6)
            self.assertLess(abs(canvas.gaze[0]),.02)

    def test_visible_pupils_move_up_and_down(self):
        animation=animations()['idle']
        index=next(i for i,eyes in enumerate(animation.eyes) if eyes)
        cx,cy=map(round,animation.eyes[index][0])
        centers=[]
        for y in (-600,600):
            image=QImage(animation.width,animation.height,QImage.Format.Format_ARGB32)
            image.fill(Qt.GlobalColor.transparent)
            painter=QPainter(image)
            draw_cat(painter,QRectF(image.rect()),(index+.1)/animation.fps,"idle",gaze_direction(EYE_MID_X,y))
            painter.end()
            pupil=[(row,256-image.pixelColor(col,row).value()) for row in range(cy-4,cy+5)
                   for col in range(cx-4,cx+5)]
            centers.append(sum(row*darkness for row,darkness in pupil)/sum(darkness for _,darkness in pupil))
        self.assertGreater(centers[1]-centers[0],.05)

    def test_cat_renders_on_a_transparent_canvas(self):
        idle=animations()['idle']
        image=QImage(idle.width,idle.height,QImage.Format.Format_ARGB32);image.fill(Qt.GlobalColor.transparent)
        view=idle.reference_rect(QRectF(image.rect()))
        p=QPainter(image);draw_cat(p,QRectF(image.rect()),0.,'idle');p.end()
        for x,y in ((0,0),(25,135),(240,140),(20,280)):
            x,y=round(view.x()+x/ART_WIDTH*view.width()),round(view.y()+y/ART_HEIGHT*view.height())
            self.assertEqual(image.pixelColor(x,y).alpha(),0,(x,y))
        left=round(view.x()+115/ART_WIDTH*view.width())
        top=round(view.y()+235/ART_HEIGHT*view.height())
        self.assertEqual(image.pixelColor(left,top).alpha(),255)

    def test_expanded_action_canvas_preserves_the_idle_display_scale(self):
        canvas=self.c.pet.canvas
        for scale in (70,100,160):
            self.c.pet.set_scale(scale)
            factor=self.c.pet.scale_percent/100
            view=canvas.reference_bounds()
            self.assertAlmostEqual(view.width(),260*factor,delta=1)
            self.assertAlmostEqual(view.height(),278*factor,delta=1)
            self.assertGreater(view.x(),0)
            self.assertGreater(view.y(),0)

    def test_menu_plays_all_eleven_distinct_actions_and_returns_to_idle(self):
        frames=set()
        menu=next(action.menu() for action in self.c.tray_menu.actions() if action.text()=="互动动作")
        wand, separator, *motions = menu.actions()
        self.assertIs(wand, self.c.play_action)
        self.assertEqual(wand.text(), "逗猫棒")
        self.assertTrue(separator.isSeparator())
        self.assertEqual([action.text() for action in motions],list(ACTION_LABELS.values()))
        for key,action in zip(ACTION_LABELS,motions):
            action.trigger();APP.processEvents()
            self.assertEqual(self.c.pet.canvas.mood,key)
            frame=self.c.pet.canvas.grab().toImage()
            frames.add(bytes(frame.constBits()))
        self.assertEqual(len(frames),11)
        self.c.pet.canvas.set_action("care",15);QTest.qWait(80)
        self.assertEqual(self.c.pet.canvas.mood,"idle")

    def test_wand_button_and_escape_preserve_focus_lock_and_position(self):
        c, pet = self.c, self.c.pet
        c.timer.stop()
        c.toggle_locked(True)
        c.begin()
        pet.dismiss_bubble()
        for scale in (70, 100, 160):
            pet.set_scale(scale)
            buttons = [b.geometry() for b in (pet.chat_badge, pet.todo_badge, pet.play_badge, pet.badge)]
            self.assertTrue(all(pet.dock_bg.geometry().contains(b) for b in buttons))
            self.assertTrue(all(a.right() < b.left() for a, b in zip(buttons, buttons[1:])))
        anchor = pet.foot_anchor()
        round_id, deadline = c.session.round_id, c.session._deadline
        self.click_canvas(self.point(138, 100))
        QTest.mouseClick(pet.play_badge, Qt.MouseButton.LeftButton)
        overlay = pet.desktop_play
        self.assertTrue(pet.playing and overlay.timer.isActive())
        self.assertEqual(overlay.geometry(), pet.screen().availableGeometry())
        self.assertEqual(pet.windowOpacity(), 0.)
        self.assertTrue(overlay.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground))
        overlay.play.leave()
        self.assertEqual(overlay.grab().toImage().pixelColor(1, 1).alpha(), 1)
        idle = animations()['idle']
        original = pet.canvas.mapToGlobal(QPointF(pet.canvas.width() * 300 / idle.width,
                                                  pet.canvas.height() * idle.floor / idle.height))
        start = overlay.mapToGlobal(QPointF(overlay.play.cat_x, overlay.play.floor) * overlay.factor)
        self.assertLess((start - original).manhattanLength(), 1)
        self.assertFalse(pet.canvas.isVisible() or pet.canvas._click_timer.isActive())
        self.assertTrue(c.care_timing().occupied)
        self.assertEqual(overlay.cursor().shape(), Qt.CursorShape.BlankCursor)
        pos = QPoint(120, 180)
        APP.processEvents()
        QTest.mouseMove(overlay.windowHandle(), pos)
        self.assertEqual(overlay.play.grip, QPointF(pos) / overlay.factor)
        QTest.mouseClick(overlay, Qt.MouseButton.LeftButton, pos=pos)
        self.assertGreater(overlay.play.flick, 0)
        QTest.keyClick(overlay, Qt.Key.Key_Escape)
        self.assertFalse(pet.playing or overlay.timer.isActive())
        self.assertEqual(pet.windowOpacity(), 1.)
        self.assertTrue(pet.canvas.isVisible() and pet.canvas._animation.isActive())
        self.assertEqual(pet.canvas.cursor().shape(), Qt.CursorShape.PointingHandCursor)
        self.assertEqual(pet.foot_anchor(), anchor)
        self.assertEqual((c.session.round_id, c.session._deadline), (round_id, deadline))

    def test_desktop_wand_dock_menu_and_shutdown(self):
        c, pet = self.c, self.c.pet
        pet.dismiss_bubble()
        pet.dock_to_edge('right', hide=True, animate=False)
        self.assertFalse(pet.play_badge.isVisible())
        c.play_action.trigger()
        overlay = pet.desktop_play
        c.sync_menu()
        self.assertEqual(c.play_action.text(), '收起逗猫棒')
        c.play_action.trigger()
        self.assertFalse(overlay.timer.isActive())
        self.assertEqual(pet.canvas.peek_edge, 'right')
        pet.expand_dock(animate=False)
        pet.play_badge.click()
        pet._maybe_tuck_dock()
        self.assertFalse(pet._tuck_pending)
        launch = pet.play_badge.mapToGlobal(pet.play_badge.rect().center())
        QTest.mouseClick(overlay, Qt.MouseButton.LeftButton, pos=overlay.mapFromGlobal(launch))
        self.assertFalse(pet.playing)
        c.play_action.trigger()
        QTest.mouseClick(overlay, Qt.MouseButton.RightButton)
        self.assertFalse(pet.playing)
        c.play_action.trigger()
        pet.hide()
        self.assertFalse(pet.playing or overlay.timer.isActive())
        pet.show()
        self.assertTrue(pet.canvas.isVisible())

    def test_switching_windows_or_displays_releases_desktop_and_restores_bubble(self):
        c, pet = self.c, self.c.pet
        pet.say('日程到啦', 'remind', reminder=('r1', 'schedule_due'))
        pet.play_badge.click()
        APP.processEvents()
        self.assertFalse(pet._bubble_timer.isActive())
        finished = QSignalSpy(pet.desktop_play.finished)
        c.panel.show()
        c.panel.activateWindow()
        QTest.qWait(50)
        self.assertFalse(pet.playing)
        self.assertEqual(finished.count(), 1)
        self.assertEqual(pet.bubble.reminder_id, 'r1')
        self.assertTrue(pet._bubble_timer.isActive())
        pet.play_badge.click()
        pet.schedule_screen_repair()
        self.assertFalse(pet.playing)
        self.assertEqual(finished.count(), 2)

    def test_timer_finishes_during_play_and_returns_to_pet(self):
        c = self.c
        c.timer.stop()
        c.begin('break')
        c.pet.play_badge.click()
        self.assertTrue(c.pet.playing)
        c.session._deadline = c.session.clock() - 1
        c.on_tick()
        self.assertFalse(c.pet.playing)
        self.assertTrue(c.pet.canvas.isVisible() and c.pet.bubble.isVisible())
        self.assertIn("休息结束", c.pet.bubble.raw_text)

    def test_reminder_returns_from_play_to_interactive_bubble(self):
        pet = self.c.pet
        pet.play_badge.click()
        self.assertTrue(pet.playing)
        pet.say('日程到啦', 'remind', reminder=('r1', 'schedule_due'))
        self.assertFalse(pet.playing)
        self.assertTrue(pet.bubble.isVisible())
        self.assertEqual(pet.bubble.reminder_id, 'r1')

    def test_finished_head_rub_blends_into_matching_idle_pose(self):
        canvas=self.c.pet.canvas
        canvas.set_action("pet")
        canvas._mood_started-=animations()["pet"].milliseconds/1000
        canvas._action_until=time.monotonic()-.01
        canvas.advance()
        self.assertEqual(canvas.mood,"idle")
        transition, start=canvas._idle_return
        self.assertEqual(transition,idle_returns()["pet"])
        self.assertAlmostEqual(start+transition.duration-canvas._mood_started,
                               transition.idle_frame/animations()["idle"].fps)
        first_frame=canvas.grab().toImage()
        canvas._idle_return=(transition,start-.13)
        mid_frame=canvas.grab().toImage()
        self.assertNotEqual(bytes(first_frame.constBits()),bytes(mid_frame.constBits()))
        canvas.set_action("care")
        self.assertIsNone(canvas._idle_return)
        self.assertEqual(canvas.mood,"care")

    def test_shortened_action_does_not_jump_to_its_final_pose(self):
        canvas=self.c.pet.canvas
        canvas.set_action("pet",15)
        canvas._action_until=time.monotonic()-.01
        canvas.advance()
        self.assertEqual(canvas.mood,"idle")
        self.assertIsNone(canvas._idle_return)

    def test_ambient_actions_and_rest_are_driven_by_learning_state(self):
        pet=self.c.pet
        canvas=pet.canvas
        pet._mood_timer.stop()
        canvas.clear_action()
        canvas.hovering=False
        canvas._ambient_at=0.
        canvas.advance()
        self.assertEqual(canvas.mood,"stretch")
        self.c.begin("focus")
        self.assertEqual(canvas.mood,"encourage")
        pet._mood_timer.stop()
        canvas.clear_action()
        canvas._ambient_at=0.
        canvas.advance()
        self.assertEqual(canvas.mood,"idle")
        self.c.begin("break")
        self.assertEqual(canvas.mood,"rest")
        self.c.perform_action("care")
        canvas._action_until=time.monotonic()-.1
        canvas.advance()
        self.assertEqual(canvas.mood,"rest")

    def test_transparency_bubble_close_and_tray_menu_restore(self):
        pet=self.c.pet;self.c.sync_menu()
        self.assertTrue(pet.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground))
        image=pet.grab().toImage()
        self.assertEqual(image.pixelColor(0,0).alpha(),0)
        QTest.mouseClick(pet.bubble.close_button,Qt.MouseButton.LeftButton)
        self.assertFalse(pet.bubble.isVisible())
        self.c.visibility_action.trigger();self.assertFalse(pet.isVisible())
        self.c.sync_menu();self.assertEqual(self.c.visibility_action.text(),"显示桌宠")
        self.c.visibility_action.trigger();self.assertTrue(pet.isVisible())
        self.c.scale_actions[125].trigger();self.assertEqual(pet.scale_percent,125)
        self.c.top_action.setChecked(False);self.c.top_action.trigger()
        self.c.toggle_topmost(False)
        self.assertFalse(pet.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
        self.assertFalse(self.c.store.get("topmost"))

    def _wait_dock_idle(self,pet,timeout_ms=1500):
        deadline=time.monotonic()+timeout_ms/1000
        while time.monotonic()<deadline:
            APP.processEvents()
            if (not pet._tuck_pending
                    and pet._dock_anim.state()==pet._dock_anim.State.Stopped
                    and pet._peek_anim.state()==pet._peek_anim.State.Stopped
                    and not pet._dock_hover_timer.isActive()):
                return
            QTest.qWait(20)

    def test_edge_dock_half_hide_hover_bubble_and_restore(self):
        pet=self.c.pet;pet.dismiss_bubble();APP.processEvents()
        area=pet.screen().availableGeometry()
        expanded_w,expanded_h=pet.width(),pet.height()
        body=pet.cat_body_rect()

        # Drag visible cat body to the right outer edge -> two-beat tuck into compact right-edge peeking pose.
        pet.on_dragged(QPointF(area.right()+1-body.right()+10, area.top()+120))
        pet.finish_drag()
        self._wait_dock_idle(pet)
        self.assertEqual(pet.dock_edge,'right')
        self.assertTrue(pet._dock_hidden)
        self.assertEqual(pet.canvas.peek_edge,'right')
        self.assertGreater(pet.canvas._peek_amount,0.9)
        self.assertFalse(pet.dock_bg.isVisible())
        pw,ph=pet.peek_window_size('right')
        self.assertEqual((pet.width(),pet.height()),(pw,ph))
        self.assertEqual(pet.x()+pet.width(),area.right()+1)
        self.assertTrue(area.contains(pet.geometry()))
        self.assertEqual(self.c.store.get('dock_edge'),'right')
        saved_pos=self.c.store.get('position')
        self.assertLessEqual(saved_pos[0]+expanded_w,area.right()+1)

        # Peeking gaze tracks toward the cursor live while tucked.
        pet.canvas.gaze=(0.,0.)
        left_target=pet.canvas.mapToGlobal(QPoint(-260, pet.canvas.height()//2))
        with patch("study_pet.pikachu.QCursor.pos",return_value=left_target):
            pet.canvas._last_frame=time.monotonic()-.2
            pet.canvas.advance()
        self.assertLess(pet.canvas.gaze[0],-0.4)

        # Brief accidental fly-by (<90ms) does not bounce the peeking cat out.
        pet._dock_just_tucked_until=0.0
        APP.sendEvent(pet,QEvent(QEvent.Type.Enter))
        APP.sendEvent(pet,QEvent(QEvent.Type.Leave))
        QTest.qWait(140)
        self.assertTrue(pet._dock_hidden)
        self.assertEqual(pet.canvas.peek_edge,'right')

        # Intentional hover (>=90ms) expands smoothly back to full sitting cat and dock bar.
        APP.sendEvent(pet,QEvent(QEvent.Type.Enter))
        self._wait_dock_idle(pet)
        self.assertFalse(pet._dock_hidden)
        self.assertIsNone(pet.canvas.peek_edge)
        self.assertTrue(pet.dock_bg.isVisible())
        self.assertEqual((pet.width(),pet.height()),(expanded_w,expanded_h))
        self.assertEqual(pet.x()+pet.width(),area.right()+1)

        # Leaving starts grace timer and tucks back into peeking pose.
        with patch.object(pet,'underMouse',return_value=False):
            APP.sendEvent(pet,QEvent(QEvent.Type.Leave))
            pet._maybe_tuck_dock()
        self._wait_dock_idle(pet)
        self.assertTrue(pet._dock_hidden)
        self.assertEqual(pet.canvas.peek_edge,'right')
        self.assertFalse(pet.dock_bg.isVisible())

        # Scaling while peeking resizes the compact peek window and keeps it flush on edge.
        pet.set_scale(125);APP.processEvents()
        self.assertEqual((pet.width(),pet.height()),pet.peek_window_size('right',125))
        self.assertEqual(pet.x()+pet.width(),area.right()+1)
        pet.set_scale(100);APP.processEvents()
        self.assertEqual((pet.width(),pet.height()),(pw,ph))

        # Showing a bubble expands the cat out; dismissing schedules tuck back into peek mode.
        pet.say('该喝口水啦','care')
        self._wait_dock_idle(pet)
        self.assertFalse(pet._dock_hidden)
        self.assertIsNone(pet.canvas.peek_edge)
        self.assertTrue(pet.bubble.isVisible())
        with patch.object(pet,'underMouse',return_value=False):
            pet.dismiss_bubble()
            self.assertTrue(pet._dock_hide_timer.isActive())
            pet._maybe_tuck_dock()
        self._wait_dock_idle(pet)
        self.assertTrue(pet._dock_hidden)
        self.assertEqual(pet.canvas.peek_edge,'right')

        # Dragging to the left outer edge switches dock edge to mirrored left peek.
        pet.on_dragged(QPointF(area.left()-body.left()-5, area.top()+140))
        pet.finish_drag()
        self._wait_dock_idle(pet)
        self.assertEqual(pet.dock_edge,'left')
        self.assertTrue(pet._dock_hidden)
        self.assertEqual(pet.canvas.peek_edge,'left')
        self.assertEqual(pet.x(),area.left())
        self.assertTrue(area.contains(pet.geometry()))

        # Dragging to the top outer edge switches dock edge to top peek.
        pet.on_dragged(QPointF(area.center().x()-expanded_w/2, area.top()-body.top()-5))
        pet.finish_drag()
        self._wait_dock_idle(pet)
        self.assertEqual(pet.dock_edge,'top')
        self.assertTrue(pet._dock_hidden)
        self.assertEqual(pet.canvas.peek_edge,'top')
        self.assertEqual(pet.y(),area.top())
        self.assertTrue(area.contains(pet.geometry()))

        # Disabling edge dock undocks cleanly onto the screen and persists setting.
        self.c.toggle_edge_dock(False)
        self._wait_dock_idle(pet)
        self.assertIsNone(pet.dock_edge)
        self.assertFalse(pet._dock_hidden)
        self.assertIsNone(pet.canvas.peek_edge)
        self.assertTrue(pet.dock_bg.isVisible())
        self.assertEqual((pet.width(),pet.height()),(expanded_w,expanded_h))
        self.assertTrue(area.contains(pet.geometry()))
        self.assertFalse(self.c.store.get('edge_dock'))
        self.assertIsNone(self.c.store.get('dock_edge'))

        # Re-enabling, docking, then recover_pet() undocks back to bottom-right at full size.
        self.c.toggle_edge_dock(True)
        pet.on_dragged(QPointF(area.right()+1-body.right()+10, area.top()+120))
        pet.finish_drag()
        self._wait_dock_idle(pet)
        self.assertEqual(pet.dock_edge,'right')
        self.assertEqual(pet.canvas.peek_edge,'right')
        self.c.recover_pet()
        self.assertIsNone(pet.dock_edge)
        self.assertFalse(pet._dock_hidden)
        self.assertIsNone(pet.canvas.peek_edge)
        self.assertEqual((pet.width(),pet.height()),(expanded_w,expanded_h))
        self.assertTrue(area.contains(pet.geometry()))

    def test_peek_sprites_render_cleanly_for_all_three_edges(self):
        sprites=peek_sprites()
        self.assertEqual(set(sprites.keys()),{'left','right','top'})
        for edge in ('right','left','top'):
            s=sprites[edge]
            img=QImage(s.display_width,s.display_height,QImage.Format.Format_ARGB32)
            for blink in (0.0, 0.9):
                img.fill(Qt.GlobalColor.transparent)
                p=QPainter(img)
                draw_peek(p,QRectF(img.rect()),edge,seconds=0.8,gaze=(-0.5,0.2),peek_amount=1.0,blink=blink)
                p.end()
                # Outer free corner stays transparent while cat center is opaque.
                free_corner=(0,0) if edge=='right' else (img.width()-1,0) if edge=='left' else (0,img.height()-1)
                self.assertEqual(img.pixelColor(*free_corner).alpha(),0,(edge,blink,free_corner))
                self.assertGreater(img.pixelColor(img.width()//2,img.height()//2).alpha(),200,(edge,blink))

    def test_edge_dock_persists_across_restart_and_skips_inner_monitor_seam(self):
        pet=self.c.pet;pet.dismiss_bubble();APP.processEvents()
        area=pet.screen().availableGeometry()
        body=pet.cat_body_rect()
        # Mock an inner seam on the right edge -> should NOT dock right.
        with patch.object(pet,'_edge_is_outer',side_effect=lambda a,edge: edge!='right'):
            pet.on_dragged(QPointF(area.right()+1-body.right()+10, area.top()+120))
            pet.finish_drag()
            self.assertIsNone(pet.dock_edge)

        # Dock left and verify fresh Companion restores left docked state.
        pet.on_dragged(QPointF(area.left()-body.left(), area.top()+120))
        pet.finish_drag()
        QTest.qWait(520)
        self.assertEqual(self.c.store.get('dock_edge'),'left')
        restarted=Companion(Store(Path(self.temp.name)),tray_enabled=False)
        try:
            self.assertEqual(restarted.pet.dock_edge,'left')
            self.assertTrue(restarted.pet.edge_dock_enabled)
        finally:
            for timer in (restarted.timer,restarted.pet.canvas._animation,restarted.pet.canvas._click_timer,
                          restarted.pet._bubble_timer,restarted.pet._mood_timer,restarted.pet._screen_timer,
                          restarted.pet._dock_hide_timer,restarted.pet._dock_hover_timer):timer.stop()
            restarted.pet._stop_dock_motion()
            restarted.pet.hide();restarted.panel.hide();restarted.pet.deleteLater();restarted.panel.deleteLater()
            APP.sendPostedEvents(None,QEvent.Type.DeferredDelete);APP.processEvents()


if __name__=="__main__":unittest.main()
