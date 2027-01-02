"""Connect local invitations to the desktop pet. Never send a chat automatically."""
from uuid import uuid4

from PySide6.QtWidgets import QApplication

from .chat_followup import ChatFollowups
from .daily_company import CHOICES, NAMES, VisitPolicy, celebration
from .focus import Status
from .history import LOCAL_ZONE
from .study_patterns import StudyPatterns, study_patterns
from .support_policy import CHAT_PROTECTION_SECONDS


def _visible(widget):
    return widget is not None and widget.isVisible() and not widget.window().isMinimized()


class CompanyDelivery:
    def __init__(self, owner):
        self.c = owner
        self.store = owner.store
        self.policy = VisitPolicy(self.store)
        self.followups = ChatFollowups(self.store.path.parent)
        self.idle_since = owner.session.clock()
        self.next_check = 0
        self.active = None
        self.allowed_turn = None
        self.pending_done = 0
        self.done_at = self.last_cheer = -float('inf')
        self.preview = False
        self.note = ''
        owner.pet.bubble.dismissed.connect(self._closed)
        owner.pet._bubble_timer.timeout.connect(self._timeout)
        if not self.can_follow:
            self.followups.clear()
        else:
            self.followups.due(self.c.history.clock(), True)

    @property
    def enabled(self):
        return self.store.get('daily_company', True) is True

    @property
    def can_follow(self):
        return (self.enabled and self.c.panel.care_enabled.isChecked()
                and self.store.get('company_followup') is True and self.c.long_memory.enabled)

    def connect_settings(self, dialog):
        dialog.company.setChecked(self.enabled)
        dialog.routine.setChecked(self.store.get('company_routine', True) is True)
        dialog.followup.setChecked(self.store.get('company_followup') is True)
        dialog.small_talk.setChecked(self.store.get('company_small_talk', True) is True)
        dialog.pace.setCurrentIndex(dialog.pace.findData(self.policy.pace))
        for box in (dialog.company, dialog.routine, dialog.followup, dialog.small_talk):
            box.toggled.connect(self.configure)
        dialog.pace.currentIndexChanged.connect(self.configure)
        dialog.company_preview.clicked.connect(self.preview_visit)
        dialog.company_resume.clicked.connect(self.resume)
        dialog.memory_stopped.connect(self.reset_feedback)
        dialog.remember.toggled.connect(self.refresh_settings)
        self.refresh_settings()

    def refresh_settings(self, *_):
        dialog = self.c.companion_settings
        if dialog is None:
            return
        now = self.c.history.clock()
        on = self.enabled and self.c.panel.care_enabled.isChecked()
        for control in (dialog.routine, dialog.small_talk, dialog.pace):
            control.setEnabled(on)
        dialog.followup.setEnabled(on and self.c.long_memory.enabled)
        dialog.followup.setToolTip('仅跟进开启后新提到的学习难点。需同时开启长期记忆。')
        dialog.company_resume.setVisible(bool(self.policy.ledger(now).get('quiet')))
        if not on:
            line = '日常陪伴已暂停。' if not self.enabled else '请先在专注面板开启主动关怀。'
        elif self.c.care_mode == 'quiet' or self.c.reminder_gate.snoozed:
            line = '当前在安静陪伴或暂停关怀期间。'
        else:
            line = self.policy.blocked(now, self.c.care_mode, self.c.memory.enabled)
            if not line:
                line = '等到计时和聊天都停下来，再找你聊。'
        if not self.c.long_memory.enabled:
            line += ' 长期记忆已关闭，不能跟进聊天。'
        prefs = self.policy.weights(now, self.c.memory.enabled)
        less = [NAMES[key] for key, value in prefs.items() if value < 0]
        if less:
            line += '\n已减少这类邀约 · ' + '、'.join(less)
        dialog.company_status.setText(line + ('\n' + self.note if self.note else ''))

    def configure(self, *_):
        d = self.c.companion_settings
        self.store.save(daily_company=d.company.isChecked(), company_followup=d.followup.isChecked(),
                        company_pace=d.pace.currentData(), company_routine=d.routine.isChecked(),
                        company_small_talk=d.small_talk.isChecked())
        self.cancel()
        if not self.can_follow:
            self.forget_topic()
        self.refresh_settings()

    def forget_topic(self):
        self.allowed_turn = None
        if self.active and self.active.kind == 'followup':
            self.cancel()
        self.followups.clear()
        self.note = ''
        self.refresh_settings()

    def reset_feedback(self):
        self.policy.clear_feedback()
        self.cancel()
        self.refresh_settings()

    def start_turn(self, identifier):
        self.allowed_turn = identifier if self.can_follow else None

    def observe(self, turn):
        allowed, self.allowed_turn = self.allowed_turn, None
        if allowed and turn.get('id') == allowed and self.can_follow:
            self.followups.observe(turn, self.c.history.clock(), True)

    def resume(self):
        self.policy.mute(self.c.history.clock(), False)
        self.reset_idle()
        self.refresh_settings()

    def reset_idle(self):
        self.idle_since = self.c.session.clock()
        self.next_check = 0

    def cancel(self):
        if self.active and self.c.pet.bubble.reminder_id == self.key:
            self.c.pet.dismiss_bubble()
        self.active = None
        self.pending_done = 0
        self.reset_idle()

    def _closed(self):
        # The X is not an explicit dislike. A replaced or covered bubble has
        # no feedback, even if the user later dismisses its replacement.
        self.active = None
        self.reset_idle()

    def _timeout(self):
        if (self.active and not self.preview and not self._expired()
                and self.c.session.clock() - self.started >= 19):
            self.policy.react(self.active.kind, 'ignored', self.c.history.clock(), False)
        self.active = None

    def _allowed(self):
        c = self.c
        return (self.enabled and c.panel.care_enabled.isChecked() and c.care_timing().available
                and not c.reminder_gate.snoozed and not c.reminder_gate.care_paused
                and c.pet.bubbles_enabled and c.pet.isVisible() and not c._quitting)

    def _busy(self, clock):
        c = self.c
        act = c.activity_now()
        if act and 0 <= clock - act.timestamp <= 3 and (act.in_meeting or act.actively_typing or act.deep_thinking):
            return True
        if c._last_chat_sent_at is not None and 0 <= clock - c._last_chat_sent_at < CHAT_PROTECTION_SECONDS:
            return True
        if c.chat_panel and (c.chat_panel.client.busy or c.chat_panel._speech_action == 'capture'):
            return True
        if c.pet._dragging or c.tray_menu.isVisible() or QApplication.activeModalWidget():
            return True
        return any(_visible(w) for w in (c.companion_settings, c.session_card, c.quick_chat, c.chat_panel))

    def _expired(self):
        now = self.c.history.clock()
        elapsed = now.timestamp() - self.started_at.timestamp()
        return (not 0 <= elapsed < 300 or self.policy.day(now) != self.policy.day(self.started_at)
                or (not self.preview and not 8 <= now.astimezone(LOCAL_ZONE).hour < 22))

    def can_celebrate(self):
        now = self.c.history.clock().astimezone(LOCAL_ZONE)
        return self._allowed() and 8 <= now.hour < 22 and not self.policy.ledger(now).get('quiet')

    def finish_note(self):
        """Acknowledge the timer, without claiming the task itself is finished."""
        if not self.can_celebrate() or self.c.session.status != Status.COMPLETED:
            return ''
        minutes = int(self.c.session.elapsed // 60)
        if not minutes:
            return ''
        return (f'这一轮的 {minutes} 分钟走完了。哪怕只推进了一小步，也值得记下来。'
                if self.c.persona.style_preset != 'concise' else '这一轮完成了。留一句下次的起点吧。')

    def task_changed(self, action):
        if action == 'reopen':
            self.pending_done = max(0, self.pending_done - 1)
        elif action == 'complete' and self.can_celebrate():
            self.pending_done += 1
            self.done_at = self.c.session.clock()
            self.reset_idle()

    def _celebrate(self, clock):
        c = self.c
        age = clock - self.done_at
        if age > 45 or age < 0 or clock - self.last_cheer < 120:
            self.pending_done = 0
        elif age >= 2 and not c.pet.bubble.isVisible():
            c.pet.say(celebration(self.pending_done, c.persona.style_preset), 'encourage', 4800)
            self.last_cheer = clock
            self.pending_done = 0
            self.reset_idle()

    def tick(self):
        c = self.c
        clock = c.session.clock()
        if self.active and c.pet.bubble.reminder_id != self.key:
            self.active = None
        if self.active and self._expired():
            self.cancel()
            return
        if self.active and self.preview:
            return
        if clock < self.idle_since:
            self.reset_idle()
        if (c.session.status in (Status.RUNNING, Status.PAUSED) or c._suspended_focus
                or not self._allowed() or self._busy(clock)):
            if self.active:
                self.cancel()
            self.reset_idle()
            return
        if self.active or c.pet.bubble.isVisible():
            return
        now = c.history.clock().astimezone(LOCAL_ZONE)
        if not 8 <= now.hour < 22 or self.policy.ledger(now).get('quiet'):
            self.pending_done = 0
            return
        if c.schedule_reminders_enabled and c.schedule.next_reminder_at is not None:
            if (c.schedule.next_reminder_at - now).total_seconds() <= 30:
                return
        if self.pending_done:
            self._celebrate(clock)
            return
        # No history or memory queries on the 200 ms animation tick. Opening
        # the focus editor is itself an action, not evidence for an invitation.
        if ((_visible(c.panel) and c.panel.isActiveWindow()) or _visible(c.quick_todo)
                or clock < self.next_check or clock - self.idle_since < 20):
            return
        self.next_check = clock + 30
        remember = c.memory.enabled
        if self.policy.blocked(now, c.care_mode, remember):
            return
        patterns = (study_patterns(c.history, now, rest_minutes=c.coach.settings.rest_minutes)
                    if self.store.get('company_routine', True) is True else StudyPatterns())
        topic = self.followups.due(now, True) if self.can_follow else None
        visit = self.policy.choose(now, patterns, topic, idle_seconds=clock-self.idle_since,
                                   mode=c.care_mode, remember=remember,
                                   allow_chat=self.store.get('company_small_talk', True) is True)
        if not visit or (visit.turn_id and not self.followups.consume(visit.turn_id)):
            return
        self.policy.mark(visit.kind, now)
        self.display(visit, remember=remember)

    def display(self, visit, *, remember=False, preview=False):
        self.active, self.preview, self.remember = visit, preview, remember
        self.started = self.c.session.clock()
        self.started_at = self.c.history.clock()
        self.key = 'daily-' + uuid4().hex
        self.note = '上次 · ' + visit.reason if not preview else '预览不会改变真实偏好或日程。'
        self.c.pet.bubble.action_buttons['reveal'].setText(visit.reveal_label)
        self.c.pet.bubble.action_buttons['pause_now'].setText(f'休息 {self.c.coach.settings.rest_minutes} 分钟')
        text = ('【预览】' if preview else '') + visit.text
        self.c.pet.say(text, 'care' if visit.kind in ('load', 'followup') else 'encourage',
                       20000, reminder=(self.key, 'daily_company'), strategy=visit.kind)

    def preview_visit(self):
        from .daily_company import Invitation, PUZZLES
        c = self.c
        d = c.companion_settings
        if not c.pet.isVisible() or not c.pet.bubbles_enabled or (c.pet.bubble.isVisible() and c.pet.bubble.reminder_id):
            d.company_status.setText('请先显示桌宠、开启气泡，或处理正在显示的提醒。')
            return
        puzzle, answer = PUZZLES[0]
        example = {
            'habit': Invitation('habit', '你最近常在 09:00 左右开始学习。\n今天想先做哪一小步？', ''),
            'followup': Invitation('followup', '昨天提到的论文，\n今天写得顺些了吗？', '', task='写论文'),
            'load': Invitation('load', '今天已累计计时 80 分钟。\n要不要起来走走，让眼睛歇一会儿？', ''),
            'hello': Invitation('hello', '一起猜猜看？\n' + puzzle, '', answer=answer),
        }
        kind = d.example_kind.currentData()
        d.hide()
        if kind == 'done':
            c.pet.say('【预览】' + celebration(1, c.persona.style_preset), 'encourage', 6000)
        else:
            self.display(example[kind], preview=True)

    def respond(self, key, response):
        c = self.c
        visit = self.active
        if (not visit or self.key != key or c.pet.bubble.reminder_id != key or not c.pet.bubble.isVisible()
                or response not in CHOICES[visit.kind] + ('pass', 'quiet_day')):
            return False
        if self._expired() or (not self.preview and (
                not self._allowed() or c.session.status in (Status.RUNNING, Status.PAUSED))):
            self.cancel()
            return False
        self.active = None
        c.pet.dismiss_bubble()
        self.reset_idle()
        if self.preview:
            c.feedback(visit.answer if response == 'reveal' else '预览结束。没有修改日程或偏好。')
            return True
        self.policy.react(visit.kind, response, c.history.clock(), self.remember and c.memory.enabled)
        c.companion_state.note_interaction(c.session.clock())
        if response == 'goal':
            c.show_panel()
            c.panel.task.setFocus()
        elif response == 'hint_step':
            c.show_chat()
            c.chat_panel.open_support('hint', task=visit.task)
        elif response == 'chat':
            c.show_quick_chat()
            c.quick_chat.invite('今天想先给自己留一点什么时间？' if visit.kind == 'habit'
                                else '今天有什么小事，想讲给我听吗？')
        elif response == 'pause_now':
            c.rest()
        elif response == 'reveal':
            c.pet.say(visit.answer, 'encourage', 14000)
        elif response == 'solved':
            c.feedback('那一步走通了，真好。\n这件事我就不再追问啦。')
        elif response == 'quiet_day':
            c.feedback('今天不再主动找你聊天。\n计时和日程提醒照常。', 'idle')
        return True
