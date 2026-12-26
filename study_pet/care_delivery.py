"""UI adapter for timing, opt-in feedback and privacy-safe research events."""
from collections import deque
from dataclasses import dataclass, replace
from uuid import uuid4

from PySide6.QtWidgets import QFileDialog, QMessageBox
from .care_strategy import InnerThought, InnerThoughtQueue, HydrationTimer
from .persona_profile import ROLE_PRESETS
from .focus import Status
from .history import KIND_LABELS, display_time, parse
from .research_logger import ResearchLogger
from .support_policy import (CHAT_PROTECTION_SECONDS, DISCUSSION, TIMING_RATINGS, SupportDecision,
                             converging_cues, decide, explain, moment_for)


@dataclass
class FollowUp:
    started: float
    kind: str
    source: str
    session_id: str | None
    candidate_id: str
    decision: SupportDecision | None
    remember: bool
    log: bool
    checked: bool = False
    covered: bool = False
    chatted: bool = False


class CareDelivery:
    def init_delivery(self):
        self.thoughts = InnerThoughtQueue()
        self.hydration = HydrationTimer()
        self.hydrate_enabled = self.store.get('hydrate_enabled', True) is True
        minutes = self.store.get('hydrate_minutes', 45)
        self.hydrate_minutes = max(5, min(180, minutes)) if type(minutes) is int else 45
        role = self.store.get('role_preset', 'buddy')
        self.role_preset = role if isinstance(role,str) and role in ROLE_PRESETS else 'buddy'
        self.research = ResearchLogger(self.store.path.parent, self.store.get('research_logging') is True)
        self._followups = {}
        self._response_context = {}
        self._recent_bubbles = deque(maxlen=12)
        self._support_origin = None
        self._timing_review = None
        self.last_support_decision = None
        self._timing_note = ''
        self._handled_candidate = None
        self._last_ambient = {}
        self._positive_until = -float('inf')
        saved = self.store.get('delivery_overrides', {})
        self.delivery_overrides = {k: v for k, v in saved.items()
                                   if k in KIND_LABELS and v in ('off', 'ambient_only')} if isinstance(saved, dict) else {}

    def connect_delivery(self, dialog):
        dialog.role.setCurrentIndex(dialog.role.findData(self.role_preset))
        dialog.role_changed.connect(self.set_role_preset)
        dialog.hydrate.setChecked(self.hydrate_enabled)
        dialog.hydrate_minutes.setValue(self.hydrate_minutes)
        dialog.hydrate.toggled.connect(lambda _:self.configure_water(dialog))
        dialog.hydrate_minutes.valueChanged.connect(lambda _:self.configure_water(dialog))
        dialog.privacy_changed.connect(self.select_privacy)
        dialog.ollama_requested.connect(lambda:self.select_privacy('ollama', test=True))
        self.refresh_privacy()
        dialog.research.setChecked(self.research.enabled)
        dialog.research_changed.connect(self.set_research)
        dialog.export_requested.connect(self.export_research)
        dialog.clear_requested.connect(self.clear_research)
        dialog.delivery_changed.connect(self.set_delivery)
        dialog.memory_stopped.connect(self.stop_pending_memory)
        self.show_timing_note(self._timing_note)

    def _pending_links(self):
        yield from self._response_context.values()
        yield from self._followups.values()
        if self._support_origin:
            yield self._support_origin
        if self._timing_review:
            yield self._timing_review[1]

    def stop_pending_memory(self):
        for link in self._pending_links():
            link.remember = False
        self._update_timing_review()
        self.show_timing_note('')

    def show_timing_note(self, note):
        self._timing_note = note
        if self.companion_settings:
            self.companion_settings.timing_note.setText(note)
            self.companion_settings.timing_note.setVisible(bool(note))

    def configure_water(self, dialog):
        self.hydrate_enabled = dialog.hydrate.isChecked()
        self.hydrate_minutes = dialog.hydrate_minutes.value()
        self.store.save(hydrate_enabled=self.hydrate_enabled, hydrate_minutes=self.hydrate_minutes)
        self.hydration = HydrationTimer()
        self.cancel_thoughts('disabled', {'hydrate'})

    def update_water(self):
        s = self.session
        if self.hydration.update(s.clock(), studying=s.status==Status.RUNNING and s.kind=='focus',
                                 enabled=self.hydrate_enabled, minutes=self.hydrate_minutes):
            self.offer_water_or_tissue('hydrate', 'coach', 90)

    def set_role_preset(self, name):
        if name not in ROLE_PRESETS:
            return
        _, mode, style, _, _ = ROLE_PRESETS[name]
        self.role_preset = name
        self.store.save(role_preset=name)
        self.persona.apply_updates({'style_preset': style})
        self.set_care_mode(mode)
        self.cancel_thoughts('user_choice')
        self._on_persona_changed()
        if self.companion_settings:
            dialog = self.companion_settings
            dialog.role.setCurrentIndex(dialog.role.findData(name))
            dialog.mode.setCurrentIndex(dialog.mode.findData(mode))

    def refresh_privacy(self):
        from .chat_core import ChatConfig, is_local_endpoint
        dialog = self.companion_settings
        config = self.store.get('chat', {})
        mode = self.store.get('model_privacy')
        if mode not in ('rules','ollama','deepseek'):
            mode = ('ollama' if is_local_endpoint(ChatConfig.from_dict(config).base_url)
                    else 'deepseek' if config else 'rules')
        dialog.privacy.setCurrentIndex(dialog.privacy.findData(mode))
        dialog.privacy_hint.setText({
            'rules':'聊天使用内置规则，AI 复盘和后台模型提炼已停用。',
            'ollama':'本机处理。请先启动 Ollama，并在模型配置中选择已安装的模型。',
            'deepseek':'主动提问会发送本次输入。复盘仅发送脱敏文字摘要，不发送历史问答原文、图像或录音。'
        }[mode])

    def select_privacy(self, mode, *, test=False):
        from .chat_core import ChatConfig, PROVIDER_PRESETS, detect_provider_preset
        if mode not in ('rules','ollama','deepseek'):
            return
        if self.chat_panel and self.chat_panel.client.busy:
            self.chat_panel.client.stop()
        if self.summary_service.client.busy:
            self.summary_service.client.stop()
        if self.memory_extractor:
            self.memory_extractor.cancel_pending()
        self.store.save(model_privacy=mode)
        if mode!='rules':
            preset = next(p for p in PROVIDER_PRESETS if p[0]==mode)
            config = ChatConfig.from_dict(self.store.get('chat', {}))
            if detect_provider_preset(config.base_url)!=mode or config.base_url!=preset[2]:
                config = ChatConfig(preset[2],preset[3],include_context=config.include_context)
            self.store.save(chat=config.as_dict())
            if self.chat_panel or test:
                panel = self.ensure_chat_panel()
                panel.config = config
                panel._sync_provider_combo(config.base_url)
                panel._on_provider_preset_changed()
                panel.model_edit.setCurrentText(config.model)
                panel.key_edit.clear()
                panel.thinking_check.setChecked(config.thinking)
        if self.chat_panel:
            self.chat_panel.update_config_status()
            self.chat_panel.state_changed.emit()
        if self.companion_settings:
            self.refresh_privacy()
        if test and mode=='ollama':
            if self.companion_settings:self.companion_settings.hide()
            self.show_chat_config()
            self.chat_panel.test_connection()

    def set_delivery(self, kind, tier):
        if kind not in KIND_LABELS:
            return
        if tier == 'bubble':
            self.delivery_overrides.pop(kind, None)
            self.memory.restore(self.learning_mode(), kind)
        elif tier in ('ambient_only', 'off'):
            self.delivery_overrides[kind] = tier
        self.cancel_thoughts('user_choice', {kind})
        self.store.save(delivery_overrides=self.delivery_overrides)
        if self.companion_settings:
            self.companion_settings.refresh_memory()
            self.companion_settings.preferences.setText(KIND_LABELS[kind] + ' · ' +
                {'bubble': '已恢复气泡', 'ambient_only': '仅无声小动作', 'off': '已关闭'}[tier])
            self.companion_settings.preferences.show()

    def set_research(self, enabled):
        self.research.enabled = enabled
        if not enabled:
            self._stop_pending_logs()
        self.store.save(research_logging=enabled)

    def _stop_pending_logs(self):
        for link in self._pending_links():
            link.log = False
        self._update_timing_review()

    def clear_research(self):
        if QMessageBox.question(self.companion_settings, '清空日志', '删除本地科研日志及轮转备份？') == QMessageBox.Yes:
            try:
                self.research.clear()
                self._stop_pending_logs()
            except OSError:
                QMessageBox.warning(self.companion_settings, '清空失败', '请检查文件是否被占用。')

    def export_research(self):
        path, _ = QFileDialog.getSaveFileName(self.companion_settings, '导出科研日志', 'research_log.jsonl', '*.jsonl')
        if path:
            try:
                self.research.export(path)
            except (OSError, ValueError):
                QMessageBox.warning(self.companion_settings, '导出失败', '请选择其他可写入的位置。')

    def activity_now(self):
        return self.activity_tracker.latest if self.activity_enabled else None

    def recent_chat(self):
        return (self._last_chat_sent_at is not None and self._last_chat_session_id == self.session.round_id
                and 0 <= self.session.clock() - self._last_chat_sent_at < CHAT_PROTECTION_SECONDS)

    def apply_chat_pause(self, choice):
        kinds = {'research': {'phone', 'distracted'}, 'thinking': DISCUSSION,
                 'snooze': set(self.thoughts.pending)}[choice]
        self.reminder_gate.apply(choice, 'phone' if choice=='research' else 'care')
        self.cancel_thoughts('user_choice', kinds)
        if choice in {'snooze', 'thinking'}:
            self.sigh_evidence.reset()
        self.ambient_cue = None
        if self.camera_panel is not None:
            self.camera_panel.update_reminder_controls()
        answer = {'snooze': '好，主动关怀暂停 10 分钟。定时和日程照常。',
                  'thinking': '好，你先自己试。接下来 10 分钟，我不会再问你这一步有没有卡住。',
                  'research': '好，你继续查资料。手机和分心提醒暂停 5 分钟。'}[choice]
        return dict(answer=answer, mood='care', receipts=[], plan=None)

    def current_moment(self):
        act = self.activity_now()
        timing = self.care_timing()
        occupied = timing.occupied or self.recent_chat() or (
            self.pet.bubble.reminder_kind == 'schedule_due' and self.pet.bubble.isVisible())
        if act and not 0 <= self.session.clock() - act.timestamp <= 3:
            return 'unknown'
        return moment_for(act, occupied=occupied)

    def interruption_load(self):
        # Within-round pressure fades over five minutes, even without memory.
        now = self.session.clock()
        return min(1., sum(.45 * (1 - (now - t) / 300) for t, session in self._recent_bubbles
                           if session == self.session.round_id and 0 <= now - t < 300))

    def _preference(self, kind, moment):
        preference = self.memory.preferences(self.learning_mode(), moment=moment).get(kind)
        tier = self.delivery_overrides.get(kind, preference.delivery_tier if preference else 'bubble')
        scale = ROLE_PRESETS[self.role_preset][4] if tier == 'extended_cooldown' else 1.
        if self.care_mode == 'quiet' and tier != 'off':
            tier = 'ambient_only'
        return tier, scale, preference

    def delivery_tier(self, kind):
        return self._preference(kind, self.current_moment())[:2]

    def assess_support(self, kind, *, item=None):
        now = self.session.clock()
        moment = self.current_moment()
        tier, scale, preference = self._preference(kind, moment)
        est = self.state_estimator.latest
        fresh = 0 <= now - est.timestamp <= 2
        score = getattr(est, kind + '_score', 0.) if fresh else 0.
        remaining = self.session.remaining if self.session.status == Status.RUNNING else None
        activity = self.activity_now()
        # Time spent typing does not count toward a requested extra pause.
        available_for = max(0., now - item.created_at) if item else 0.
        if activity:
            floor = 4. if moment == 'typing_pause' else 3.
            available_for = min(available_for, max(0., activity.idle_seconds - floor))
        decision = decide(kind, moment, evidence=score,
            available_for=available_for,
            pause_survival=activity.pause_survival if activity else 1.,
            cues=est.confusion_dimensions if fresh else 0,
            fatigue=fresh and est.distraction_kind in {'drowsy', 'posture', 'slouch'},
            remaining=remaining, mode=self.care_mode, tier=tier,
            history=preference.experience if preference else None, load=self.interruption_load(),
            age_fraction=(now - item.created_at) / item.ttl_seconds if item else 0.)
        if kind in DISCUSSION and self.chat_panel and self.chat_panel.active_support_method() == 'listen':
            decision = replace(decision, strategy='listen')
        return decision, tier, scale

    def record_decision(self, kind, source, level='A0', *, tier='bubble', session_id=None,
                        decision=None, strategy='', **fields):
        if fields.get('stage', 'decision') == 'decision' and kind in KIND_LABELS:
            info = explain(decision, dropped=fields.get('dropped_reason'),
                           level=level, queued=fields.get('queued'))
            if info:
                self.show_timing_note('最近一次 · ' + KIND_LABELS[kind] + '\n' + info)
                if source == 'vision' and getattr(self.camera_panel, 'notice', None) is not None:
                    self.camera_panel.notice.setText(KIND_LABELS[kind] + ' · ' + info)
        if not self.research.enabled:
            return
        act = self.activity_now()
        est = self.state_estimator.latest
        ctx = dict(streak_min=self.coach.streak_seconds/60, delivery_tier=tier, round_elapsed_s=self.session.elapsed,
                   learning_mode=self.learning_mode(), recent_load=self.interruption_load(),
                   confused_score=est.confused_score, distracted_score=est.distracted_score,
                   visual_score=getattr(self._latest_visual_cues, 'expression_score', 0),
                   smile_score=getattr(self._latest_visual_cues, 'smile_score', 0),
                   audio_score=getattr(self, '_audio_score', 0))
        if decision is not None:
            ctx.update(moment=decision.moment, strategy=strategy or decision.strategy, need_score=decision.need,
                       pause_survival=decision.pause_survival,
                       opportunity_score=decision.opportunity, experience_weight=decision.experience)
            fields.setdefault('reason', decision.reason)
        if self._last_chat_sent_at is not None and self._last_chat_session_id == self.session.round_id:
            ctx['last_chat_s'] = self.session.clock() - self._last_chat_sent_at
        if act:
            ctx.update(activity_cat=act.category, idle_s=act.idle_seconds, typing_burst_s=act.typing_burst_seconds,
                       switch_60s=act.switch_count_60s, ping_pong_60s=act.ping_pong_count_60s,
                       in_meeting=act.in_meeting, deep_thinking=act.deep_thinking,
                       actively_typing=act.actively_typing, breakpoint_kind=act.breakpoint_kind)
        self.research.log(kind, session_id=self.session.round_id if session_id is None else session_id,
                          source_modality=source, role_preset=self.role_preset, context_features=ctx,
                          action_level=level, **fields)

    def ambient(self, kind, source, tier='ambient_only', multiplier=1., **fields):
        now = self.session.clock()
        act = self.activity_now()
        if (not self.pet.isVisible() or self.reminder_gate.snoozed or (act and act.in_meeting)
                or self.care_timing().occupied or self.recent_chat() or
                now - self._last_ambient.get(kind, -float('inf')) <
                max(15, self.coach.settings.kind_cooldown_seconds) * multiplier):
            return False
        self._last_ambient[kind] = now
        if kind in {'sneeze', 'cough', 'hydrate'}:
            self.pet.canvas.offer('offer_tissue' if kind == 'sneeze' else 'offer_water')
        else:
            self.pet.canvas.set_action({'break_due': 'stretch', 'distracted': 'remind',
                                        'phone': 'remind'}.get(kind, 'care'))
        self.record_decision(kind, source, 'A1', tier=tier, **fields)
        return True

    def _current_episode(self, kind, source):
        if source == 'multimodal':
            return self.state_estimator.active_episode(kind, self.session.clock())
        if source == 'vision' and self.camera_panel is not None:
            return self.camera_panel.behaviors.active_episode(kind, self.session.clock())
        return None

    def defer_event(self, event, source, *, decision, candidate_id, ttl=60, priority=1.):
        self._handled_candidate = event
        act = self.activity_now()
        now = self.session.clock()
        if (ROLE_PRESETS[self.role_preset][3] == 'drop_typing' and act and act.actively_typing
                and event.kind != 'break_due'):
            self.record_decision(event.kind, source, guardrail_blocked=True, dropped_reason='flow',
                                 candidate_id=candidate_id, decision=decision)
            return
        episode = self._current_episode(event.kind, source) or event.behavior_id
        item = InnerThought(event.kind, now, priority, ttl, event=event, source=source,
                            session_id=self.session.round_id, episode_id=episode, candidate_id=candidate_id,
                            require_boundary=decision.reason=='low_opportunity')
        old = self.thoughts.pending.get(item.kind)
        queued = self.thoughts.enqueue(item)
        if queued.candidate_id != candidate_id:
            return
        if old:
            self._drop(old, 'superseded')
        self.record_decision(event.kind, source, guardrail_blocked=True, queued=True,
                             decision=decision, candidate_id=candidate_id)

    def _drop(self, item, reason):
        wait = max(0., self.session.clock() - item.created_at)
        self.record_decision(item.kind, item.source, session_id=item.session_id or '',
                             candidate_id=item.candidate_id, dropped_reason=reason,
                             deferred_wait_s=wait, reason=reason)

    def cancel_thoughts(self, reason, kinds=None):
        for kind in list(self.thoughts.pending):
            if kinds is None or kind in kinds:
                self._drop(self.thoughts.pending.pop(kind), reason)
        if not self.thoughts.pending:
            self.thoughts.clear()

    def _invalidated(self, item, now):
        if item.session_id != self.session.round_id:
            return 'round_change'
        if (self.reminder_gate.snoozed or not self.panel.care_enabled.isChecked()
                or not self.pet.isVisible() or not self.pet.bubbles_enabled
                or self.care_timing().presence in {'away', 'unknown'}
                or self.reminder_gate.paused(item.kind)):
            return 'disabled'
        if item.kind in DISCUSSION:
            if now < self._positive_until:
                return 'positive_cue'
            if (self._last_chat_session_id == item.session_id and self._last_chat_sent_at is not None
                    and self._last_chat_sent_at > item.created_at):
                return 'recent_chat'
        if item.episode_id and item.episode_id != self._current_episode(item.kind, item.source):
            return 'recovered'
        if item.source == 'multimodal' and not item.episode_id:
            return 'stale'
        if item.source == 'audio' and not self.audio_enabled:
            return 'disabled'
        return ''

    def drain_thoughts(self, *, round_end=False):
        if round_end:
            self.cancel_thoughts('round_end')
            return
        if not self.thoughts.pending:
            return
        now = self.session.clock()
        for old in list(self.thoughts.pending.values()):
            reason = self._invalidated(old, now)
            if reason:
                self.cancel_thoughts(reason, {old.kind})
        moment = self.current_moment()
        assessments = {}

        def rank(item):
            assessment = self.assess_support(item.kind, item=item)
            assessments[item.kind] = assessment
            decision = assessment[0]
            if decision.action != 'speak':
                return -1. if decision.action == 'wait' else 0.
            return 2. if item.kind == 'break_due' else item.score(now) * decision.value

        estimate = self.state_estimator.latest
        protect_thinking = moment == 'thinking' and not (
            'confused' in self.thoughts.pending and converging_cues(
                self.care_mode, estimate.confusion_dimensions, estimate.confused_score))
        item, expired = self.thoughts.poll(now, self.activity_now(), rank=rank,
            occupied=protect_thinking or moment in {'flow', 'unknown', 'occupied', 'meeting', 'reference'})
        for old in expired:
            self._drop(old, 'expired')
        if not item:
            return
        delivered = self.route_care_event(item.event, item.source, item=item, assessment=assessments[item.kind])
        if delivered and item.source == 'multimodal':
            self.state_estimator.acknowledge_delivery(item.event, True, now)

    def route_care_event(self, event, source, *, item=None, assessment=None):
        """One delivery path for fresh signals and revalidated queue entries."""
        kind = event.kind
        fresh_optional = item is None and kind != 'break_due'
        break_delivered = fresh_optional and self.update_coach()
        self._handled_candidate = None
        now = self.session.clock()
        candidate_id = item.candidate_id if item else uuid4().hex
        wait = now - item.created_at if item else 0.

        def drop(reason, **fields):
            self.record_decision(kind, source, guardrail_blocked=True, dropped_reason=reason,
                candidate_id=candidate_id, deferred_wait_s=wait, **fields)

        if break_delivered or (fresh_optional and 'break_due' in self.thoughts.pending):
            self._handled_candidate = event
            drop('superseded')
            return None
        if (self.care_timing().presence in {'away', 'unknown'} or self.reminder_gate.paused(kind)
                or self.reminder_gate.snoozed or not self.panel.care_enabled.isChecked()
                or not self.pet.isVisible() or not self.pet.bubbles_enabled):
            drop('disabled')
            return None
        if kind in DISCUSSION and now < self._positive_until:
            self._handled_candidate = event
            drop('positive_cue')
            return None
        if (not item and source in {'vision', 'audio'} and kind in {'care', 'sigh'}
                and self.state_estimator.latest.confused_level >= 2 and not self.reminder_gate.confused_paused):
            upgraded = self.evaluate_multimodal_state()
            if upgraded or 'confused' in self.thoughts.pending:
                self._handled_candidate = event
                drop('superseded')
                return upgraded
        decision, tier, scale = assessment or self.assess_support(kind, item=item)
        self.last_support_decision = decision
        if decision.action == 'wait':
            if item:
                # A changed situation can require a better pause. Preserve the
                # original deadline, including across repeated re-evaluations.
                self.thoughts.enqueue(replace(item, require_boundary=decision.reason=='low_opportunity'))
            elif self.care_mode != 'quiet':
                self.defer_event(event, source, candidate_id=candidate_id, decision=decision,
                    ttl={'break_due': 90, 'sigh': 20}.get(kind, 60),
                    priority=2. if kind == 'break_due' else 1.)
            else:
                self._handled_candidate = event
                drop('preference', tier=tier, decision=decision)
            return None
        if decision.action != 'speak':
            self._handled_candidate = event
            if kind == 'break_due':
                self.coach.consume_break()
            if decision.action == 'silent':
                drop(decision.reason, tier=tier, decision=decision)
            elif not self.ambient(kind, source, tier, scale, decision=decision,
                                  candidate_id=candidate_id, deferred_wait_s=wait):
                drop('cooldown', tier=tier, decision=decision)
            return None

        if kind == 'break_due':
            # Only the live clock can create a break notification. The timer
            # stays due while queued, so dropping it cannot lose a whole break.
            chosen = self.coach.choose(None, now=now)
        else:
            reviewed = self.review_care_candidate(event, strategy=decision.strategy)
            if reviewed is None:
                self._handled_candidate = event
                drop('recent_chat', decision=decision)
                return None
            chosen = self.coach.choose(reviewed, now=now, allow_break=False)
        if chosen is None:
            drop('cooldown', decision=decision)
            return None
        delivered = self.present_reminder(chosen, source, level='A2' if item else 'A3', waiting=wait,
                                          decision=decision, candidate_id=candidate_id)
        if delivered:
            self.cancel_thoughts('superseded', set(self.thoughts.pending) - {'break_due'})
        return delivered

    def track_feedback(self, event_id, kind, source, linked, level, waiting, decision=None, candidate_id=''):
        if not event_id or source == 'example':
            return
        now = self.session.clock()
        candidate_id = candidate_id or uuid4().hex
        self.record_decision(kind, source, level, event_id=event_id, deferred_wait_s=waiting,
                             decision=decision, candidate_id=candidate_id, session_id=linked or '')
        self._recent_bubbles.append((now, self.session.round_id))
        if self.activity_enabled:
            self.activity_tracker.rhythm.censor()
        self._followups[event_id] = FollowUp(now, kind, source, linked, candidate_id, decision,
                                             self.memory.enabled, self.research.enabled)
        # A learner may still be reading a hovered bubble at the 60 s follow-up.
        # Retain only category codes, bounded to the current round.
        self._response_context[event_id] = self._followups[event_id]
        if len(self._response_context) > 32:
            self._response_context.pop(next(iter(self._response_context)))

    def _log_followup(self, link, event_id, stage, **fields):
        if link and link.log:
            # Later activity or a different task cannot describe the original
            # decision. Join the initial row by ID instead of resampling here.
            method = fields.pop('strategy', '')
            context = {}
            if link.decision:
                context.update(moment=link.decision.moment, strategy=method or link.decision.strategy)
            self.research.log(link.kind, source_modality=link.source, stage=stage, session_id=link.session_id or '',
                event_id=event_id, candidate_id=link.candidate_id, context_features=context, **fields)

    def note_followup_chat(self, now, session_id):
        for link in self._followups.values():
            if link.log and session_id and link.session_id == session_id and 0 <= now - link.started <= 60:
                link.chatted = True

    def record_response(self, event, response):
        key = event['id']
        link = self._response_context.get(key)
        decision = link.decision if link else None
        strategy = {'talk': 'listen', 'rest_now': 'rest', 'refocus': 'refocus'}.get(response, '')
        if response in {'help', 'refocus'}:
            if decision and decision.strategy in {'hint', 'check', 'refocus'}:
                strategy = decision.strategy
            else:
                strategy = 'hint' if response == 'help' else 'refocus'
        self._log_followup(link, key, 'feedback', feedback=response, strategy=strategy)
        if event.get('session_id') and (not link or link.remember) and self.memory.enabled:
            self.memory.record_feedback(key, event['session_id'], event['kind'], event.get('learning_mode') or 'unknown',
                response, observed_at=parse(event['created_at']), moment=decision.moment if decision else '',
                strategy=strategy or (decision.strategy if decision else ''))
            if self.companion_settings is not None and self.companion_settings.isVisible():
                self.companion_settings.refresh_memory()
        return strategy

    def prepare_timing_review(self, card):
        """Offer one retrospective rating on an already open round card."""
        self._timing_review = None
        for key, link in reversed(self._response_context.items()):
            if (link.session_id != card.target or not link.decision or link.kind == 'break_due'
                    or not (link.remember or link.log)):
                continue
            event = self.history.reminder(key)
            if not event or (link.covered and not event['response']):
                continue
            self._timing_review = key, link
            card.timing_submitted.connect(self.submit_timing)
            self._update_timing_review()
            break

    def _update_timing_review(self):
        if not self._timing_review or not self.session_card:
            return
        key, link = self._timing_review
        event = self.history.reminder(key)
        targets = []
        if link.remember and self.memory.enabled:
            targets.append('本机反馈记忆')
        if link.log and self.research.enabled:
            targets.append('本机科研日志')
        if not targets or not event:
            self.session_card.timing_row.hide()
            self._timing_review = None
            return
        time = display_time(event['created_at'])[-8:-3]
        self.session_card.ask_timing(time + ' ' + KIND_LABELS[link.kind], '和'.join(targets))

    def submit_timing(self, rating):
        if not self._timing_review or rating not in TIMING_RATINGS:
            return
        key, link = self._timing_review
        event = self.history.reminder(key)
        if not event or not self.session_card or self.session_card.target != link.session_id:
            return
        self._timing_review = None
        link.checked = True
        mode = event.get('learning_mode') or 'unknown'
        if link.remember and self.memory.enabled:
            self.memory.record_feedback(key, link.session_id, link.kind, mode, 'timing_only',
                timing=rating, observed_at=parse(event['created_at']),
                moment=link.decision.moment, strategy=link.decision.strategy)
            if self.companion_settings and self.companion_settings.isVisible():
                self.companion_settings.refresh_memory()
        if link.log:
            # The timer may already be reset. Never attach the next round's context.
            self.research.log(link.kind, stage='timing', session_id=link.session_id,
                candidate_id=link.candidate_id, event_id=key, source_modality=link.source,
                context_features=dict(moment=link.decision.moment, learning_mode=mode,
                                      strategy=link.decision.strategy), timing=rating)

    def start_support(self, key, strategy):
        self.show_chat()
        self.chat_panel.open_support(strategy, key)
        self._support_origin = self._response_context.get(key)

    def end_support(self):
        self._support_origin = None

    def rate_support(self, key, strategy, outcome):
        if not key or not self.chat_panel or key != self.chat_panel.support_card.event_id:
            return
        event = self.history.reminder(key)
        if (not event or event['source'] == 'example' or not self.can_control_reminder(event)
                or event['response'] not in {'help', 'talk', 'refocus'}):
            return
        self._log_followup(self._support_origin, key, 'outcome', strategy=strategy, outcome=outcome)
        if self._support_origin and not self._support_origin.remember:
            return
        if self.memory.record_outcome(key, outcome, expected_response=event['response'], strategy=strategy):
            if self.companion_settings and self.companion_settings.isVisible():
                self.companion_settings.refresh_memory()

    def check_feedback(self):
        now = self.session.clock()
        for key, link in list(self._followups.items()):
            elapsed = now - link.started
            same_round = not link.session_id or link.session_id == self.session.round_id
            if elapsed < 19 and (not same_round or self.pet.bubble.reminder_id != key):
                link.covered = True
            if elapsed >= 20 and not link.checked and not (
                    self.pet.bubble.reminder_id == key and self.pet.bubble.hovering):
                link.checked = True
                event = self.history.reminder(key)
                if event and not event['response'] and same_round and not link.covered:
                    self._log_followup(link, key, 'feedback', feedback='ignored_timeout')
                    if link.session_id and link.remember:
                        self.memory.record_feedback(key, link.session_id, link.kind, event['learning_mode'] or 'unknown',
                            'ignored_timeout', observed_at=parse(event['created_at']),
                            moment=link.decision.moment if link.decision else '')
            if elapsed >= 60 or elapsed < 0:
                self._followups.pop(key)
                if elapsed >= 60:
                    self._log_followup(link, key, 'followup',
                        focused=(bool(link.session_id and same_round and self.session.status == Status.RUNNING)
                                 if elapsed <= 65 else None),
                        chatted=link.chatted if link.session_id else None)
