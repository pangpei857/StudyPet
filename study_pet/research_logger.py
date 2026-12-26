"""Opt-in, local-only research events. Never serialize a caller's dictionary."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re

from .care_strategy import ACTION_LEVELS
from .support_policy import MOMENTS, STRATEGIES, TIMING_RATINGS

KINDS = {'phone', 'care', 'head_down', 'sigh', 'sneeze', 'cough', 'laughter', 'smile',
         'confused', 'distracted', 'break_due', 'hydrate', 'schedule_due'}
ENUMS = {
    'activity_cat': {'study', 'neutral', 'entertainment', 'companion', 'unknown'},
    'breakpoint_kind': {'', 'typing_pause', 'window_switch', 'round_end'},
    'delivery_tier': {'bubble', 'ambient_only', 'extended_cooldown', 'off'},
    'moment': MOMENTS, 'strategy': STRATEGIES,
    'learning_mode': {'computer', 'paper', 'mixed', 'unknown'},
}
NUMERIC = {'idle_s', 'typing_burst_s', 'switch_60s', 'ping_pong_60s', 'in_meeting',
           'deep_thinking', 'actively_typing', 'visual_score', 'audio_score', 'smile_score',
           'confused_score', 'distracted_score', 'streak_min', 'last_chat_s',
           'need_score', 'opportunity_score', 'experience_weight', 'recent_load', 'pause_survival',
           'round_elapsed_s'}
FEEDBACK = {'helpful', 'thinking', 'research', 'downgrade_silent', 'false_positive', 'dismiss',
            'ignored_timeout', 'help', 'talk', 'paper', 'later', 'rest_now', 'snooze', 'refocus'}
REASONS = {'expired', 'disabled', 'cooldown', 'positive_cue', 'busy', 'round_change', 'flow',
           'recovered', 'round_end', 'preference', 'low_value', 'low_opportunity', 'superseded',
           'due', 'useful_window', 'no_breakpoint', 'stale', 'user_choice', 'recent_chat',
           'short_pause', 'prefer_later'} | set(MOMENTS)


def _enum(value, choices, fallback=''):
    return value if type(value) is str and value in choices else fallback


def _number(value):
    if type(value) in (int, float, bool) and -1e9 <= value <= 1e9 and math.isfinite(value):
        return round(value, 3) if type(value) is float else value
    return 0


def _id(value):
    return value if type(value) is str and re.fullmatch('[0-9a-f]{32}', value) else ''


class ResearchLogger:
    def __init__(self, directory, enabled=False, max_bytes=10 * 1024 * 1024):
        self.path = Path(directory) / 'research_log.jsonl'
        self.backup = self.path.with_suffix('.jsonl.1')
        self.enabled = enabled
        self.max_bytes = max_bytes

    def log(self, event_kind, *, session_id='', role_preset='', source_modality='',
            context_features=None, action_level='A0', guardrail_blocked=False, queued=False,
            deferred_wait_s=0., dropped_reason='', feedback='', focused=None, chatted=None,
            event_id='', candidate_id='', reason='', stage='decision', outcome='', timing=''):
        if not self.enabled or not _enum(event_kind, KINDS):
            return False
        context = context_features or {}
        features = {k: _number(context[k]) for k in NUMERIC if k in context}
        features.update({k: _enum(context[k], v) for k, v in ENUMS.items() if k in context})
        row = {
            'ts_utc': datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
            'session_id': _id(session_id), 'event_id': _id(event_id),
            'role_preset': _enum(role_preset, {'efficiency', 'coach', 'buddy', 'quiet'}),
            'policy_version': 'v3_adaptive_support', 'event_kind': event_kind,
            'candidate_id': _id(candidate_id),
            'stage': _enum(stage, {'decision', 'feedback', 'followup', 'outcome', 'timing', 'cue'}, 'decision'),
            'source_modality': _enum(source_modality, {'vision', 'audio', 'coach', 'multimodal', 'activity', 'schedule'}),
            'context_features': features,
            'decision': {'guardrail_blocked': bool(guardrail_blocked), 'queued': bool(queued),
                         'deferred_wait_s': _number(deferred_wait_s),
                         'action_level': _enum(action_level, ACTION_LEVELS, 'A0'),
                         'reason': _enum(reason, REASONS),
                         'dropped_reason': _enum(dropped_reason, REASONS)},
            'feedback': {'code': _enum(feedback, FEEDBACK),
                         'timing': _enum(timing, TIMING_RATINGS),
                         'outcome': _enum(outcome, {'helpful', 'unhelpful', 'rested'}),
                         'focused_60s': focused if type(focused) is bool else None,
                         'chatted_60s': chatted if type(chatted) is bool else None},
        }
        data = (json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n').encode()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists() and self.path.stat().st_size + len(data) > self.max_bytes:
                self.path.replace(self.backup)
            with self.path.open('ab') as stream:
                stream.write(data)
            return True
        except OSError:
            return False

    def clear(self):
        for path in (self.path, self.backup):
            path.unlink(missing_ok=True)

    def export(self, destination):
        target = Path(destination)
        if target.resolve() in {p.resolve() for p in (self.path, self.backup)}:
            raise ValueError('请选择其他文件。')
        data = b''.join(p.read_bytes() for p in (self.backup, self.path) if p.is_file())
        target.write_bytes(data)
