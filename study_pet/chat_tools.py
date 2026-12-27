"""Validated tool execution and lossless undo for schedule, focus, and memory actions."""
from datetime import date, timedelta
import json
from uuid import uuid4

from .history import LOCAL_ZONE
from .schedule import display as schedule_display, local_time as schedule_local_time, validate_local_datetime


def _clean_text(value, limit=80):
    return ' '.join(str(value or '').split())[:limit]


def _normalize_datetime(value, *, default_hour=None):
    if not isinstance(value, str):
        return None
    text = validate_local_datetime(value.strip().replace('T', ' '), allow_date=True)
    if text and len(text) == 10 and default_hour:
        return f'{text} {default_hour}'
    return text


def _timing_label(remind_minutes):
    return f'提前 {remind_minutes} 分钟提醒' if remind_minutes else '到点提醒'


def _repeat_label(rule):
    return {'daily': ' · 每天', 'weekly': ' · 每周'}.get(rule or 'none', '')


class ChatToolRunner:
    """Executes structured model tools / desk commands and produces undoable receipts."""

    def __init__(self, schedule, long_memory, *, clock, persona=None,
                 on_schedule_change=None, on_focus_start=None, on_persona_change=None):
        self.schedule = schedule
        self.long_memory = long_memory
        self.persona = persona
        self.clock = clock
        self.on_schedule_change = on_schedule_change or (lambda action, title='': None)
        self.on_focus_start = on_focus_start or (lambda title, minutes: (False, '暂不支持在此启动专注。'))
        self.on_persona_change = on_persona_change or (lambda: None)

    def _make_receipt(self, label, undo_kind, payload):
        return {
            'id': uuid4().hex,
            'label': label,
            'undo_kind': undo_kind,
            'payload': payload,
            'undone': False,
        }

    def execute(self, name, raw_arguments):
        if isinstance(raw_arguments, str):
            try:
                args = json.loads(raw_arguments) if raw_arguments.strip() else {}
            except (ValueError, TypeError):
                return {'ok': False, 'message': '工具参数不是有效的 JSON。', 'receipt': None}
        elif isinstance(raw_arguments, dict):
            args = dict(raw_arguments)
        else:
            return {'ok': False, 'message': '工具参数格式无效。', 'receipt': None}

        if not isinstance(args, dict):
            return {'ok': False, 'message': '工具参数应为对象。', 'receipt': None}

        handlers = {
            'create_schedule': self._create_schedule,
            'list_schedules': self._list_schedules,
            'update_schedule': self._update_schedule,
            'complete_schedule': self._complete_schedule,
            'delete_schedule': self._delete_schedule,
            'start_focus': self._start_focus,
            'update_persona': self._update_persona,
            'remember_preference': self._remember_preference,
        }
        handler = handlers.get(str(name or '').strip())
        if handler is None:
            return {'ok': False, 'message': f'不支持的工具：{name}', 'receipt': None}
        return handler(args)

    def execute_action(self, action):
        """Run a legacy validated action dict through the same receipt-producing path."""
        if not isinstance(action, dict):
            return {'ok': False, 'message': '动作无效，请重新选择。', 'receipt': None}
        kind = action.get('type')
        if kind == 'add_todo':
            args = {'kind': 'todo', 'title': action.get('title', '')}
            if action.get('due_at'):
                args['due_at'] = action['due_at']
            if 'remind_minutes' in action:
                args['remind_minutes'] = action['remind_minutes']
            return self._create_schedule(args, source='chat_action')
        if kind == 'add_event':
            args = {
                'kind': 'event',
                'title': action.get('title', ''),
                'start_at': action.get('start_at'),
                'remind_minutes': action.get('remind_minutes', 15),
                'repeat': action.get('repeat', 'none'),
            }
            if action.get('end_at'):
                args['end_at'] = action['end_at']
            return self._create_schedule(args, source='chat_action')
        if kind == 'complete_task':
            return self._complete_schedule({'target': action.get('title', '')})
        if kind == 'query_schedule':
            return self._list_schedules({'range': action.get('range', 'today')})
        if kind == 'start_focus':
            return self._start_focus({'title': action.get('title', ''), 'minutes': action.get('minutes', 25)})
        if kind == 'remember':
            return self._remember_preference(
                {'kind': action.get('kind', 'preference'), 'content': action.get('content', '')},
                force=True,
            )
        return {'ok': False, 'message': '动作无效，请重新选择。', 'receipt': None}

    def _create_schedule(self, args, *, source='chat_tool'):
        kind = args.get('kind', 'todo')
        if kind not in {'event', 'todo'}:
            return {'ok': False, 'message': '类型只能是 event 或 todo。', 'receipt': None}
        title = _clean_text(args.get('title'), 80)
        if len(title) < 2:
            return {'ok': False, 'message': '标题需要至少 2 个字。', 'receipt': None}
        notes = str(args.get('notes') or '').strip()[:300]
        repeat = str(args.get('repeat') or 'none').strip()
        if repeat not in {'none', 'daily', 'weekly'}:
            repeat = 'none'
        remind = args.get('remind_minutes', 0)
        if type(remind) is not int or not 0 <= remind <= 1440:
            remind = 0

        now = self.clock()
        if kind == 'event':
            raw_start = args.get('start_at') or args.get('due_at')
            start_at = _normalize_datetime(raw_start, default_hour='09:00')
            if not start_at:
                return {'ok': False, 'message': '日程缺少有效的开始时间（YYYY-MM-DD HH:MM）。', 'receipt': None}
            if schedule_local_time(start_at) <= now:
                return {'ok': False, 'message': '日程时间已过，请设置未来的时间。', 'receipt': None}
            end_at = None
            if args.get('end_at'):
                end_at = _normalize_datetime(args['end_at'])
                if not end_at or end_at <= start_at:
                    end_at = None
            existing = [
                r for r in self.schedule.items(status='open', kind='event')
                if r['title'] == title and r['start_at'] == schedule_local_time(start_at).isoformat(timespec='microseconds')
            ]
            if existing:
                return {
                    'ok': True,
                    'message': f'已有相同日程：{start_at.partition(".")[0]} {title}，未重复创建。',
                    'data': {'id': existing[0]['id'][:8], 'duplicate': True},
                    'receipt': None,
                }
            key = self.schedule.add(
                'event', title, start_at=start_at, end_at=end_at,
                remind_before_minutes=remind, repeat_rule=repeat, notes=notes, source=source,
            )
            if not key:
                return {'ok': False, 'message': '日程保存失败。', 'receipt': None}
            self.on_schedule_change('add', title)
            label = f'已加入日程：{start_at.partition(".")[0]} {title}（{_timing_label(remind)}{_repeat_label(repeat)}）'
            receipt = self._make_receipt(label, 'delete_created', {'schedule_id': key, 'title': title, 'is_todo': False})
            return {'ok': True, 'message': label, 'data': {'id': key[:8], 'start_at': start_at, 'title': title}, 'receipt': receipt}

        # Todo
        raw_due = args.get('due_at') or args.get('start_at')
        due_at = None
        if raw_due:
            due_at = _normalize_datetime(raw_due, default_hour='09:00')
            if not due_at:
                return {'ok': False, 'message': '截止时间格式无效（应为 YYYY-MM-DD 或 YYYY-MM-DD HH:MM）。', 'receipt': None}
            if schedule_local_time(due_at) <= now:
                return {'ok': False, 'message': '提醒时间已过，请设置未来的时间。', 'receipt': None}
        existing = [
            r for r in self.schedule.items(status='open', kind='todo')
            if r['title'] == title and (
                (not due_at and not r['due_at'])
                or (due_at and r['due_at'] == schedule_local_time(due_at).isoformat(timespec='microseconds'))
            )
        ]
        if existing:
            return {
                'ok': True,
                'message': f'已有相同待办：{title}，未重复创建。',
                'data': {'id': existing[0]['id'][:8], 'duplicate': True},
                'receipt': None,
            }
        self.long_memory.remember('todo', title, source=source, force=True)
        key = self.schedule.add(
            'todo', title, due_at=due_at,
            remind_before_minutes=remind if due_at else 0, repeat_rule=repeat, notes=notes, source=source,
        )
        if not key:
            return {'ok': False, 'message': '待办保存失败。', 'receipt': None}
        self.on_schedule_change('add', title)
        when_part = f'（{due_at.partition(".")[0]} {_timing_label(remind)}{_repeat_label(repeat)}）' if due_at else ''
        label = f'已加入待办：{title}{when_part}'
        receipt = self._make_receipt(label, 'delete_created', {'schedule_id': key, 'title': title, 'is_todo': True})
        return {'ok': True, 'message': label, 'data': {'id': key[:8], 'due_at': due_at, 'title': title}, 'receipt': receipt}

    def _list_schedules(self, args):
        day_range = str(args.get('range') or 'today').strip()
        now = self.clock()
        if day_range == 'all':
            rows = self.schedule.items(status='open', limit=30)
            items = [
                {
                    'id': r['id'][:8],
                    'kind': r['kind'],
                    'title': r['title'],
                    'time': schedule_display(r['start_at'] or r['due_at']),
                    'repeat': r['repeat_rule'],
                }
                for r in rows
            ]
            summary = '全部未完成安排：\n' + (
                '\n'.join(f"{'日程' if r['kind']=='event' else '待办'} {r['time']} {r['title']}" for r in items)
                if items else '当前没有未完成的待办或日程。'
            )
            return {'ok': True, 'message': summary, 'data': items, 'receipt': None}

        today = schedule_local_time(now).astimezone(LOCAL_ZONE).date()
        if day_range == 'today':
            start = end = today
        elif day_range == 'tomorrow':
            start = end = today + timedelta(days=1)
        elif day_range == 'week':
            start, end = today, today + timedelta(days=6)
        else:
            try:
                start = end = date.fromisoformat(day_range)
            except (ValueError, TypeError):
                return {'ok': False, 'message': '日期范围无效。', 'receipt': None}
        rows = self.schedule.items(status='open', start_day=start.isoformat(), end_day=end.isoformat())
        items = [
            {
                'id': r['id'][:8],
                'kind': r['kind'],
                'title': r['title'],
                'time': schedule_display(r['start_at'] or r['due_at']),
                'repeat': r['repeat_rule'],
            }
            for r in rows
        ]
        summary = self.schedule.format_schedule_summary(day_range, now)
        return {'ok': True, 'message': summary, 'data': items, 'receipt': None}

    def _resolve_single(self, target, verb):
        matches = self.schedule.find_by_ref(target)
        if not matches:
            return None, {'ok': False, 'message': f'未找到与“{target}”匹配的未完成安排。', 'receipt': None}
        if len(matches) > 1:
            options = '；'.join(
                f"[id:{r['id'][:8]}] {schedule_display(r['start_at'] or r['due_at'])} {r['title']}"
                for r in matches[:5]
            )
            return None, {
                'ok': False,
                'message': f'找到多项匹配，无法直接{verb}，请向用户确认具体是哪一项：{options}',
                'data': [{'id': r['id'][:8], 'title': r['title'], 'time': schedule_display(r['start_at'] or r['due_at'])} for r in matches[:5]],
                'receipt': None,
            }
        return matches[0], None

    def _update_schedule(self, args):
        target = _clean_text(args.get('target'), 80)
        item, error = self._resolve_single(target, '修改')
        if error:
            return error
        old_snapshot = dict(item)
        fields = {}
        if 'title' in args and args['title'] is not None:
            new_title = _clean_text(args['title'], 80)
            if len(new_title) < 2:
                return {'ok': False, 'message': '新标题至少需要 2 个字。', 'receipt': None}
            fields['title'] = new_title
        if 'notes' in args and args['notes'] is not None:
            fields['notes'] = str(args['notes']).strip()[:300]
        if 'remind_minutes' in args and args['remind_minutes'] is not None:
            rm = args['remind_minutes']
            if type(rm) is not int or not 0 <= rm <= 1440:
                return {'ok': False, 'message': '提前提醒分钟数需在 0 至 1440 之间。', 'receipt': None}
            fields['remind_before_minutes'] = rm
        if 'repeat' in args and args['repeat'] is not None:
            if args['repeat'] not in {'none', 'daily', 'weekly'}:
                return {'ok': False, 'message': '重复规则只能是 none、daily 或 weekly。', 'receipt': None}
            fields['repeat_rule'] = args['repeat']

        now = self.clock()
        if item['kind'] == 'event':
            raw_start = args.get('start_at') or args.get('due_at')
            if raw_start is not None:
                start_at = _normalize_datetime(raw_start, default_hour='09:00')
                if not start_at:
                    return {'ok': False, 'message': '新的开始时间格式无效。', 'receipt': None}
                if schedule_local_time(start_at) <= now:
                    return {'ok': False, 'message': '新的时间已过，请提供未来的时间。', 'receipt': None}
                fields['start_at'] = start_at
                if item['end_at'] and (not args.get('end_at')):
                    fields['end_at'] = None
            if 'end_at' in args and args['end_at'] is not None:
                end_at = _normalize_datetime(args['end_at'])
                if not end_at:
                    return {'ok': False, 'message': '新的结束时间格式无效。', 'receipt': None}
                fields['end_at'] = end_at
        else:
            raw_due = args.get('due_at') if 'due_at' in args else args.get('start_at')
            if raw_due is not None:
                if raw_due == '':
                    fields['due_at'] = None
                else:
                    due_at = _normalize_datetime(raw_due, default_hour='09:00')
                    if not due_at:
                        return {'ok': False, 'message': '新的截止时间格式无效。', 'receipt': None}
                    if schedule_local_time(due_at) <= now:
                        return {'ok': False, 'message': '新的提醒时间已过，请提供未来的时间。', 'receipt': None}
                    fields['due_at'] = due_at

        if not fields:
            return {'ok': False, 'message': '没有提供需要修改的字段。', 'receipt': None}
        if not self.schedule.update(item['id'], **fields):
            return {'ok': False, 'message': '修改保存失败，请检查时间是否有效。', 'receipt': None}
        updated = self.schedule.item(item['id'])
        if item['kind'] == 'todo' and 'title' in fields and fields['title'] != old_snapshot['title']:
            self._sync_memory_rename(old_snapshot['title'], fields['title'])
        self.on_schedule_change('edit', updated['title'])
        when_str = schedule_display(updated['start_at'] or updated['due_at'])
        label = f'已修改：{updated["title"]}（{when_str}）'
        receipt = self._make_receipt(
            label,
            'restore_fields',
            {'schedule_id': item['id'], 'snapshot': old_snapshot, 'new_title': updated['title']},
        )
        return {'ok': True, 'message': label, 'data': {'id': item['id'][:8], 'title': updated['title'], 'time': when_str}, 'receipt': receipt}

    def _complete_schedule(self, args):
        target = _clean_text(args.get('target'), 80)
        item, error = self._resolve_single(target, '标记完成')
        if error:
            return error
        old_snapshot = dict(item)
        next_id = self.schedule.complete(item['id'])
        if not next_id:
            return {'ok': False, 'message': '标记完成失败。', 'receipt': None}
        self.on_schedule_change('complete', item['title'])
        spawned_id = next_id if next_id != item['id'] else None
        extra = '（已生成下一次重复安排）' if spawned_id else ''
        label = f'已完成：{item["title"]}{extra}'
        receipt = self._make_receipt(
            label,
            'undo_complete',
            {'schedule_id': item['id'], 'snapshot': old_snapshot, 'spawned_id': spawned_id},
        )
        return {'ok': True, 'message': label, 'data': {'id': item['id'][:8], 'title': item['title']}, 'receipt': receipt}

    def _delete_schedule(self, args):
        target = _clean_text(args.get('target'), 80)
        item, error = self._resolve_single(target, '删除')
        if error:
            return error
        old_snapshot = dict(item)
        if not self.schedule.delete(item['id']):
            return {'ok': False, 'message': '删除失败。', 'receipt': None}
        self.on_schedule_change('delete', item['title'])
        label = f'已删除：{item["title"]}'
        receipt = self._make_receipt(label, 'restore_deleted', {'snapshot': old_snapshot})
        return {'ok': True, 'message': label, 'data': {'id': item['id'][:8], 'title': item['title']}, 'receipt': receipt}

    def _start_focus(self, args):
        title = _clean_text(args.get('title'), 80)
        minutes = args.get('minutes', 25)
        if len(title) < 2 or type(minutes) is not int or not 1 <= minutes <= 120:
            return {'ok': False, 'message': '专注任务需要标题和 1 至 120 分钟时长。', 'receipt': None}
        ok, message = self.on_focus_start(title, minutes)
        return {'ok': bool(ok), 'message': message, 'receipt': None}

    def _update_persona(self, args):
        if self.persona is None:
            return {'ok': False, 'message': '画像功能暂未启用。', 'receipt': None}
        if not self.long_memory.enabled:
            return {'ok': False, 'message': '长期记忆已关闭，请在“回顾 → 长期记忆”开启后再更新画像。', 'receipt': None}
        old_snap = self.persona.snapshot()
        changes = self.persona.apply_updates(args)
        if not changes:
            return {'ok': True, 'message': '画像与现有设置一致，无需修改。', 'receipt': None}
        self.on_persona_change()
        label = '已更新风格/画像：' + '；'.join(changes[:3]) + (' 等' if len(changes) > 3 else '')
        receipt = self._make_receipt(
            label,
            'restore_persona_batch',
            {'persona_snapshot': old_snap, 'memory_ids': [], 'summary': label},
        )
        return {'ok': True, 'message': label, 'data': {'changes': changes}, 'receipt': receipt}

    def _remember_preference(self, args, *, force=False):
        kind = args.get('kind', 'preference')
        content = _clean_text(args.get('content'), 80)
        if kind not in {'preference', 'open_question'} or len(content) < 2:
            return {'ok': False, 'message': '记忆内容格式无效。', 'receipt': None}
        if not force and not self.long_memory.enabled:
            return {'ok': False, 'message': '长期记忆已关闭，可在“回顾 → 长期记忆”开启后再记住。', 'receipt': None}
        mem_id = self.long_memory.remember(kind, content, source='chat_tool', force=force)
        if not mem_id:
            return {'ok': False, 'message': '记忆保存失败。', 'receipt': None}
        old_snap = None
        persona_changes = []
        if kind == 'preference' and self.persona is not None:
            from .persona_profile import parse_local_style_command
            parsed = parse_local_style_command(content)
            if parsed:
                old_snap = self.persona.snapshot()
                persona_changes = self.persona.apply_updates(parsed)
                if persona_changes:
                    self.on_persona_change()
        prefix = '已记下偏好：' if kind == 'preference' else '已记下待解决：'
        label = prefix + content
        if persona_changes:
            receipt = self._make_receipt(
                label,
                'restore_persona_batch',
                {'persona_snapshot': old_snap, 'memory_ids': [mem_id], 'summary': label},
            )
        else:
            receipt = self._make_receipt(label, 'forget_memory', {'memory_id': mem_id, 'content': content})
        return {'ok': True, 'message': label, 'data': {'id': mem_id[:8], 'content': content}, 'receipt': receipt}

    def _sync_memory_rename(self, old_title, new_title):
        key = ''.join(old_title.split()).lower()
        for item in self.long_memory.items('todo'):
            if ''.join(item['content'].split()).lower() == key:
                self.long_memory.edit(item['id'], new_title)

    def undo(self, receipt):
        if not isinstance(receipt, dict) or receipt.get('undone'):
            return False, '这条操作已经撤销过了。'
        kind = receipt.get('undo_kind')
        payload = receipt.get('payload') or {}
        if kind == 'delete_created':
            sid = payload.get('schedule_id')
            title = payload.get('title', '')
            if sid:
                self.schedule.delete(sid)
            if payload.get('is_todo') and title:
                self.on_schedule_change('delete', title)
            else:
                self.on_schedule_change('delete', '')
            receipt['undone'] = True
            return True, '已撤销创建：' + title
        if kind == 'restore_fields':
            sid = payload.get('schedule_id')
            snap = payload.get('snapshot')
            if not sid or not snap or not self.schedule.restore_fields(sid, snap):
                return False, '无法恢复修改前的内容。'
            if snap.get('kind') == 'todo' and payload.get('new_title') and payload['new_title'] != snap.get('title'):
                self._sync_memory_rename(payload['new_title'], snap['title'])
            self.on_schedule_change('edit', snap.get('title', ''))
            receipt['undone'] = True
            return True, '已撤销修改，恢复为：' + snap.get('title', '')
        if kind == 'undo_complete':
            sid = payload.get('schedule_id')
            snap = payload.get('snapshot')
            spawned = payload.get('spawned_id')
            if spawned:
                self.schedule.delete(spawned)
            if not sid or not snap or not self.schedule.restore_fields(sid, snap):
                return False, '无法恢复完成前的状态。'
            self.on_schedule_change('reopen', snap.get('title', ''))
            receipt['undone'] = True
            return True, '已撤销完成：' + snap.get('title', '')
        if kind == 'restore_deleted':
            snap = payload.get('snapshot')
            if not snap or not self.schedule.restore(snap):
                return False, '无法恢复已删除的安排。'
            if snap.get('kind') == 'todo':
                self.long_memory.remember('todo', snap['title'], source='undo', force=True)
            self.on_schedule_change('add', snap.get('title', ''))
            receipt['undone'] = True
            return True, '已恢复删除的安排：' + snap.get('title', '')
        if kind == 'forget_memory':
            mid = payload.get('memory_id')
            if not mid or not self.long_memory.forget(mid):
                return False, '无法撤销这条记忆。'
            self.on_persona_change()
            receipt['undone'] = True
            return True, '已撤销记忆：' + payload.get('content', '')
        if kind == 'restore_persona_batch':
            snap = payload.get('persona_snapshot')
            if self.persona is not None and isinstance(snap, dict):
                self.persona.restore(snap)
            for mid in payload.get('memory_ids') or ():
                self.long_memory.forget(mid)
            self.on_persona_change()
            receipt['undone'] = True
            return True, '已撤销：' + payload.get('summary', '画像/记忆更新')
        return False, '不支持撤销此操作。'
