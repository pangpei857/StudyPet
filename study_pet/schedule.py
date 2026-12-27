"""Local schedules and reminders; no Qt or network dependency."""
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import logging
from pathlib import Path
import re
import sqlite3
from uuid import uuid4

from .history import LOCAL_ZONE, utc_now, stamp

_PERIOD = {'daily': timedelta(days=1), 'weekly': timedelta(days=7)}
_LATE_WINDOW = timedelta(hours=12)


def local_time(value):
    if value is None or value == '':return None
    if isinstance(value, str):
        value=datetime.fromisoformat(value)
        if value.tzinfo is None:value=value.replace(tzinfo=LOCAL_ZONE)
    if not isinstance(value,datetime):raise ValueError('时间格式无效')
    if value.tzinfo is None:value=value.replace(tzinfo=LOCAL_ZONE)
    return value.astimezone(timezone.utc)


def local_datetime_text(moment):
    if moment.tzinfo is not None:
        moment = moment.astimezone(LOCAL_ZONE).replace(tzinfo=None)
    return moment.isoformat(' ', timespec='auto' if moment.second or moment.microsecond else 'minutes')


def validate_local_datetime(value, *, allow_date=False):
    """Accept a local date/time without silently dropping seconds or trailing input."""
    if not isinstance(value, str):
        return None
    if allow_date and re.fullmatch(r'\d{4}-\d{2}-\d{2}', value):
        try:
            return date.fromisoformat(value).isoformat()
        except ValueError:
            return None
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?', value):
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    return local_datetime_text(moment)


def clock_label(when):
    return when.strftime('%H:%M:%S' if when.second or when.microsecond else '%H:%M')


def display(value):
    if not value:
        return '无日期'
    when = local_time(value).astimezone(LOCAL_ZONE)
    return f'{when:%m-%d} {clock_label(when)}'


class ScheduleStore:
    def __init__(self,directory,clock=utc_now):
        self.path=Path(directory)/'schedule.sqlite3';self.clock=clock;self.error='';self.revision=0
        self.next_reminder_at = None
        self._run(self._schema,None,write=True)

    @staticmethod
    def _schema(c):
        c.execute('CREATE TABLE IF NOT EXISTS schedule_meta(key TEXT PRIMARY KEY,value TEXT NOT NULL)')
        c.execute('''CREATE TABLE IF NOT EXISTS schedule_items(
            id TEXT PRIMARY KEY,kind TEXT NOT NULL,title TEXT NOT NULL,notes TEXT NOT NULL DEFAULT '',
            start_at TEXT,end_at TEXT,due_at TEXT,remind_before_minutes INTEGER NOT NULL DEFAULT 15,
            repeat_rule TEXT NOT NULL DEFAULT 'none',status TEXT NOT NULL DEFAULT 'open',
            reminded_at TEXT,snooze_until TEXT,source TEXT NOT NULL DEFAULT 'user',source_turn_id TEXT,
            created_at TEXT NOT NULL,updated_at TEXT NOT NULL)''')
        c.execute('CREATE INDEX IF NOT EXISTS schedule_open_time ON schedule_items(status,start_at,due_at)')

    def _run(self,operation,default,*,write=False):
        try:
            self.path.parent.mkdir(parents=True,exist_ok=True)
            with closing(sqlite3.connect(self.path,timeout=3)) as c:
                c.row_factory=sqlite3.Row
                with c:result=operation(c)
            self.error=''
            if write:self.revision+=1
            return result
        except (sqlite3.Error,OSError):
            logging.exception('Schedule database operation failed')
            self.error='本地日程暂时无法读写。';return default

    def add(self,kind,title,*,start_at=None,end_at=None,due_at=None,remind_before_minutes=None,
            repeat_rule='none',notes='',source='user',source_turn_id=None):
        title=' '.join(str(title).split());notes=str(notes).strip()
        if kind not in {'todo','event'} or not 1<=len(title)<=80 or len(notes)>300 or repeat_rule not in {'none','daily','weekly'}:return None
        try:
            start=local_time(start_at);end=local_time(end_at);due=local_time(due_at)
        except (ValueError,TypeError):return None
        if kind=='event' and start is None:return None
        if end and (not start or end<=start):return None
        if kind=='todo' and start:return None
        if kind=='event' and due:return None
        minutes=(15 if kind=='event' else 0) if remind_before_minutes is None else remind_before_minutes
        if type(minutes) is not int or not 0<=minutes<=1440:return None
        start_s=stamp(start) if start else None;end_s=stamp(end) if end else None;due_s=stamp(due) if due else None
        now=stamp(self.clock())
        def save(c):
            existing=c.execute('''SELECT id FROM schedule_items WHERE status='open' AND kind=? AND title=?
                AND start_at IS ? AND due_at IS ?''',(kind,title,start_s,due_s)).fetchone()
            if existing:return existing['id']
            key=uuid4().hex
            c.execute('''INSERT INTO schedule_items VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                (key,kind,title,notes,start_s,end_s,due_s,minutes,repeat_rule,'open',None,None,
                 source,source_turn_id,now,now))
            return key
        return self._run(save,None,write=True)

    def item(self,item_id):
        return self._run(lambda c:dict(row) if (row:=c.execute('SELECT * FROM schedule_items WHERE id=?',(item_id,)).fetchone()) else None,None)

    def items(self,*,status=None,kind=None,start_day=None,end_day=None,limit=300):
        def read(c):
            rows=[dict(r) for r in c.execute('SELECT * FROM schedule_items WHERE (? IS NULL OR status=?) AND (? IS NULL OR kind=?)',
                (status,status,kind,kind))]
            if start_day or end_day:
                rows=[r for r in rows if (day:=datetime.fromisoformat(r['start_at'] or r['due_at']).astimezone(LOCAL_ZONE).date().isoformat() if r['start_at'] or r['due_at'] else None)
                      and (not start_day or day>=start_day) and (not end_day or day<=end_day)]
            rows.sort(key=lambda r:(r['start_at'] or r['due_at'] or '9999',r['created_at']))
            return rows[:max(0,min(1000,int(limit)))]
        return self._run(read,[])

    def checklist_items(self, scope='all'):
        """Return both sections, independently ordered, before the view paginates."""
        where = ''
        args = ()
        if scope in ('today', 'week'):
            day = self.clock().astimezone(LOCAL_ZONE).date()
            start = datetime.combine(day, datetime.min.time(), LOCAL_ZONE)
            end = start + timedelta(days=1 if scope == 'today' else 7)
            # An undated task belongs to its creation day in date-filtered views.
            where = 'WHERE COALESCE(start_at,due_at,created_at) >= ? AND COALESCE(start_at,due_at,created_at) < ?'
            args = (stamp(start), stamp(end))
        elif scope == 'undated':
            where = "WHERE kind='todo' AND due_at IS NULL"
        elif scope == 'done':
            where = "WHERE status='done'"
        sql = f"""SELECT * FROM schedule_items {where}
                  ORDER BY CASE WHEN status='done' THEN updated_at END DESC,
                           COALESCE(start_at,due_at,'9999'), created_at, rowid"""
        return self._run(lambda c: [dict(r) for r in c.execute(sql, args)], [])

    def update(self,item_id,**fields):
        allowed={'title','notes','start_at','end_at','due_at','remind_before_minutes','repeat_rule'}
        if not fields or set(fields)-allowed:return False
        old=self.item(item_id)
        if not old:return False
        merged={key:old[key] for key in allowed};merged.update(fields)
        try:
            title=' '.join(str(merged['title']).split());notes=str(merged['notes']).strip()
            if not 1<=len(title)<=80 or len(notes)>300 or merged['repeat_rule'] not in {'none','daily','weekly'}:return False
            minutes=merged['remind_before_minutes']
            if type(minutes) is not int or not 0<=minutes<=1440:return False
            values={key:stamp(local_time(merged[key])) if merged[key] else None for key in ('start_at','end_at','due_at')}
            if old['kind']=='event' and not values['start_at']:return False
            if values['end_at'] and (not values['start_at'] or values['end_at']<=values['start_at']):return False
        except (ValueError,TypeError):return False
        future=any(values[k]!=old[k] for k in values) and any(v and datetime.fromisoformat(v)>self.clock() for v in values.values())
        def save(c):
            return c.execute('''UPDATE schedule_items SET title=?,notes=?,start_at=?,end_at=?,due_at=?,
                remind_before_minutes=?,repeat_rule=?,reminded_at=CASE WHEN ? THEN NULL ELSE reminded_at END,
                snooze_until=CASE WHEN ? THEN NULL ELSE snooze_until END,updated_at=? WHERE id=?''',
                (title,notes,values['start_at'],values['end_at'],values['due_at'],minutes,merged['repeat_rule'],
                 int(future),int(future),stamp(self.clock()),item_id)).rowcount==1
        return self._run(save,False,write=True)

    def complete(self,item_id):
        old=self.item(item_id)
        if not old or old['status']!='open':return None
        now=stamp(self.clock())
        changed=self._run(lambda c:c.execute("UPDATE schedule_items SET status='done',updated_at=? WHERE id=? AND status='open'",(now,item_id)).rowcount==1,False,write=True)
        if not changed:return None
        target=old['start_at'] or old['due_at']
        if old['repeat_rule'] in _PERIOD and target:
            step=_PERIOD[old['repeat_rule']]
            base_dt=datetime.fromisoformat(target)
            advance=step*max(1, (datetime.fromisoformat(now)-base_dt)//step + 1)
            shift=lambda value:datetime.fromisoformat(value)+advance if value else None
            return self.add(old['kind'],old['title'],start_at=shift(old['start_at']),end_at=shift(old['end_at']),
                due_at=shift(old['due_at']),remind_before_minutes=old['remind_before_minutes'],
                repeat_rule=old['repeat_rule'],notes=old['notes'],source=old['source'],source_turn_id=old['source_turn_id'])
        return item_id

    def acknowledge(self,item_id):
        old=self.item(item_id)
        if not old or old['status']!='open':return None
        if old['repeat_rule'] in {'daily','weekly'} and (old['start_at'] or old['due_at']):
            return self.complete(item_id)
        return item_id

    def open_count(self):
        return self._run(lambda c:int(c.execute("SELECT COUNT(*) FROM schedule_items WHERE status='open'").fetchone()[0]),0)

    def restore(self,snapshot):
        if not isinstance(snapshot,dict) or not snapshot.get('id'):return False
        cols=('id','kind','title','notes','start_at','end_at','due_at','remind_before_minutes',
              'repeat_rule','status','reminded_at','snooze_until','source','source_turn_id','created_at','updated_at')
        values=tuple(snapshot.get(k) for k in cols)
        return self._run(lambda c:c.execute(
            'INSERT OR REPLACE INTO schedule_items VALUES('+','.join('?'*len(cols))+')',values).rowcount>=1,False,write=True)

    def restore_fields(self,item_id,snapshot):
        if not isinstance(snapshot,dict):return False
        def save(c):
            return c.execute('''UPDATE schedule_items SET title=?,notes=?,start_at=?,end_at=?,due_at=?,
                remind_before_minutes=?,repeat_rule=?,status=?,reminded_at=?,snooze_until=?,updated_at=? WHERE id=?''',
                (snapshot['title'],snapshot.get('notes',''),snapshot.get('start_at'),snapshot.get('end_at'),
                 snapshot.get('due_at'),snapshot.get('remind_before_minutes',0),snapshot.get('repeat_rule','none'),
                 snapshot.get('status','open'),snapshot.get('reminded_at'),snapshot.get('snooze_until'),
                 stamp(self.clock()),item_id)).rowcount==1
        return self._run(save,False,write=True)

    def find_by_ref(self,ref):
        query=' '.join(str(ref or '').split())
        if not query:return []
        exact=self.item(query)
        if exact and exact['status']=='open':return [exact]
        open_rows=self.items(status='open')
        low=query.lower()
        prefix=[r for r in open_rows if len(low)>=6 and r['id'].lower().startswith(low)]
        if len(prefix)==1:return prefix
        exact_title=[r for r in open_rows if r['title'].lower()==low]
        if exact_title:return exact_title
        return [r for r in open_rows if low in r['title'].lower() or r['title'].lower() in low]

    def prompt_context(self,now=None,limit=12):
        now_dt=local_time(now or self.clock()).astimezone(LOCAL_ZONE)
        cutoff=(now_dt+timedelta(days=7)).date().isoformat()
        rows=self.items(status='open',limit=60)
        selected=[]
        for r in rows:
            raw=r['start_at'] or r['due_at']
            if raw:
                when=datetime.fromisoformat(raw).astimezone(LOCAL_ZONE)
                if when.date().isoformat()>cutoff:continue
                when_str=f'{when:%Y-%m-%d} {clock_label(when)}'
            else:
                when_str='无时间'
            repeat={'daily':' 每天','weekly':' 每周'}.get(r['repeat_rule'],'')
            kind='日程' if r['kind']=='event' else '待办'
            selected.append(f"- [id:{r['id'][:8]}] {kind} | {when_str}{repeat} | {r['title']}")
            if len(selected)>=limit:break
        return '\n'.join(selected)

    def reopen(self,item_id):return self._run(lambda c:c.execute("UPDATE schedule_items SET status='open',reminded_at=NULL,snooze_until=NULL,updated_at=? WHERE id=?",(stamp(self.clock()),item_id)).rowcount==1,False,write=True)
    def delete(self,item_id):return self._run(lambda c:c.execute('DELETE FROM schedule_items WHERE id=?',(item_id,)).rowcount==1,False,write=True)
    def find_open_by_title(self,query):
        query=' '.join(str(query).split()).lower()
        return [r for r in self.items(status='open') if query and (query in r['title'].lower() or r['title'].lower() in query)]

    @staticmethod
    def _advance_repeat(c, row, now, target, first_alarm, step):
        """Move an unanswered series in place. Ignoring a bubble is not completing a task."""
        periods = max(0, (now - first_alarm) // step)
        # Skip expired occurrences after downtime. A snooze belongs to one occurrence only.
        if now - target - step * periods > _LATE_WINDOW and (periods or not row['snooze_until']):
            periods += 1
        if not periods:
            return row
        shift = step * periods
        changes = {key: stamp(datetime.fromisoformat(row[key]) + shift) if row[key] else None
                   for key in ('start_at', 'end_at', 'due_at')}
        changes.update(reminded_at=None, snooze_until=None, updated_at=stamp(now))
        saved = c.execute("""UPDATE schedule_items SET start_at=:start_at, end_at=:end_at,
            due_at=:due_at, reminded_at=NULL, snooze_until=NULL, updated_at=:updated_at
            WHERE id=:id AND status='open' AND updated_at=:previous AND snooze_until IS :snooze""",
            {**changes, 'id': row['id'], 'previous': row['updated_at'], 'snooze': row['snooze_until']})
        return {**row, **changes} if saved.rowcount else None

    def due_reminders(self, now=None):
        now = local_time(now or self.clock())

        def scan(c):
            due = []
            next_alarm = None
            # The list view's pagination must never hide a scheduled alarm.
            rows = c.execute("""SELECT * FROM schedule_items WHERE status='open' AND
                (snooze_until IS NOT NULL OR ((start_at IS NOT NULL OR due_at IS NOT NULL)
                 AND (reminded_at IS NULL OR repeat_rule IN ('daily','weekly'))))""").fetchall()
            for raw in rows:
                row = dict(raw)
                target = local_time(row['start_at'] or row['due_at'])
                lead = timedelta(minutes=row['remind_before_minutes'])
                step = _PERIOD.get(row['repeat_rule'])
                if target and step:
                    row = self._advance_repeat(c, row, now, target, target - lead, step)
                    if row is None:
                        continue
                    target = local_time(row['start_at'] or row['due_at'])
                if row['snooze_until']:
                    alarm = local_time(row['snooze_until'])
                elif row['reminded_at']:
                    alarm = target - lead + step
                elif target and now - target <= _LATE_WINDOW:
                    alarm = target - lead
                else:
                    continue
                if alarm <= now:
                    due.append(row)
                elif next_alarm is None or alarm < next_alarm:
                    next_alarm = alarm
            due.sort(key=lambda row: (row['start_at'] or row['due_at'] or '9999', row['created_at']))
            return due, next_alarm, c.total_changes

        due, self.next_reminder_at, changed = self._run(scan, ([], None, 0))
        if changed:
            self.revision += 1
        return due

    def mark_reminded(self,item_id,now=None):
        when = stamp(local_time(now or self.clock()))
        return self._run(lambda c:c.execute("""UPDATE schedule_items SET reminded_at=?,snooze_until=NULL
            WHERE id=? AND status='open' AND ((reminded_at IS NULL AND snooze_until IS NULL)
            OR snooze_until<=?)""",(when,item_id,when)).rowcount==1,False,write=True)

    def snooze(self,item_id,minutes=10,now=None):
        if type(minutes) is not int or minutes<1:return False
        until=stamp(local_time(now or self.clock())+timedelta(minutes=minutes))
        return self._run(lambda c:c.execute("UPDATE schedule_items SET snooze_until=? WHERE id=? AND status='open'",(until,item_id)).rowcount==1,False,write=True)

    def format_schedule_summary(self,day_range,now=None):
        today=local_time(now or self.clock()).astimezone(LOCAL_ZONE).date()
        if day_range=='today':start=end=today
        elif day_range=='tomorrow':start=end=today+timedelta(days=1)
        elif day_range=='week':start=today;end=today+timedelta(days=6)
        else:
            try:start=end=date.fromisoformat(day_range)
            except (ValueError,TypeError):return '日期无效。'
        rows=self.items(status='open',start_day=start.isoformat(),end_day=end.isoformat())
        return f'{start.isoformat()}'+(f' 至 {end.isoformat()}' if end!=start else '')+'：\n'+('\n'.join(('日程' if r['kind']=='event' else '待办')+f' {display(r["start_at"] or r["due_at"])} {r["title"]}' for r in rows) if rows else '没有未完成的定时安排。')

    def import_legacy_todos(self,long_memory):
        done=self._run(lambda c:c.execute("SELECT value FROM schedule_meta WHERE key='legacy_imported'").fetchone(),None)
        if done:return 0
        count=0
        for old in long_memory.items('todo','open'):
            if not self.find_open_by_title(old['content']) and self.add('todo',old['content'],source='migrated'):count+=1
        self._run(lambda c:c.execute("INSERT OR REPLACE INTO schedule_meta VALUES('legacy_imported','1')"),None,write=True)
        return count
