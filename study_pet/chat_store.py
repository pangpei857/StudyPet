"""Local conversations and editable learning plans; no API credentials."""
from contextlib import closing
from collections import OrderedDict

# Share only live text across views in this process. Never bind it to SQL.
_LIVE_TURNS = OrderedDict()
import json
import logging
from pathlib import Path
import sqlite3
from uuid import uuid4
from .history import stamp,utc_now
from .chat_core import parse_plan


class ChatStore:
    def __init__(self,directory,*,recover_pending=True):
        self.path=Path(directory)/'chat_history.sqlite3';self.error=''
        self._run(lambda c:c.executescript('''
          CREATE TABLE IF NOT EXISTS conversations(id TEXT PRIMARY KEY,title TEXT NOT NULL,created_at TEXT NOT NULL,updated_at TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS turns(id TEXT PRIMARY KEY,conversation_id TEXT NOT NULL REFERENCES conversations(id),
            user_text TEXT NOT NULL,answer TEXT NOT NULL DEFAULT '',status TEXT NOT NULL,purpose TEXT NOT NULL,
            model TEXT NOT NULL,created_at TEXT NOT NULL,updated_at TEXT NOT NULL,error TEXT NOT NULL DEFAULT '');
          CREATE INDEX IF NOT EXISTS turns_conversation ON turns(conversation_id,created_at);
          CREATE TABLE IF NOT EXISTS plans(turn_id TEXT PRIMARY KEY REFERENCES turns(id),data TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS applied_actions(turn_id TEXT NOT NULL REFERENCES turns(id),
            action_index INTEGER NOT NULL,PRIMARY KEY(turn_id,action_index));
        '''))
        def migrate(c):
            columns={r[1] for r in c.execute('PRAGMA table_info(turns)')}
            if 'session_id' not in columns:c.execute('ALTER TABLE turns ADD COLUMN session_id TEXT')
            if 'context_snapshot' not in columns:c.execute("ALTER TABLE turns ADD COLUMN context_snapshot TEXT NOT NULL DEFAULT '{}'")
            c.execute('CREATE INDEX IF NOT EXISTS turns_session ON turns(session_id,created_at)')
            if recover_pending:c.execute("UPDATE turns SET status='stopped',error='上次生成中断' WHERE status='pending'")
        self._run(migrate)

    def _run(self,operation,default=None):
        try:
            self.path.parent.mkdir(parents=True,exist_ok=True)
            with closing(sqlite3.connect(self.path,timeout=3)) as conn:
                conn.row_factory=sqlite3.Row;conn.execute('PRAGMA foreign_keys=ON')
                with conn:result=operation(conn)
            self.error='';return result
        except (sqlite3.Error,OSError):
            logging.exception('Could not save local chat history')
            self.error='对话记录暂时无法读写，请检查本地应用数据目录。';return default

    def new_conversation(self,title):
        identifier=uuid4().hex;now=stamp(utc_now())
        def apply(conn):
            conn.execute('INSERT INTO conversations VALUES(?,?,?,?)',(identifier,'学习对话 '+now[:16],now,now));return identifier
        return self._run(apply)

    def conversations(self):
        return self._run(lambda c:[dict(row) for row in c.execute('SELECT * FROM conversations ORDER BY updated_at DESC LIMIT 100')],[])

    def _live(self, row):
        turn = dict(row)
        turn.update(_LIVE_TURNS.get((self.path, turn['id']), {}))
        return turn

    def turns(self,conversation_id,limit=300):
        def read(conn):
            rows=conn.execute('SELECT * FROM turns WHERE conversation_id=? ORDER BY created_at DESC,rowid DESC LIMIT ?',(conversation_id,limit)).fetchall()
            return [self._live(row) for row in reversed(rows)]
        return self._run(read,[])

    def start_turn(self,conversation_id,text,purpose,model,session_id=None,context_snapshot=None):
        identifier=uuid4().hex;now=stamp(utc_now())
        context=context_snapshot if isinstance(context_snapshot,dict) else {}
        context={k:context[k] for k in ('task','state','kind','planned_minutes','remaining_seconds') if k in context}
        def apply(conn):
            conn.execute('INSERT INTO turns(id,conversation_id,user_text,status,purpose,model,created_at,updated_at,session_id,context_snapshot) VALUES(?,?,?,?,?,?,?,?,?,?)',
                (identifier,conversation_id,'','pending',purpose,model,now,now,str(session_id) if session_id else None,json.dumps(context,ensure_ascii=False)))
            conn.execute('UPDATE conversations SET updated_at=? WHERE id=?',(now,conversation_id));return identifier
        result = self._run(apply)
        if result:
            _LIVE_TURNS[self.path, identifier] = {'user_text': text}
            while len(_LIVE_TURNS) > 300:
                _LIVE_TURNS.popitem(last=False)
        return result

    def related_turns(self,session_id=None,start=None,end=None):
        clauses=[];args=[]
        for expression,value in [('session_id=?',session_id),('created_at>=?',start),('created_at<?',end)]:
            if value is not None:clauses.append(expression);args.append(value)
        if not clauses:return []
        return self._run(lambda c:[self._live(r) for r in c.execute('SELECT * FROM turns WHERE '+
            ' AND '.join(clauses)+' ORDER BY created_at,id',args)],[])

    def update_turn(self,identifier,answer,status,error=''):
        now=stamp(utc_now())
        def apply(conn):
            conn.execute('UPDATE turns SET answer=?,status=?,error=?,updated_at=? WHERE id=?',('',status,'生成中断' if error else '',now,identifier))
            conn.execute('UPDATE conversations SET updated_at=? WHERE id=(SELECT conversation_id FROM turns WHERE id=?)',(now,identifier))
            return True
        saved = self._run(apply,False)
        if saved and (self.path, identifier) in _LIVE_TURNS:
            _LIVE_TURNS[self.path, identifier].update(answer=answer, error=error)
        return saved

    def save_plan(self,turn_id,plan):
        plan=parse_plan(json.dumps(plan,ensure_ascii=False))
        def apply(conn):
            conn.execute('INSERT INTO plans VALUES(?,?) ON CONFLICT(turn_id) DO UPDATE SET data=excluded.data',
                (turn_id,json.dumps(plan,ensure_ascii=False)));return True
        return self._run(apply,False)

    def mark_action_applied(self,turn_id,index):
        def apply(conn):
            conn.execute('INSERT OR IGNORE INTO applied_actions VALUES(?,?)',(turn_id,index))
            return True
        return self._run(apply,False)

    def applied_actions(self,turn_id):
        return self._run(lambda c:{row[0] for row in c.execute(
            'SELECT action_index FROM applied_actions WHERE turn_id=?',(turn_id,))},set())

    def latest_plan(self,conversation_id):
        def read(conn):
            row=conn.execute('''SELECT p.turn_id,p.data FROM plans p JOIN turns t ON t.id=p.turn_id
                WHERE t.conversation_id=? ORDER BY t.created_at DESC,t.rowid DESC LIMIT 1''',(conversation_id,)).fetchone()
            if row:
                try:
                    return row['turn_id'],json.loads(row['data'])
                except (TypeError,ValueError):
                    return None
        return self._run(read)
