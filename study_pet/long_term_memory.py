"""Local, source-linked long-term learning memory with SQLite FTS5 retrieval.

Stores structured facts only: preferences the user confirmed, open questions,
discussed learning points, session notes, short episode digests and todos.
Every item keeps its source IDs, can be edited, resolved or forgotten, and is
never sent anywhere unless the user explicitly attaches it to a chat request.
"""
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import re
import sqlite3
from uuid import uuid4

KINDS = {
    'preference': '学习偏好',
    'open_question': '待解决问题',
    'learning_point': '讨论要点',
    'note': '学习自评',
    'episode': '学习片段',
    'todo': '学习待办',
}
STATUSES = {'active', 'open', 'resolved', 'done'}
_DEFAULT_STATUS = {'open_question': 'open', 'todo': 'open'}
_RESOLVE_WORDS = ('已解决', '解决了', '搞懂', '弄懂', '弄明白', '明白了', '想通', '会了', '已掌握')
_EPISODE_DAYS = 120
_ROW_LIMIT = 1500
_SPLIT = re.compile(r'[\s,，。.!！?？;；:：、()（）\[\]【】"“”\'‘’/\\|<>《》\-—_+=*#]+')


def _utc_now():
    return datetime.now(timezone.utc)


def _normalize(text):
    return re.sub(r'\s+', '', str(text)).lower()


def _terms(query, limit=8):
    """Split free text into FTS-safe phrases; trigram needs >= 3 characters."""
    terms = []
    for chunk in _SPLIT.split(str(query or '')):
        chunk = chunk.strip()
        if not chunk:
            continue
        if len(chunk) <= 12:
            terms.append(chunk)
        else:
            # Long Chinese runs: sample overlapping windows so a partial match still hits.
            terms.extend(chunk[i:i + 6] for i in range(0, len(chunk) - 2, 4))
    seen = []
    for term in terms:
        if term not in seen:
            seen.append(term)
    return seen[:limit]


class LongTermMemory:
    def __init__(self, directory, clock=_utc_now):
        self.path = Path(directory) / 'long_term_memory.sqlite3'
        self.clock = clock
        self.error = ''
        self.revision = 0
        self._run(self._schema, None, write=True)

    @staticmethod
    def _schema(conn):
        conn.executescript('''
            CREATE TABLE IF NOT EXISTS settings(id INTEGER PRIMARY KEY CHECK(id=1), enabled INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS items(
                id TEXT PRIMARY KEY, kind TEXT NOT NULL, topic TEXT NOT NULL DEFAULT '',
                content TEXT NOT NULL, norm TEXT NOT NULL, status TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT '', source_ids TEXT NOT NULL DEFAULT '[]',
                hits INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
            CREATE UNIQUE INDEX IF NOT EXISTS items_unique ON items(kind, norm);
            CREATE INDEX IF NOT EXISTS items_kind ON items(kind, status, updated_at);
            CREATE VIRTUAL TABLE IF NOT EXISTS items_fts USING fts5(item_id UNINDEXED, topic, content, tokenize='trigram');
        ''')

    def _run(self, operation, default, *, write=False):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=3)) as conn:
                conn.row_factory = sqlite3.Row
                if write:
                    conn.execute('PRAGMA secure_delete=ON')
                with conn:
                    result = operation(conn)
            self.error = ''
            if write:
                self.revision += 1
            return result
        except (OSError, sqlite3.Error):
            logging.exception('Could not read or write long-term memory')
            self.error = '长期记忆暂时无法读写，请检查本地应用数据目录。'
            return default

    def _stamp(self):
        return self.clock().astimezone(timezone.utc).isoformat(timespec='microseconds')

    # ----- settings -------------------------------------------------------------
    @property
    def enabled(self):
        def read(conn):
            row = conn.execute('SELECT enabled FROM settings WHERE id=1').fetchone()
            return True if row is None else bool(row['enabled'])
        return self._run(read, False)

    def set_enabled(self, enabled):
        return self._run(lambda c: c.execute('''INSERT INTO settings VALUES(1, ?)
            ON CONFLICT(id) DO UPDATE SET enabled=excluded.enabled''', (int(bool(enabled)),)) and True,
            False, write=True)

    # ----- writes ---------------------------------------------------------------
    def remember(self, kind, content, *, topic='', source='user', source_ids=(), status=None, force=False):
        """Insert or merge a fact. Duplicates (same kind and normalized text) are merged."""
        if kind not in KINDS:
            return None
        content = ' '.join(str(content or '').split())[:400]
        topic = ' '.join(str(topic or '').split())[:80]
        if len(content) < 2:
            return None
        status = status or _DEFAULT_STATUS.get(kind, 'active')
        if status not in STATUSES:
            return None
        norm = _normalize(content)
        now = self._stamp()
        ids = [str(i) for i in source_ids if i] or [f'{source}:{uuid4().hex}']

        def apply(conn):
            if not force and kind != 'todo' and not self._enabled(conn):
                return None
            row = conn.execute('SELECT * FROM items WHERE kind=? AND norm=?', (kind, norm)).fetchone()
            if row:
                try:
                    existing_ids = json.loads(row['source_ids'])
                    if not isinstance(existing_ids, list):
                        existing_ids = []
                except (TypeError, ValueError):
                    existing_ids = []
                merged = list(dict.fromkeys(existing_ids + ids))[-20:]
                # Automatic re-extraction never reopens what the user already resolved.
                new_status = row['status'] if source != 'user' and row['status'] in {'resolved', 'done'} else status
                conn.execute("UPDATE items SET hits=hits+1, updated_at=?, source_ids=?, status=?, topic=CASE WHEN ?!='' THEN ? ELSE topic END WHERE id=?",
                             (now, json.dumps(merged), new_status, topic, topic, row['id']))
                return row['id']
            identifier = uuid4().hex
            conn.execute('INSERT INTO items VALUES(?,?,?,?,?,?,?,?,1,?,?)',
                         (identifier, kind, topic, content, norm, status, source, json.dumps(ids[-20:]), now, now))
            conn.execute('INSERT INTO items_fts(item_id, topic, content) VALUES(?,?,?)', (identifier, topic, content))
            self._prune(conn)
            return identifier

        return self._run(apply, None, write=True)

    @staticmethod
    def _enabled(conn):
        row = conn.execute('SELECT enabled FROM settings WHERE id=1').fetchone()
        return True if row is None else bool(row['enabled'])

    def _prune(self, conn):
        cutoff = (self.clock() - timedelta(days=_EPISODE_DAYS)).astimezone(timezone.utc).isoformat(timespec='microseconds')
        stale = [r['id'] for r in conn.execute("SELECT id FROM items WHERE kind='episode' AND updated_at<?", (cutoff,))]
        overflow = [r['id'] for r in conn.execute('''SELECT id FROM items WHERE kind NOT IN ('preference','todo')
            ORDER BY updated_at DESC LIMIT -1 OFFSET ?''', (_ROW_LIMIT,))]
        for identifier in set(stale + overflow):
            conn.execute('DELETE FROM items WHERE id=?', (identifier,))
            conn.execute('DELETE FROM items_fts WHERE item_id=?', (identifier,))

    def set_status(self, identifier, status):
        if status not in STATUSES:
            return False
        return self._run(lambda c: c.execute('UPDATE items SET status=?, updated_at=? WHERE id=?',
                                             (status, self._stamp(), identifier)).rowcount == 1, False, write=True)

    def edit(self, identifier, content):
        content = ' '.join(str(content or '').split())[:400]
        if len(content) < 2:
            return False

        def apply(conn):
            try:
                changed = conn.execute('UPDATE items SET content=?, norm=?, updated_at=? WHERE id=?',
                                       (content, _normalize(content), self._stamp(), identifier)).rowcount == 1
            except sqlite3.IntegrityError:
                return False
            if changed:
                conn.execute('UPDATE items_fts SET content=? WHERE item_id=?', (content, identifier))
            return changed
        return self._run(apply, False, write=True)

    def forget(self, identifier):
        def apply(conn):
            conn.execute('DELETE FROM items_fts WHERE item_id=?', (identifier,))
            return conn.execute('DELETE FROM items WHERE id=?', (identifier,)).rowcount == 1
        return self._run(apply, False, write=True)

    def clear(self, *, keep_todos=True):
        def apply(conn):
            where = "WHERE kind!='todo'" if keep_todos else ''
            ids = [r['id'] for r in conn.execute('SELECT id FROM items ' + where)]
            for identifier in ids:
                conn.execute('DELETE FROM items_fts WHERE item_id=?', (identifier,))
            conn.execute('DELETE FROM items ' + where)
            return True
        return self._run(apply, False, write=True)

    # ----- reads ----------------------------------------------------------------
    def items(self, kind=None, status=None, limit=200):
        clauses, args = [], []
        if kind:
            clauses.append('kind=?'); args.append(kind)
        if status:
            clauses.append('status=?'); args.append(status)
        where = ' WHERE ' + ' AND '.join(clauses) if clauses else ''
        return self._run(lambda c: [self._row(r) for r in c.execute(
            'SELECT * FROM items' + where + ' ORDER BY updated_at DESC LIMIT ?', [*args, int(limit)])], [])

    @staticmethod
    def _row(row):
        item = dict(row)
        item.pop('norm', None)
        try:
            parsed = json.loads(item['source_ids'])
            item['source_ids'] = parsed if isinstance(parsed, list) else []
        except (TypeError, ValueError):
            item['source_ids'] = []
        return item

    def item(self, identifier):
        return self._run(lambda c: (self._row(r) if (r := c.execute('SELECT * FROM items WHERE id=?', (identifier,)).fetchone()) else None), None)

    def search(self, query, *, kinds=None, status=None, limit=5):
        terms = _terms(query)
        if not terms:
            return []
        long_terms = [t for t in terms if len(t) >= 3]
        short_terms = [t for t in terms if len(t) < 3]

        def read(conn):
            scores = {}
            if long_terms:
                expression = ' OR '.join('"' + t.replace('"', '""') + '"' for t in long_terms)
                for row in conn.execute('SELECT item_id, bm25(items_fts) AS rank FROM items_fts WHERE items_fts MATCH ? LIMIT 60',
                                        (expression,)):
                    scores[row['item_id']] = scores.get(row['item_id'], 0.) + (-row['rank'] + 1.)
            for term in short_terms:
                cleaned = term.replace('%', '').replace('_', '')
                if not cleaned:
                    continue
                pattern = '%' + cleaned + '%'
                for row in conn.execute('SELECT id FROM items WHERE content LIKE ? OR topic LIKE ? LIMIT 60', (pattern, pattern)):
                    scores[row['id']] = scores.get(row['id'], 0.) + .6
            if not scores:
                return []
            rows = [self._row(r) for r in conn.execute(
                'SELECT * FROM items WHERE id IN (%s)' % ','.join('?' * len(scores)), list(scores))]
            result = []
            now = self.clock()
            for item in rows:
                if kinds and item['kind'] not in kinds:
                    continue
                if status and item['status'] not in (status if isinstance(status, (set, tuple, list)) else {status}):
                    continue
                age_days = max(0., (now - datetime.fromisoformat(item['updated_at'])).total_seconds() / 86400)
                item['score'] = scores[item['id']] * (1. / (1. + age_days / 30.)) * (1. + min(5, item['hits']) * .1)
                result.append(item)
            result.sort(key=lambda i: i['score'], reverse=True)
            return result[:limit]

        return self._run(read, [])

    # ----- consolidation ("reflection") -----------------------------------------
    def consolidate_session(self, facts, ai_data=None):
        """Merge a finished round's facts into memory; returns number of touched items."""
        if not isinstance(facts, dict) or not self.enabled:
            return 0
        tasks = facts.get('tasks') or []
        topic = tasks[0]['task'] if tasks else ''
        session = facts.get('target') if facts.get('scope') == 'session' else ''
        touched = 0
        notes = [n.get('text', '') for n in facts.get('notes', []) if n.get('text')]
        for note in notes:
            touched += bool(self.remember('note', note, topic=topic, source='session_note', source_ids=[session]))
        if facts.get('self_tag') == '有卡点待续' or any(
                word in note for note in notes for word in ('卡点', '还没搞懂', '下次继续', '下一步', '待解决')):
            question = notes[-1] if notes else topic
            if question:
                touched += bool(self.remember('open_question', question, topic=topic,
                                              source='session_note', source_ids=[session]))
        complete = [t for t in facts.get('chats', []) if t.get('status') == 'complete']
        for turn in complete[-3:]:
            # Older summaries may contain raw questions. Never copy them into memory.
            category = '计划拆解' if turn.get('question') == '计划拆解' else '学习问答'
            touched += bool(self.remember('episode', f'{topic} · {category}', topic=topic,
                                          source='chat', source_ids=[turn.get('id')]))
        if facts.get('study_seconds'):
            minutes = int(facts['study_seconds'] // 60)
            behaviors = facts.get('behaviors') or {}
            stuck = behaviors.get('confused', {}).get('count', 0)
            drift = behaviors.get('distracted', {}).get('count', 0)
            digest = f'学习“{topic or "未命名任务"}”约{minutes}分钟' + (f'，疑似卡壳{stuck}段' if stuck else '') + (f'，注意力偏移{drift}段' if drift else '')
            touched += bool(self.remember('episode', digest, topic=topic, source='session', source_ids=[session]))
        if isinstance(ai_data, dict):
            for item in ai_data.get('open_questions', [])[:4]:
                touched += bool(self.remember('open_question', item['text'], topic=topic, source='ai_summary', source_ids=item.get('turn_ids', [])))
            for item in ai_data.get('learning_points', [])[:4]:
                touched += bool(self.remember('learning_point', item['text'], topic=topic, source='ai_summary', source_ids=item.get('turn_ids', [])))
        touched += self.reflect(topic, notes)
        return touched

    def reflect(self, topic='', notes=()):
        """Resolve open questions that the user's own notes say are now understood."""
        resolved = 0
        for note in notes:
            if not any(word in note for word in _RESOLVE_WORDS):
                continue
            for item in self.search(note, kinds={'open_question'}, status='open', limit=3):
                if item['score'] >= 1.0 and (not topic or not item['topic'] or item['topic'] == topic or item['score'] >= 2.):
                    resolved += bool(self.set_status(item['id'], 'resolved'))
        return resolved

    # ----- recall ---------------------------------------------------------------
    def recall_for_task(self, task, limit=2):
        if not self.enabled or not str(task or '').strip():
            return []
        found = self.search(task, kinds={'open_question', 'todo'}, status='open', limit=limit)
        if not found:
            # Exact same task title: show its open questions even without lexical overlap.
            found = [i for i in self.items('open_question', 'open', 50) if i['topic'] == str(task).strip()][:limit]
        return found

    def supersede(self, kind, old_pattern, new_content, *, topic='', source='auto_memory'):
        """Replace any conflicting active memory matching old_pattern with new_content."""
        if kind not in KINDS or not self.enabled:
            return None
        key = _normalize(old_pattern)
        target_status = _DEFAULT_STATUS.get(kind, 'active')
        if len(key) >= 2:
            for item in self.items(kind, target_status, 50):
                item_norm = _normalize(item['content'])
                if key == item_norm or key in item_norm or item_norm in key:
                    self.forget(item['id'])
        return self.remember(kind, new_content, topic=topic, source=source)

    def prompt_context(self, query='', task='', limit=4):
        if not self.enabled:
            return ''
        lines = []
        prefs = self.items('preference', 'active', 8)
        if prefs:
            lines.append('用户偏好：' + '；'.join(p['content'] for p in prefs))
        related = []
        seen_ids = set()
        for item in self.search(f'{task} {query}', kinds={'open_question', 'learning_point', 'note', 'episode'},
                                status={'open', 'active'}, limit=limit):
            seen_ids.add(item['id'])
            label = KINDS[item['kind']]
            day = item['updated_at'][:10]
            related.append(f'- [{label} · {day}] {item["content"]}')
        if len(related) < 2:
            for item in self.items('open_question', 'open', 2):
                if item['id'] in seen_ids:
                    continue
                day = item['updated_at'][:10]
                related.append(f'- [待解决问题 · {day}] {item["content"]}')
                if len(related) >= 2:
                    break
        if related:
            lines.append('相关的过往记忆：\n' + '\n'.join(related))
        text = '\n'.join(lines)
        return text[:800]
