"""Local-first summaries; remote generation only follows an explicit user action."""
from pathlib import Path
from PySide6.QtCore import QObject,Signal,QUrl
from PySide6.QtGui import QDesktopServices

from .chat_core import ChatConfig,is_local_endpoint,redact_context
from .chat_network import ChatClient
from .chat_store import ChatStore
from .history import local_day
from .secrets import KeyVault
from .summary_core import export_session_markdown,build_facts,local_summary,summary_messages,parse_ai_summary,ai_summary_text


class SummaryService(QObject):
    updated=Signal(str,str)
    status_changed=Signal(str)

    def __init__(self,store,parent=None,client=None):
        super().__init__(parent);self.store=store;self.history=store.history
        # Reading a summary must not mark a live ChatPanel's pending answer as interrupted.
        self.chats=ChatStore(store.path.parent,recover_pending=False)
        self.client=client if client is not None else ChatClient(self)
        self.client.completed.connect(self._completed);self.client.failed.connect(self._failed)
        self.client.stopped.connect(lambda _:self._failed('生成已停止，已保留本地统计版。'))
        self._request=None
        self.cue_context = None
        self._exports = {}
        self.memory=None  # Optional LongTermMemory; consolidates finished rounds.

    @property
    def output_dir(self):
        custom = self.store.get('summary_directory', '')
        return Path(custom) if isinstance(custom, str) and custom else self.store.path.parent / 'summaries'

    def export(self, record):
        if not record or record['scope'] != 'session':
            return None
        try:
            return export_session_markdown(record, self.output_dir)
        except (OSError, ValueError):
            self.status_changed.emit('学习记录已保留。无法写入 Markdown，请检查总结目录或关闭占用文件的程序。')
            return None

    def open_report(self, target, folder=False):
        path = self.export(self.ensure_session(target))
        if not path:
            return False
        opened = QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent if folder else path)))
        if not opened:
            self.status_changed.emit('无法打开文件。请检查系统的 Markdown 默认应用。')
        return opened

    def save_assessment(self, target, tag, note):
        if not self.history.save_assessment(target, tag, note):
            self.status_changed.emit('未能保存自评，请检查本地数据目录。')
            return False
        record = self.ensure_session(target)
        self.consolidate(target)
        self.updated.emit('session', target)
        return bool(record)

    def ensure(self,scope,target):
        facts=build_facts(self.history,self.chats,scope,str(target))
        if facts is None:return None
        self.history.save_learning_summary(scope,str(target),facts,local_summary(facts))
        result=self.history.learning_summary(scope,str(target))
        if result and scope == 'session' and facts['tasks'][0]['status'] not in {'running','paused'}:
            signature = (self.output_dir, result['facts_hash'], result['ai_status'], result['ai_text'])
            if self._exports.get(target) != signature and self.export(result):
                self._exports[target] = signature
        return result

    def consolidate(self,session_id,ai_data=None):
        """Merge a finished round into long-term memory (idempotent through dedupe)."""
        if self.memory is None:return 0
        row=self.history.session(session_id)
        if not row or row['kind']!='focus' or row['status'] in {'running','paused'}:return 0
        facts=build_facts(self.history,self.chats,'session',str(session_id))
        return self.memory.consolidate_session(facts,ai_data) if facts else 0

    def ensure_session(self,session_id):return self.ensure('session',session_id)

    def refresh_daily(self,day=None):return self.ensure('day',day or local_day(self.history.clock()))

    def request_ai(self,scope,target,*,consent=False):
        if self.store.get('model_privacy')=='rules':
            self.status_changed.emit('纯规则模式已保留本地报告。使用 AI 复盘请先在陪伴设置选择模型。')
            return False
        if not consent:
            self.status_changed.emit('勾选发送选中记录的文字与统计后，再生成 AI 复盘。');return False
        if self.client.busy:
            self.status_changed.emit('正在生成另一份复盘，请等待完成。');return False
        record=self.ensure(scope,str(target))
        if not record:return False
        config=ChatConfig.from_dict(self.store.get('chat',{}));config.thinking=False
        try:
            config.validate();vault=KeyVault(self.store.path.parent);key=vault.load(config.base_url)
            if not key and not is_local_endpoint(config.base_url):
                raise ValueError(vault.error or '请先在学习对话的模型配置中保存 API Key，或切换到本地模型。')
            facts = record['facts']
            if is_local_endpoint(config.base_url):
                # Only a consented local review can read live conversation text.
                live = self.chats.related_turns(session_id=target) if scope=='session' else self.chats.related_turns(
                    **dict(zip(('start','end'),self.history._utc_range(target,target))))
                turns = {t['id']:t for t in live if t['status']=='complete' and t['answer']}
                facts = dict(facts, chats=[dict(t,question=turns[t['id']]['user_text'][:2000],
                    answer=turns[t['id']]['answer'][:4000]) if t['id'] in turns else t for t in facts['chats']])
            else:
                facts = dict(facts, tasks=[{'task':redact_context(t['task'])[:120], 'status':t['status']}
                                          for t in facts['tasks']],
                             notes=[{'text':redact_context(n['text'])[:300]} for n in facts['notes']],
                             chats=[{k:t[k] for k in ('id','question','answer','status')} for t in facts['chats']])
            messages,ids=summary_messages(facts)
            if self.cue_context and scope == 'session':
                cues = self.cue_context(str(target))
                if cues:
                    messages[0]['content'] += '\n近期线索仅作背景，不诊断或推断情绪：' + cues[:180]
            self._request=(scope,str(target),record['facts_hash'],ids,config.model)
            self.history.save_ai_summary(scope,str(target),record['facts_hash'],status='pending',model=config.model)
            if not self.client.start(config,key,messages,purpose='summary'):
                self._failed('复盘请求未启动，已保留本地统计版。');return False
        except ValueError as error:
            self._failed(str(error));return False
        self.status_changed.emit('正在生成复盘；本地统计版已保存。')
        self.updated.emit(scope,str(target));return True

    def _completed(self,answer,reason):
        if self._request is None:return
        scope,target,digest,ids,model=self._request
        try:
            if reason not in {'stop',''}:raise ValueError('模型复盘未完整返回，已保留本地统计版。')
            data=parse_ai_summary(answer,ids)
            # A late answer may not overwrite a newer facts snapshot after a correction.
            self.ensure(scope,target)
            accepted=self.history.save_ai_summary(scope,target,digest,ai_summary_text(data),model=model)
            if accepted and scope=='session':
                self.consolidate(target,data)
                self.ensure_session(target)
            message='AI 复盘已保存。' if accepted else '记录已更新，本次旧复盘未覆盖最新统计；可重新生成。'
            self._request=None;self.status_changed.emit(message);self.updated.emit(scope,target)
        except ValueError as error:self._failed(str(error))

    def _failed(self,message):
        if self._request is not None:
            scope,target,digest,_,model=self._request;self._request=None
            self.history.save_ai_summary(scope,target,digest,status='failed',error='生成未完成，请重试。',model=model)
            self.updated.emit(scope,target)
        self.status_changed.emit(str(message))

    def shutdown(self):
        if self.client.busy:self.client.stop()
