"""Local editor for speaking-style persona profile and source-linked long-term memories."""
import re
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .long_term_memory import KINDS
from .persona_profile import EMOJI_LABELS, STYLE_PRESETS, VERBOSITY_LABELS


def _split_items(text):
    return [part.strip() for part in re.split(r'[;；\n]+', str(text or '')) if part.strip()]


class MemoryPanel(QWidget):
    persona_changed = Signal()
    memory_erased = Signal()
    memory_changed = Signal()

    def __init__(self, memory, persona=None):
        super().__init__()
        self.memory = memory
        self.persona = persona
        self.setObjectName('panel')
        self.setWindowTitle('长期记忆与说话风格')
        self.resize(900, 620)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(12)

        if self.persona is not None:
            box = QFrame()
            box.setObjectName('card')
            box_layout = QVBoxLayout(box)
            box_layout.setContentsMargins(18, 14, 18, 14)
            box_layout.setSpacing(10)
            head = QHBoxLayout()
            sec_title = QLabel('猫咪画像与说话方式')
            sec_title.setObjectName('sectionTitle')
            head.addWidget(sec_title)
            sec_sub = QLabel('实时影响 DeepSeek 回复与桌宠气泡')
            sec_sub.setObjectName('muted')
            head.addWidget(sec_sub)
            head.addStretch()
            box_layout.addLayout(head)

            form = QFormLayout()
            form.setContentsMargins(0, 0, 0, 0)
            form.setSpacing(9)
            row1 = QHBoxLayout()
            row1.setSpacing(8)
            self.name_edit = QLineEdit()
            self.name_edit.setMaxLength(24)
            self.name_edit.setPlaceholderText('怎么称呼你？比如：阿伟')
            row1.addWidget(self.name_edit, 1)

            self.style_combo = QComboBox()
            for key, (label, _) in STYLE_PRESETS.items():
                self.style_combo.addItem(label, key)
            row1.addWidget(QLabel('风格'))
            row1.addWidget(self.style_combo)

            self.verbosity_combo = QComboBox()
            for key, (label, _) in VERBOSITY_LABELS.items():
                self.verbosity_combo.addItem(label, key)
            row1.addWidget(QLabel('篇幅'))
            row1.addWidget(self.verbosity_combo)

            self.emoji_combo = QComboBox()
            for key, (label, _) in EMOJI_LABELS.items():
                self.emoji_combo.addItem(label, key)
            row1.addWidget(QLabel('表情'))
            row1.addWidget(self.emoji_combo)
            form.addRow('称呼与语气', row1)

            self.tone_edit = QLineEdit()
            self.tone_edit.setPlaceholderText('用分号分隔，例如：先给结论再展开；像工位同事一样聊，别太官方')
            form.addRow('说话细则', self.tone_edit)

            self.facts_edit = QLineEdit()
            self.facts_edit.setPlaceholderText('常驻个人背景与喜好，用分号分隔，例如：平时写Python；爱喝美式不加糖')
            form.addRow('记住的关于你', self.facts_edit)

            self.avoids_edit = QLineEdit()
            self.avoids_edit.setPlaceholderText('不喜欢的表达方式，用分号分隔，例如：不要长篇鸡汤；少用感叹号')
            form.addRow('避雷项', self.avoids_edit)

            ctrl = QHBoxLayout()
            ctrl.setSpacing(8)
            self.auto_learn_check = QCheckBox('平时闲聊自动提炼长期记忆与说话风格')
            self.auto_learn_check.toggled.connect(self._toggle_auto_learn)
            ctrl.addWidget(self.auto_learn_check)
            ctrl.addStretch()
            self.save_persona_button = QPushButton('保存画像与风格')
            self.save_persona_button.setObjectName('primary')
            self.save_persona_button.setCursor(Qt.CursorShape.PointingHandCursor)
            self.save_persona_button.clicked.connect(self.save_persona)
            ctrl.addWidget(self.save_persona_button)
            self.reset_style_button = QPushButton('恢复默认风格')
            self.reset_style_button.setCursor(Qt.CursorShape.PointingHandCursor)
            self.reset_style_button.clicked.connect(self.reset_style)
            ctrl.addWidget(self.reset_style_button)
            form.addRow('', ctrl)
            self.persona_status = QLabel('')
            self.persona_status.setObjectName('muted')
            form.addRow('', self.persona_status)
            box_layout.addLayout(form)
            layout.addWidget(box)

        mem_card = QFrame()
        mem_card.setObjectName('card')
        mem_layout = QVBoxLayout(mem_card)
        mem_layout.setContentsMargins(18, 14, 18, 14)
        mem_layout.setSpacing(10)

        top = QHBoxLayout()
        top.setSpacing(10)
        mem_heading = QLabel('长期学习记忆')
        mem_heading.setObjectName('sectionTitle')
        top.addWidget(mem_heading)
        self.enabled = QCheckBox('启用长期记忆')
        self.enabled.setChecked(memory.enabled)
        self.enabled.toggled.connect(self.toggle_enabled)
        top.addWidget(self.enabled)
        top.addStretch()
        self.filter = QComboBox()
        self.filter.addItem('全部类型', None)
        for kind, label in KINDS.items():
            self.filter.addItem(label, kind)
        self.filter.currentIndexChanged.connect(self.refresh_data)
        top.addWidget(self.filter)
        refresh = QPushButton('刷新')
        refresh.setCursor(Qt.CursorShape.PointingHandCursor)
        refresh.clicked.connect(self.refresh_data)
        top.addWidget(refresh)
        mem_layout.addLayout(top)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(['类型', '主题', '内容', '状态', '更新时间', '来源'])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setMinimumHeight(140)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(34)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, 86)
        self.table.setColumnWidth(1, 96)
        self.table.setColumnWidth(3, 72)
        self.table.setColumnWidth(4, 134)
        self.table.setColumnWidth(5, 86)
        mem_layout.addWidget(self.table, 1)

        add = QHBoxLayout()
        add.setSpacing(8)
        self.new_preference = QLineEdit()
        self.new_preference.setPlaceholderText('输入你确认的学习偏好，回车或点击添加…')
        self.new_preference.returnPressed.connect(self.add_preference)
        add.addWidget(self.new_preference, 1)
        button = QPushButton('新增偏好')
        button.setObjectName('primary')
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.clicked.connect(self.add_preference)
        add.addWidget(button)
        mem_layout.addLayout(add)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        for label, callback in [
            ('编辑所选', self.edit_selected),
            ('标记已解决/完成', self.resolve_selected),
            ('恢复未解决', self.reopen_selected),
            ('删除所选', self.delete_selected),
            ('清空记忆', self.clear_memory),
        ]:
            button = QPushButton(label)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(callback)
            actions.addWidget(button)
        actions.addStretch()
        mem_layout.addLayout(actions)
        layout.addWidget(mem_card, 1)

        note = QLabel('所有画像与记忆仅保存在本机。聊天时可直接对猫咪说“以后叫我… / 说话简短幽默点”，也可随时在此编辑或清空。')
        note.setObjectName('muted')
        note.setWordWrap(True)
        layout.addWidget(note)
        self.refresh_data()

    def _toggle_auto_learn(self, enabled):
        if self.persona is not None:
            self.persona.set_auto_learn(enabled)

    def refresh_persona(self):
        if self.persona is None:
            return
        d = self.persona.data
        self.name_edit.setText(d['user_name'])
        self.style_combo.setCurrentIndex(max(0, self.style_combo.findData(d['style_preset'])))
        self.verbosity_combo.setCurrentIndex(max(0, self.verbosity_combo.findData(d['verbosity'])))
        self.emoji_combo.setCurrentIndex(max(0, self.emoji_combo.findData(d['emoji_level'])))
        self.tone_edit.setText('；'.join(d['tone_notes']))
        self.facts_edit.setText('；'.join(d['user_facts']))
        self.avoids_edit.setText('；'.join(d['avoids']))
        self.auto_learn_check.blockSignals(True)
        self.auto_learn_check.setChecked(d['auto_learn'])
        self.auto_learn_check.blockSignals(False)

    def save_persona(self):
        if self.persona is None:
            return
        raw = dict(self.persona.data)
        raw['user_name'] = self.name_edit.text().strip()
        raw['style_preset'] = self.style_combo.currentData()
        raw['verbosity'] = self.verbosity_combo.currentData()
        raw['emoji_level'] = self.emoji_combo.currentData()
        raw['tone_notes'] = _split_items(self.tone_edit.text())
        raw['user_facts'] = _split_items(self.facts_edit.text())
        raw['avoids'] = _split_items(self.avoids_edit.text())
        raw['auto_learn'] = self.auto_learn_check.isChecked()
        self.persona.restore(raw)
        self.refresh_persona()
        self.persona_status.setText('画像与说话风格已保存，下一句聊天立即生效。')
        self.persona_changed.emit()

    def reset_style(self):
        if self.persona is None:
            return
        self.persona.reset_style()
        self.refresh_persona()
        self.persona_status.setText('已恢复默认温和风格（已记住的关于你的背景信息保持不变）。')
        self.persona_changed.emit()

    def toggle_enabled(self, enabled):
        self.memory.set_enabled(enabled)
        if not enabled:self.memory_erased.emit()
        self.memory_changed.emit()
        self.refresh_data()

    def refresh_data(self, *args):
        self.refresh_persona()
        self.enabled.blockSignals(True)
        self.enabled.setChecked(self.memory.enabled)
        self.enabled.blockSignals(False)
        status_labels = {'active': '生效中', 'open': '待解决', 'resolved': '已解决', 'done': '已完成'}
        source_labels = {
            'user': '手动添加', 'chat': '对话提炼', 'auto_memory': '自动学习',
            'ai_summary': '学习复盘', 'session_note': '学习自评', 'session': '专注记录',
            'chat_action': '对话指令',
        }
        rows = self.memory.items(self.filter.currentData())
        self.table.setRowCount(len(rows))
        for n, row in enumerate(rows):
            updated = row['updated_at'][:16].replace('T', ' ')
            source_text = source_labels.get(row['source'], row['source'])
            source_tip = row['source'] + (' ' + ', '.join(row['source_ids']) if row['source_ids'] else '')
            values = (
                KINDS.get(row['kind'], row['kind']),
                row['topic'],
                row['content'],
                status_labels.get(row['status'], row['status']),
                updated,
                source_text,
            )
            for column, value in enumerate(values):
                cell = QTableWidgetItem(str(value))
                cell.setData(Qt.ItemDataRole.UserRole, row['id'])
                cell.setToolTip(source_tip if column == 5 else str(value))
                self.table.setItem(n, column, cell)

    def selected(self):
        row = self.table.currentRow()
        return self.memory.item(self.table.item(row, 0).data(Qt.ItemDataRole.UserRole)) if row >= 0 and self.table.item(row, 0) else None

    def add_preference(self):
        if self.memory.remember('preference', self.new_preference.text(), source='user'):
            self.new_preference.clear()
            self.refresh_data()

    def edit_selected(self):
        item = self.selected()
        if not item:
            return
        text, ok = QInputDialog.getMultiLineText(self, '编辑记忆', '内容', item['content'])
        if ok and self.memory.edit(item['id'], text):
            self.refresh_data()

    def resolve_selected(self):
        item = self.selected()
        if item and self.memory.set_status(item['id'], 'done' if item['kind'] == 'todo' else 'resolved'):
            self.refresh_data()

    def reopen_selected(self):
        item = self.selected()
        if item and self.memory.set_status(item['id'], 'open' if item['kind'] in {'todo', 'open_question'} else 'active'):
            self.refresh_data()

    def delete_selected(self):
        item = self.selected()
        if item and self.memory.forget(item['id']):
            self.refresh_data()

    def clear_memory(self):
        if QMessageBox.question(
            self,
            '清空记忆',
            '清空长期记忆？学习待办会保留。',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) == QMessageBox.StandardButton.Yes:
            self.memory.clear()
            self.memory_erased.emit()
            self.refresh_data()
