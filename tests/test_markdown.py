from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from study_pet.summary_core import export_session_markdown, render_session_markdown


class MarkdownTests(unittest.TestCase):
    def test_filename_yaml_escape_atomic_updates_and_collisions(self):
        record = dict(id='session1', task='../../a?:"|汉字\\\n---', started_at='2026-12-22T20:23:00+00:00',
                      planned_seconds=300, elapsed=123, status='stopped')
        text = render_session_markdown(record, self_tag='有卡点待续')
        self.assertIn('self_tag: "有卡点待续"', text)
        self.assertIn('实际投入 2分3秒', text)
        self.assertEqual(text.count('\n---\n'), 1)
        with TemporaryDirectory() as directory:
            path = export_session_markdown(record, directory)
            self.assertEqual(path.parent, Path(directory)/'2026-12')
            self.assertTrue(path.name.startswith('2026-12-23_0423_'))
            self.assertNotRegex(path.name, r'[<>:"/\\|?*]')
            self.assertEqual(export_session_markdown(record,directory,self_tag='有卡点待续'), path)
            self.assertEqual(path.read_text(encoding='utf8'), text)
            other = export_session_markdown(dict(record,id='session2'), directory)
            self.assertNotEqual(other,path)
            self.assertEqual(len(list(path.parent.iterdir())),2)

    def test_stale_ai_and_raw_chats_are_excluded(self):
        record = dict(id='s', started_at='2026-12-20T19:30:00', task='学习',
                      chats=[dict(question='PRIVATE', answer='PRIVATE',status='complete')],
                      ai_status='stale', ai_text='PRIVATE')
        self.assertNotIn('PRIVATE',render_session_markdown(record))
