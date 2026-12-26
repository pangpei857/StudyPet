"""Check counts with actual whitelist logging and a truncated, mixed-version export."""
import json
from pathlib import Path
import tempfile
import unittest

from study_pet.research_logger import ResearchLogger
from tools.summarize_support import report, summarize


class SupportReportingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.logger = ResearchLogger(Path(directory.name), enabled=True)

    def log(self, index, **options):
        values = dict(candidate_id=f'{index:032x}', event_id=f'{index+100:032x}',
                      session_id='a'*32, context_features={'moment':'typing_pause','strategy':'hint'})
        values.update(options)
        self.assertTrue(self.logger.log(values.pop('kind', 'care'), **values))

    def rows(self):
        return self.logger.path.read_text(encoding='utf8').splitlines()

    def test_deduplicates_ratings_without_turning_them_into_extra_interventions(self):
        self.log(1, event_id='', queued=True)
        self.log(1, action_level='A2')
        self.log(1, stage='feedback', feedback='ignored_timeout')
        self.log(1, stage='feedback', feedback='help')
        self.log(1, stage='outcome', outcome='helpful')
        self.log(1, stage='outcome', outcome='unhelpful')
        self.log(1, stage='outcome', outcome='helpful', context_features={'strategy':'check'})
        self.log(1, stage='timing', timing='early')
        self.log(1, stage='followup', focused=True)
        self.log(2, event_id='', queued=True)
        self.log(2, event_id='', dropped_reason='recovered')
        self.log(3, action_level='A3')
        self.log(3, stage='feedback', feedback='ignored_timeout')
        self.log(4, kind='break_due', action_level='A3')
        self.log(5, kind='schedule_due', action_level='A3')
        self.log(6, event_id='', queued=True)
        self.log(7, stage='timing', timing='right')
        self.log(8, action_level='A1')
        lines = self.rows()
        summary = summarize(lines + lines)
        self.assertEqual(summary['shown'],2)
        self.assertEqual(summary['queued'],3)
        self.assertEqual(summary['withdrawn_after_queue'],1)
        self.assertEqual(summary['queue_without_final_decision'],1)
        self.assertEqual(summary['unmatched_events'],1)
        self.assertEqual(summary['response_codes'], {'help':1,'ignored_timeout':1})
        self.assertEqual(summary['timing_by_moment'],{'typing_pause':{'shown':2,'early':1,'unrated':1}})
        self.assertEqual(summary['method_rated_events'],1)
        self.assertEqual(summary['by_method'],{'check':{'helpful':1},'hint':{'unhelpful':1}})
        self.assertNotIn('a'*32, report(summary))
        self.assertIn('自我检查', report(summary))

    def test_no_untrusted_text_or_identifiers_in_either_output(self):
        self.log(1, action_level='A3')
        self.log(1, stage='timing', timing='PRIVATE')
        self.log(1, stage='feedback', feedback='ignored_timeout')
        self.log(1, stage='timing', timing='right')
        rows = self.rows()
        rows += ['unknown', '[]', '{"event_id":"PRIVATE"}', json.dumps({'policy_version':'old'})]
        item = json.loads(rows[0])
        item.update(stage='outcome',context_features={'strategy':'PRIVATE'},feedback={'outcome':'helpful'})
        rows.append(json.dumps(item))
        item.update(stage='feedback',feedback={'code':['PRIVATE']})
        rows.append(json.dumps(item))
        result = summarize(rows)
        self.assertEqual(result['response_codes'],{})
        self.assertEqual(result['timing_rated'],1)
        self.assertFalse(result['by_method'])
        self.assertEqual(result['out_of_scope_or_invalid_rows'],4)
        self.assertNotIn('PRIVATE',json.dumps(result) + report(result))

    def test_empty_log_does_not_claim_a_rejection(self):
        result = summarize([])
        self.assertEqual(result['shown'],0)
        self.assertFalse(result['timing_by_moment'])
        self.assertFalse(result['by_method'])
        self.assertTrue(report(result))


if __name__ == '__main__':
    unittest.main()
