"""Offline fixtures; no device, model, or external Python packages required."""

import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omni_duplex_ab as ab

LOG = '''junk turn_id=99 decode_tps=999
12-31 01:02:03.456 100 101 I OmniPerf: turn_id=1 outcome=ok decode_tok=10 decode_ms=100 decode_tps=100 b1_calls=2 b1_ms=50 b1_step0_calls=1 b1_empty_draft_ms=20 future_field=1.5e1
I/OmniPerf(100): turn_id=2 outcome=ok decode_tok=30 decode_ms=200 decode_tps=150 b1_calls=4 b1_ms=50 future_field=-2
I omni: prefix snapshot miss
I omni: prefix snapshot save=ok
I JNI: nativeDuplexBegin: ok=1 n_past=512 elapsed_ms=4000.5
I omni: prefix snapshot hit tokens=512 restore_ms=20.1
I JNI: nativeDuplexBegin: ok=1 elapsed_ms=30
I JNI: nativeDuplexBegin: ok=0 elapsed_ms=8
stage2-attrib: engaged=1/4 fail{old=3}
I HTP: stage2-attrib: calls=9 engaged=7/10 fail{a=1,b=2}
I JNI: Duplex video speech budget plan: TTS=2 vocoder=1
'''


class DuplexABTests(unittest.TestCase):
    def test_generic_fields_and_derived_metrics(self):
        summary = ab.summarize(LOG.splitlines())
        m = summary['metrics']
        self.assertEqual(summary['turns'], 2)
        self.assertEqual(m['future_field'], dict(n=2, median=6.5, p90=15, mean=6.5))
        self.assertEqual(m['b1_step0_calls']['n'], 1)
        self.assertEqual(m['b1_empty_draft_share']['median'], .2)
        self.assertEqual(m['b1_share']['median'], .375)
        self.assertEqual(m['tokens_per_turn']['median'], 20)
        self.assertNotIn('turn_id', m)

    def test_begin_snapshot_and_optional_metadata(self):
        summary = ab.summarize(LOG.splitlines())
        self.assertEqual(summary['snapshot'], dict(miss=1, hit=1, save_ok=1))
        for group, value in [('miss', 4000.5), ('hit', 30), ('unknown', 8)]:
            self.assertEqual(summary['begin_ms'][group]['median'], value)
        self.assertEqual(summary['snapshot_hit']['restore_ms']['median'], 20.1)
        self.assertEqual(summary['snapshot_hit']['tokens']['median'], 512)
        self.assertEqual(summary['begin_ok_counts'], {'1': 2, '0': 1})
        self.assertEqual(summary['stage2'], dict(calls=9, engaged=7, total=10, fail=dict(a=1, b=2)))
        self.assertEqual(summary['speech_budget'], dict(TTS=2, vocoder=1))

    def test_missing_junk_and_zero_denominators(self):
        self.assertEqual(ab.summarize(['junk']), dict(turns=0, metrics={}, begin_ms={}))
        summary = ab.summarize(['OmniPerf turn_id=1 decode_ms=0 b1_ms=2 bad=nan partial=2x huge=1e999',
                                'omni: prefix snapshot hit', 'nativeDuplexBegin: failed',
                                'nativeDuplexBegin: ok=1 elapsed_ms=12', 'omni: prefix snapshot save=failed'])
        self.assertEqual(set(summary['metrics']), {'decode_ms', 'b1_ms'})
        self.assertEqual(set(summary['begin_ms']), {'unknown'})
        self.assertEqual(summary['snapshot']['save_failed'], 1)

    def test_comparison_and_metric_filter(self):
        a = ab.summarize(['OmniPerf turn_id=1 decode_tps=10 b1_calls=0',
                          'OmniPerf turn_id=2 decode_tps=30'])
        b = ab.summarize(['OmniPerf turn_id=1 decode_tps=30 b1_calls=2 extra=8'])
        result = ab.compare(a, b)
        self.assertEqual(result['comparison']['decode_tps']['delta'], 10)
        self.assertEqual(result['comparison']['decode_tps']['delta_pct'], 50)
        self.assertNotIn('delta_pct', result['comparison']['b1_calls'])
        self.assertNotIn('A', result['comparison']['extra'])
        self.assertEqual(set(ab.compare(a, b, ['decode_tps', 'absent'])['comparison']), {'decode_tps'})
        self.assertIn('B median', ab.markdown(result))
        self.assertEqual(ab.stats(range(1, 11))['p90'], 9)

    def test_cli_help(self):
        for command in ('summarize', 'compare'):
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
                ab.main([command, '--help'])
            self.assertEqual(raised.exception.code, 0)

    def test_cli_json_markdown_and_unreadable(self):
        for args in (['summarize', 'fixture', '--json'], ['compare', 'a', 'b', '--json', '--metrics', 'decode_tps']):
            with mock.patch('builtins.open', mock.mock_open(read_data=LOG)), contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(ab.main(args), 0)
            self.assertIsInstance(json.loads(out.getvalue()), dict)
        with mock.patch('builtins.open', mock.mock_open(read_data=LOG)), contextlib.redirect_stdout(io.StringIO()) as out:
            ab.main(['summarize', 'fixture'])
        self.assertIn('Begin elapsed_ms by snapshot', out.getvalue())
        with mock.patch('builtins.open', side_effect=OSError('unreadable')), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                ab.main(['summarize', 'missing'])
        self.assertEqual(raised.exception.code, 1)


if __name__ == '__main__':
    unittest.main()
