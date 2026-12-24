import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
import unittest
from unittest.mock import patch

from running_metrics import PREEMPTIONS, RUNNING, WAITING, RunningMetrics


def snapshot(*engines):
    return {metric: {engine: value for engine in engines}
            for metric, value in ((RUNNING, 2), (WAITING, 0), (PREEMPTIONS, 0))}


class RunningMetricsTest(unittest.TestCase):
    def test_platform_recovers_after_the_first_scrape_misses_an_internal_dp(self):
        metrics = RunningMetrics(['engine:8000'], 'test')
        partial, complete = snapshot('0'), snapshot('0', '1')
        samples = {tick: (100 + tick + 0.1, complete if tick else partial) for tick in range(14)}
        with TemporaryDirectory() as directory:
            log = Path(directory) / 'aisbench.log'
            detail = log.with_name('test_details.jsonl')
            with patch('running_metrics.perf_counter', side_effect=(100, 114)), \
                    patch('running_metrics.request_window', return_value=(detail, (100, 113.5))), \
                    patch.object(metrics, '_read_pod', side_effect=(partial, complete)), \
                    patch.object(metrics, '_poll_pod', return_value=samples), self.assertLogs(level='INFO') as logs:
                self.assertEqual(metrics.measure(lambda: log), log)

            rows = [json.loads(row) for row in detail.with_name('engine_load_samples.jsonl').read_text().splitlines()]
        self.assertIn('INFO:root:[P侧或混部·采样] DP 指标覆盖 2/2（最低 1/2）', logs.output)
        self.assertTrue(any('时长=12.0s running均值=4.00 waiting均值=0.00' in line for line in logs.output))
        self.assertEqual(rows[1]['available_dp'], 1)
        self.assertIsNone(rows[1]['running'])
        self.assertTrue(all(row['available_dp'] == 2 and row['running'] == 4 for row in rows[2:]))

    def test_slow_pod_does_not_stop_healthy_pod_sampling(self):
        healthy, slow = 'healthy:8000', 'slow:8000'
        metrics = RunningMetrics([healthy, slow], 'test')
        calls = Counter()
        waiting_for_slow, healthy_repeated, release = Event(), Event(), Event()

        def read_pod(pod):
            calls[pod] += 1
            if pod == slow:
                if calls[pod] == 2:
                    waiting_for_slow.set()
                    release.wait(2)
                return {}
            if calls[pod] >= 4 and waiting_for_slow.is_set():
                healthy_repeated.set()
            return snapshot('0')

        with TemporaryDirectory() as directory:
            log = Path(directory) / 'aisbench.log'
            detail = log.with_name('test_details.jsonl')
            window = []

            def run_stage():
                window.append(perf_counter())
                try:
                    self.assertTrue(healthy_repeated.wait(1), 'healthy pod was blocked by the slow scrape')
                finally:
                    window.append(perf_counter())
                    release.set()
                return log

            with patch('running_metrics.INTERVAL', 0.05), patch.object(metrics, '_read_pod', read_pod), \
                    patch('running_metrics.request_window', side_effect=lambda *_: (detail, window)), \
                    self.assertLogs(level='INFO') as logs:
                self.assertEqual(metrics.measure(run_stage), log)

            rows = [json.loads(row) for row in detail.with_name('engine_load_samples.jsonl').read_text().splitlines()]
        self.assertIn('WARNING:root:[P侧或混部·采样] DP 指标覆盖 1/2（未采齐）', logs.output)
        self.assertTrue(any('平台] 时长=N/A' in line and '全量抢占=N/A' in line for line in logs.output))
        self.assertEqual(rows[0]['expected_dp'], 2)
        self.assertTrue(any(row['available_dp'] == 1 for row in rows[1:]))
        self.assertTrue(all(row['running'] is None and row['waiting'] is None for row in rows[1:]))
