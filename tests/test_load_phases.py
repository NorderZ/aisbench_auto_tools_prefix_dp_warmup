import unittest

from load_phases import LoadSpan, PhaseStats, format_load_summary, load_phases


def samples(values):
    return [
        LoadSpan(index, index + 1, running, waiting)
        for index, (running, waiting) in enumerate(values)
    ]


class LoadPhasesTest(unittest.TestCase):
    def test_queue_does_not_change_platform_bounds(self):
        ramp = [(1, 0), (2, 2), (3, 5)]
        for waiting in (0, 4):
            with self.subTest(waiting=waiting):
                startup, platform = load_phases(samples(ramp + [(4, waiting)] * 20 + [(3, 0)]))
                self.assertEqual(startup, PhaseStats(3, 2, 7 / 3, 5))
                self.assertEqual(platform, PhaseStats(20, 4, waiting, waiting))

    def test_highest_sustained_level_wins_over_longer_lower_level_and_spike(self):
        values = [(4, 4)] * 15 + [(6, 2)] * 12 + [(8, 0)] + [(4, 4)] * 13
        ramp, platform = load_phases(samples(values))
        self.assertEqual(ramp.seconds, 15)
        self.assertEqual(platform, PhaseStats(12, 6, 2, 2))

    def test_a_brief_dip_can_be_part_of_a_platform(self):
        values = [(8, 0)] * 8 + [(7, 1)] + [(8, 0)] * 6
        _, platform = load_phases(samples(values))
        self.assertEqual(platform, PhaseStats(15, 119 / 15, 1 / 15, 1))

    def test_missing_samples_cannot_bridge_a_platform(self):
        values = samples([(4, 0)] * 15)
        self.assertEqual(load_phases(values[:7] + values[8:]), (None, None))

    def test_history_without_samples_can_only_report_full_counters(self):
        ramp, platform = format_load_summary(None, None, 0, None, reason="缺少逐秒样本")
        self.assertTrue(ramp.startswith("[P侧或混部·爬坡]"))
        self.assertTrue(platform.startswith("[P侧或混部·平台]"))
        self.assertIn("耗时=N/A", ramp)
        self.assertIn("时长=N/A", platform)
        self.assertIn("全量抢占=0 全量重算=N/A", platform)
