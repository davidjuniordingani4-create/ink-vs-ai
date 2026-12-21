import unittest
import numpy as np
from app import normalize, play


class InkTests(unittest.TestCase):
    def test_empty_or_invalid(self):
        for data in ([], np.zeros((64, 64)), np.full((64, 64), float("nan"))):
            with self.assertRaises(ValueError):
                normalize(data)

    def test_translation(self):
        ink = np.zeros((64, 64))
        ink[10:50, 25:32] = 1
        np.testing.assert_array_equal(
            normalize(ink), normalize(np.roll(ink, 9, axis=1))
        )
        result = play({"ink": ink.tolist()})
        self.assertAlmostEqual(sum(result["votes"]), 1)
        self.assertEqual(len(result["examples"]), 3)

    def test_report(self):
        report = play({"report": True})
        self.assertEqual(report["total"], 360)
        self.assertEqual(np.trace(report["matrix"]), report["correct"])
        self.assertGreater(report["correct"] / 360, 0.95)
