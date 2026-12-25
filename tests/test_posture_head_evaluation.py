from pathlib import Path
import sys
import unittest
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'posture'), str(ROOT/'training'/'posture_head')]
from compare_seeds import f1_per_class, summary
from diagnose_context import GRAY, person_only, scene_only
from evaluate_detected import box_iou, summarize


class DetectedSummaryTests(unittest.TestCase):
    def test_missed_people_count_as_errors_for_their_class(self):
        report = summarize(np.array([0, 0, 1, 1]), np.array([0, -1, 1, 0]))
        self.assertAlmostEqual(report['per_class']['lying']['precision'], .5)
        self.assertAlmostEqual(report['per_class']['lying']['recall'], .5)
        self.assertAlmostEqual(report['per_class']['sitting']['recall'], .5)
        self.assertAlmostEqual(report['macro_f1_missed_as_errors'], (.5+2/3)/4)
        self.assertAlmostEqual(report['accuracy_missed_as_errors'], .5)
        self.assertEqual(report['matched_only']['count'], 3)

    def test_box_iou(self):
        boxes = np.array([[0., 0., 10., 10.], [20., 20., 30., 30.], [5., 0., 15., 10.]])
        np.testing.assert_allclose(box_iou(np.array([0., 0., 10., 10.]), boxes), [1, 0, 1/3], atol=1e-6)


class SeedComparisonTests(unittest.TestCase):
    def test_f1_matches_a_hand_computed_case(self):
        target, predicted = np.array([0, 0, 1, 2, 3]), np.array([0, 1, 1, 2, 3])
        np.testing.assert_allclose(f1_per_class(target, predicted), [2/3, 2/3, 1, 1], atol=1e-9)

    def test_summary_reports_spread_across_seeds(self):
        target = np.array([0, 1, 2, 3])
        result = summary(target, np.stack([target, np.array([0, 1, 2, 2])]))
        self.assertEqual(result['seeds'], 2)
        self.assertAlmostEqual(result['macro_f1_each_seed'][0], 1)
        self.assertLess(result['macro_f1_each_seed'][1], 1)
        self.assertGreater(result['macro_f1_sd'], 0)


class ContextMaskTests(unittest.TestCase):
    def test_masks_keep_only_the_person_or_only_the_scene(self):
        image = Image.new('RGB', (20, 20), (10, 20, 30))
        box = np.array([5., 5., 15., 15.])
        person, scene = person_only(image, box), scene_only(image, box)
        self.assertEqual(person.getpixel((10, 10)), (10, 20, 30)); self.assertEqual(person.getpixel((1, 1)), GRAY)
        self.assertEqual(scene.getpixel((10, 10)), GRAY); self.assertEqual(scene.getpixel((1, 1)), (10, 20, 30))
        self.assertEqual(image.getpixel((10, 10)), (10, 20, 30))


if __name__ == '__main__':
    unittest.main()
