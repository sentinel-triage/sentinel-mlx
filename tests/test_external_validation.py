from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'posture'), str(ROOT/'training'/'posture_head'), str(ROOT/'training'/'external_validation')]
from diagnose_c2a_boxes import share_inside
from evaluate_c2a import POSE_TO_CLASS, POSES, f1_from_confusion, greedy_match, paired_head_minus_crop, read_labels, recall_gain
from evaluate_fpds import fallen_scores, read_labels as read_fpds_labels
from score_aider import count_rates


class LabelTests(unittest.TestCase):
    def test_labels_become_pixel_boxes_with_poses(self):
        boxes, poses = read_labels('0 0.5 0.5 0.2 0.4 2\n0 0.1 0.1 0.1 0.1 4\n', 100, 200)
        np.testing.assert_allclose(boxes[0], [40, 60, 60, 140], atol=1e-3)
        self.assertEqual(poses.tolist(), [2, 4])

    def test_poses_map_to_the_polar_classes(self):
        mapped = dict(zip(POSES, POSE_TO_CLASS.tolist()))
        self.assertEqual(mapped, {'bent': 3, 'kneeling': 3, 'lying': 0, 'sitting': 1, 'upright': 2})


class MatchingTests(unittest.TestCase):
    truth = np.array([[0., 0., 10., 10.], [100., 100., 110., 110.]])

    def test_each_box_matches_at_most_once_and_the_best_overlap_wins(self):
        truth = np.array([[0., 0., 10., 10.], [1., 0., 11., 10.]])
        detections = np.array([[1., 0., 11., 10.]])
        self.assertEqual(greedy_match(truth, detections).tolist(), [-1, 0])

    def test_low_overlap_and_empty_inputs_do_not_match(self):
        self.assertEqual(greedy_match(self.truth, np.array([[0., 0., 3., 3.]])).tolist(), [-1, -1])
        self.assertEqual(greedy_match(self.truth, np.empty((0, 4))).tolist(), [-1, -1])
        self.assertEqual(greedy_match(np.empty((0, 4)), self.truth).tolist(), [])


class BoxDiagnosticTests(unittest.TestCase):
    def test_share_inside_measures_the_detection_area_within_each_box(self):
        truth = np.array([[0., 0., 20., 10.]])
        detections = np.array([[0., 0., 5., 10.], [15., 0., 25., 10.], [40., 40., 50., 50.]])
        np.testing.assert_allclose(share_inside(truth, detections), [[1, .5, 0]], atol=1e-6)


class FpdsTests(unittest.TestCase):
    def test_label_columns_are_left_right_top_bottom(self):
        boxes, fallen = read_fpds_labels('1 169 566 376 474\n-1 175 362 10 468\n')
        np.testing.assert_array_equal(boxes[0], [169, 376, 566, 474])
        self.assertEqual(fallen.tolist(), [True, False])
        self.assertEqual(read_fpds_labels('')[0].shape, (0, 4))

    def test_missed_fallen_people_lower_recall_and_only_found_people_count_as_false_alarms(self):
        fallen = np.array([True, True, False, False])
        scores = fallen_scores(fallen, np.array([0, -1, 0, -1]))
        self.assertAlmostEqual(scores['fallen_recall'], .5)
        self.assertAlmostEqual(scores['lying_precision'], .5)
        self.assertAlmostEqual(scores['f1'], .5)
        self.assertAlmostEqual(scores['not_fallen_called_lying'], 1)


class StatisticTests(unittest.TestCase):
    def test_f1_from_confusion(self):
        matrix = np.diag([2., 3., 4., 5.])
        np.testing.assert_allclose(f1_from_confusion(matrix), 1)

    def test_recall_gain_on_masked_people_only(self):
        base = np.array([0., 1., 0., 0.]); new = np.array([1., 1., 0., 1.])
        images = np.array([0, 0, 1, 1]); mask = np.array([True, True, True, False])
        result = recall_gain(base, new, images, mask, resamples=50)
        self.assertAlmostEqual(result['gain'], 1/3)

    def test_paired_difference_counts_misses_against_recall(self):
        target = np.array([0, 1, 2, 3, 0, 1, 2, 3])
        images = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        perfect = target[None]
        missed = target.copy()[None]; missed[0, 0] = -1
        result = paired_head_minus_crop(target, perfect, missed, images, resamples=20)
        self.assertGreater(result['difference'], 0)
        self.assertEqual(paired_head_minus_crop(target, perfect, perfect, images, resamples=5)['difference'], 0)

    def test_count_rates(self):
        self.assertEqual(count_rates([0, 2, 0, 0]), {'boxes_per_image': .5, 'images_with_a_box': .25})


if __name__ == '__main__':
    unittest.main()
