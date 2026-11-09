from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'external_validation'), str(ROOT/'training'/'keypoints')]
from evaluate_fpds import labelled_frames
from evaluate_keypoints_fpds import match_frames
from pose_features import (COLUMNS, HIPS, KNEES, LYING, SHOULDERS, SITTING, STANDING, class_scores, features, fit_lr, fit_mlp, group_rows, keypoint_rule, matched_rows)


def row(box, score=.9, points=None):
    points = np.ones((17, 3)) if points is None else points
    return np.concatenate([box, [score], points.reshape(-1)]).astype(np.float32)


def body(shoulder, hip, knee, confidence=.9):
    points = np.zeros((17, 3)); points[:, 2] = confidence
    points[SHOULDERS, :2], points[HIPS, :2], points[KNEES, :2] = shoulder, hip, knee
    return points


class FeatureTests(unittest.TestCase):
    def test_offsets_use_box_centre_and_longer_side(self):
        points = np.zeros((17, 3))
        points[0] = [30, 60, .5]
        result = features(row([10, 20, 30, 100], points=points)[None])[0]
        self.assertEqual(result.shape, (52,))
        np.testing.assert_allclose(result[:2], [(30-20)/80, 0], atol=1e-6)
        self.assertAlmostEqual(result[34], .5)
        self.assertAlmostEqual(result[51], np.log(80/20), places=5)


class RuleTests(unittest.TestCase):
    box = np.array([0, 0, 100, 200.])

    def test_horizontal_torso_is_lying(self):
        self.assertEqual(keypoint_rule(self.box, body([0, 10], [80, 10], [120, 10])), LYING)

    def test_upright_with_straight_legs_is_standing(self):
        self.assertEqual(keypoint_rule(self.box, body([50, 10], [50, 90], [50, 150])), STANDING)

    def test_upright_with_horizontal_thighs_is_sitting(self):
        self.assertEqual(keypoint_rule(self.box, body([50, 10], [50, 90], [120, 95])), SITTING)

    def test_low_confidence_torso_falls_back_to_aspect(self):
        points = body([0, 10], [80, 10], [120, 10]); points[SHOULDERS[0], 2] = .1
        self.assertEqual(keypoint_rule(self.box, points), STANDING)


class MatchingTests(unittest.TestCase):
    truth = [np.array([0, 0, 100, 100.])]

    def test_threshold_and_iou_decide_what_is_found(self):
        good, weak, off = row([0, 0, 100, 100], .5), row([0, 0, 100, 100], .3), row([300, 300, 400, 400], .9)
        self.assertTrue(matched_rows(self.truth, [good[None]], .4)[0][0])
        self.assertFalse(matched_rows(self.truth, [weak[None]], .4)[0][0])
        self.assertTrue(matched_rows(self.truth, [weak[None]], .25)[0][0])
        self.assertFalse(matched_rows(self.truth, [off[None]], .25)[0][0])

    def test_image_with_no_detections_is_a_miss(self):
        found, _ = matched_rows(self.truth, [np.empty((0, COLUMNS))], .25)
        self.assertFalse(found[0])

    def test_group_rows_keeps_images_without_detections(self):
        cached = np.array([[0, 1.], [0, 2.], [2, 3.]])
        groups = group_rows(cached, 3)
        self.assertEqual([len(g) for g in groups], [2, 0, 1])

    def test_frames_count_unmatched_and_empty_boxes(self):
        boxes = [np.array([[0, 0, 100, 100.]], dtype=np.float32), np.empty((0, 4), dtype=np.float32)]
        frames = [np.stack([row([0, 0, 100, 100], .9), row([300, 300, 400, 400], .9)]), row([5, 5, 50, 50], .9)[None]]
        found, chosen, unmatched, empty = match_frames(frames, boxes, .4)
        self.assertEqual(found.tolist(), [True])
        self.assertEqual(len(chosen), 1)
        self.assertEqual(unmatched.tolist(), [1, 1])
        self.assertEqual(empty, 1)


class ScoreTests(unittest.TestCase):
    def test_miss_lowers_recall_but_not_precision(self):
        result = class_scores(np.array([0, 0, 1]), np.array([0, -1, 1]), {'a': 0, 'b': 1})
        self.assertEqual(result['per_class']['a']['precision'], 1)
        self.assertEqual(result['per_class']['a']['recall'], .5)
        self.assertAlmostEqual(result['accuracy'], 2/3)


class RecipeTests(unittest.TestCase):
    def test_models_follow_the_manuscript(self):
        rng = np.random.default_rng(0)
        x, y = rng.normal(size=(120, 52)), np.tile([0, 1, 2, 3], 30)
        x[:, 0] += y*3
        mlp = fit_mlp(x, y, 42)[-1]
        self.assertEqual(mlp.hidden_layer_sizes, (64, 32))
        self.assertEqual(mlp.alpha, 1e-3)
        self.assertTrue(mlp.early_stopping)
        self.assertEqual(fit_lr(x, y)[-1].C, 1.)


class FrameListTests(unittest.TestCase):
    def test_only_labels_with_an_image_count(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); (root/'split4').mkdir()
            (root/'split4'/'a.txt').write_text(''); (root/'split4'/'a.png').write_bytes(b'')
            (root/'split4'/'b.txt').write_text('')
            self.assertEqual([p.name for p in labelled_frames(root)], ['a.txt'])


if __name__ == '__main__': unittest.main()
