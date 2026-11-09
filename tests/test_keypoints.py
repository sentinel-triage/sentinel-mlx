import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'external_validation'), str(ROOT/'training'/'keypoints')]
from evaluate_fpds import labelled_frames
from evaluate_keypoints_fpds import match_frames
from build_deposit import BOX_COLUMNS, POSE_COLUMNS, assert_no_labels, columns_at, detection_table
from supplementary_tables import bootstrap_weights, runtime_comparison, learned_alpha, metric_matrix, p_value, paired, value_and_interval
from pose_features import (first_study_people, person_boxes, COLUMNS, HIPS, KNEES, LYING, SHOULDERS, SITTING, STANDING, class_scores, features, fit_lr, fit_mlp, group_rows, keypoint_rule, matched_rows)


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


class FirstStudyTests(unittest.TestCase):
    def test_keeps_small_boxes_and_only_three_actions(self):
        def record(name, action, box=(1, 2, 14, 50)):
            actions = {'stand': 0, 'sit': 0, 'lying': 0, 'run': 0, action: 1}
            return json.dumps({'filename': name, 'width': 100, 'height': 100, 'persons': [{'bndbox': dict(zip(('xmin', 'ymin', 'xmax', 'ymax'), box)), 'actions': actions}]})
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w') as archive:
            archive.writestr('Annotations/test/a.json', record('a.jpg', 'stand'))
            archive.writestr('Annotations/test/b.json', record('b.jpg', 'run'))
            archive.writestr('Annotations/train/c.json', record('c.jpg', 'lying'))
        people = first_study_people(zipfile.ZipFile(buffer))
        self.assertEqual([p['source_image'] for p in people], ['images/test/a.jpg'])
        self.assertEqual(people[0]['class_id'], STANDING)
        self.assertEqual(people[0]['box'], [1., 2., 14., 50.])


class PersonBoxesTests(unittest.TestCase):
    class Array:
        def __init__(self, values):
            self.values = np.array(values, dtype=np.float32)

        def cpu(self):
            return self

        def numpy(self):
            return self.values

    class Model:
        def __init__(self, boxes):
            self.boxes, self.kwargs = boxes, None

        def predict(self, image, **kwargs):
            self.kwargs = kwargs
            return [type('Result', (), {'boxes': self.boxes})()]

    def test_asks_for_people_only_and_keeps_box_and_score(self):
        boxes = type('Boxes', (), {'xyxy': self.Array([[1, 2, 3, 4], [5, 6, 7, 8]]), 'conf': self.Array([.9, .3]), '__len__': lambda self: 2})()
        model = self.Model(boxes)
        found = person_boxes(model, 'image', .25, 640)
        np.testing.assert_array_almost_equal(found, [[1, 2, 3, 4, .9], [5, 6, 7, 8, .3]])
        self.assertEqual(model.kwargs, {'conf': .25, 'imgsz': 640, 'device': 'cpu', 'classes': [0], 'verbose': False})

    def test_no_boxes_gives_an_empty_five_column_array(self):
        self.assertEqual(person_boxes(self.Model(None), 'image', .25, 640).shape, (0, 5))


class DepositTests(unittest.TestCase):
    def test_detection_rows_name_the_image_and_keep_the_float32(self):
        value = np.float32(123.456789)
        header, rows = detection_table(np.array(['a.jpg', 'b.jpg']), np.array([[1, value, 2, 3, 4, .5]], dtype=np.float32), BOX_COLUMNS)
        self.assertEqual(header, ['image', *BOX_COLUMNS])
        self.assertEqual(rows[0][0], 'b.jpg')
        self.assertEqual(np.float32(float(rows[0][1])), value)

    def test_columns_that_look_like_labels_are_refused(self):
        assert_no_labels(['image', 'tau', 'keypoint_mlp', *POSE_COLUMNS])
        for column in ('target', 'class_id', 'action', 'label'):
            with self.assertRaises(ValueError):
                assert_no_labels(['image', column])

    def test_predictions_read_back_per_threshold_with_missed_as_minus_one(self):
        rows = [['a.jpg', '0.25', 'lying'], ['a.jpg', '0.40', 'missed'], ['b.jpg', '0.40', 'standing']]
        images, columns = columns_at(['image', 'tau', 'method'], rows, '0.40')
        self.assertEqual(images, ['a.jpg', 'b.jpg'])
        self.assertEqual(columns['method'].tolist(), [-1, STANDING])


class RuntimeComparisonTests(unittest.TestCase):
    cache = {'names': np.array(['a', 'b']), 'boxes': np.array([[0, 0, 10, 40], [0, 0, 40, 10]], dtype=np.float32), 'target': np.array([STANDING, LYING]),
             'detector': np.array([[0, 0, 0, 10, 40, .9], [1, 0, 0, 40, 10, .9]], dtype=np.float32)}

    def test_counts_people_each_runtime_misses(self):
        mlx = {**self.cache, 'detector': self.cache['detector'][:1]}
        at = runtime_comparison(self.cache, mlx, bootstrap_weights(2, resamples=20))['0.40']
        self.assertEqual((at['ultralytics']['unmatched'], at['mlx']['unmatched']), (0, 1))
        self.assertEqual(at['ultralytics']['per_class']['lying']['recall']['value'], 1)
        self.assertEqual(at['mlx']['per_class']['lying']['recall']['value'], 0)
        self.assertEqual((at['mlx_minus_ultralytics']['only_mlx_correct'], at['mlx_minus_ultralytics']['only_ultralytics_correct']), (0, 1))

    def test_refuses_caches_of_different_people(self):
        with self.assertRaises(ValueError):
            runtime_comparison(self.cache, {**self.cache, 'target': np.array([LYING, LYING])}, bootstrap_weights(2, resamples=2))


class SupplementaryStatisticsTests(unittest.TestCase):
    target = np.array([LYING, LYING, SITTING, STANDING, STANDING])
    predicted = np.array([LYING, -1, SITTING, SITTING, STANDING])

    def test_matrix_matches_class_scores_with_misses(self):
        row_ = metric_matrix(self.target, self.predicted, np.ones(5))[0]
        expected = class_scores(self.target, self.predicted, {'standing': STANDING, 'sitting': SITTING, 'lying': LYING})
        np.testing.assert_allclose(row_[:3], [expected['per_class']['standing'][k] for k in ('precision', 'recall', 'f1')])
        np.testing.assert_allclose(row_[6:9], [expected['per_class']['lying'][k] for k in ('precision', 'recall', 'f1')])
        self.assertAlmostEqual(row_[9], expected['macro_f1'])
        self.assertAlmostEqual(row_[10], expected['accuracy'])

    def test_resamples_are_repeatable_and_keep_the_sample_size(self):
        first, second = bootstrap_weights(5, resamples=20, seed=7), bootstrap_weights(5, resamples=20, seed=7)
        np.testing.assert_array_equal(first, second)
        self.assertTrue((first.sum(1) == 5).all())

    def test_paired_counts_and_exact_mcnemar(self):
        target = np.zeros(10, dtype=int)
        base, new = np.array([0, 0, 1, 1, 1, 1, 1, 1, 1, 1]), np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        result = paired(target, base, new, bootstrap_weights(10, resamples=50))
        self.assertEqual((result['only_method_correct'], result['only_heuristic_correct']), (8, 2))
        self.assertAlmostEqual(result['mcnemar_exact_p'], .109375)

    def test_learned_alpha_marks_misses(self):
        rows, target = [], []
        for i in range(30):
            wide = i % 2 == 0
            rows.append(row([0, 0, 200, 50] if wide else [0, 0, 50, 200]))
            target.append(LYING if wide else STANDING)
        chosen, found = np.stack(rows), np.ones(30, dtype=bool)
        found[3] = False
        predicted = learned_alpha(np.array(target), found, chosen)
        self.assertEqual(predicted[3], -1)
        self.assertEqual(int((predicted == np.array(target)).sum()), 29)

    def test_text_of_values(self):
        self.assertEqual(value_and_interval({'value': .5, 'interval_95': [.4, .6]}), '0.500 (0.400--0.600)')
        self.assertEqual(value_and_interval({'value': .013, 'interval_95': [-.004, .03]}, signed=True), '+0.013 (--0.004 to 0.030)')
        self.assertEqual(p_value(.002), '0.002')
        self.assertEqual(p_value(2.3e-9), '2.3 $\\times$ 10$^{-9}$')


class FrameListTests(unittest.TestCase):
    def test_only_labels_with_an_image_count(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); (root/'split4').mkdir()
            (root/'split4'/'a.txt').write_text(''); (root/'split4'/'a.png').write_bytes(b'')
            (root/'split4'/'b.txt').write_text('')
            self.assertEqual([p.name for p in labelled_frames(root)], ['a.txt'])


if __name__ == '__main__': unittest.main()
