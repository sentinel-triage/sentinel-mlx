from pathlib import Path
import sys
import unittest
import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'posture'), str(ROOT/'training'/'posture_head'), str(ROOT/'training'/'keypoints'),
                str(ROOT/'training'/'external_validation'), str(ROOT/'training'/'privileged_head')]
from compare import class_f1, paired
from teacher_targets import out_of_fold
from train_head import kl_to_teacher, tempered


class TeacherTargetTests(unittest.TestCase):
    def test_temperature_flattens_and_keeps_empty_rows_empty(self):
        probabilities = np.array([[.7, .2, .05, .05], [0, 0, 0, 0]])
        np.testing.assert_allclose(tempered(probabilities, 1)[0], probabilities[0], rtol=1e-6)
        warm = tempered(probabilities, 3)
        self.assertAlmostEqual(float(warm[0].sum()), 1, places=6)
        self.assertLess(warm[0].max(), .7)
        self.assertEqual(warm[1].tolist(), [0, 0, 0, 0])

    def test_kl_is_zero_when_the_student_matches_and_for_people_without_a_target(self):
        teacher = np.array([[.6, .2, .1, .1], [0, 0, 0, 0]], dtype=np.float32)
        logits = mx.array(np.log(np.array([[.6, .2, .1, .1], [.25, .25, .25, .25]], dtype=np.float32)))
        np.testing.assert_allclose(np.array(kl_to_teacher(logits, mx.array(teacher), 1.)), [0, 0], atol=1e-6)
        other = mx.array(np.log(np.array([[.1, .2, .1, .6], [.25, .25, .25, .25]], dtype=np.float32)))
        self.assertGreater(float(kl_to_teacher(other, mx.array(teacher), 1.)[0]), .5)

    def test_out_of_fold_never_predicts_a_person_with_a_model_that_saw_them(self):
        x, y = np.arange(40, dtype=float)[:, None], np.repeat(np.arange(4), 10)
        seen = []

        def predict(x_train, y_train, x_test):
            seen.append((set(x_train[:, 0]), set(x_test[:, 0])))
            return np.tile([1., 0, 0, 0], (len(x_test), 1))
        result = out_of_fold(x, y, predict)
        self.assertEqual(len(seen), 5)
        self.assertTrue(all(not (train & test) for train, test in seen))
        self.assertEqual(set().union(*(test for _, test in seen)), set(x[:, 0]))
        self.assertTrue((result[:, 0] == 1).all())


class ComparisonTests(unittest.TestCase):
    def test_a_missed_person_is_an_error_for_their_class_only(self):
        target, predicted = np.array([0, 0, 1, 2, 3]), np.array([0, -1, 1, 2, 3])
        f1 = class_f1(target, predicted)
        self.assertAlmostEqual(f1[0], 2/3)
        self.assertEqual(f1[1:].tolist(), [1, 1, 1])

    def test_identical_models_differ_by_zero(self):
        target = np.array([0, 1, 2, 3]*5)
        rows = np.stack([target, np.roll(target, 1)])
        score = lambda r, index: float(np.mean([class_f1(target[index], row[index]).mean() for row in r]))
        result = paired(score, rows, rows.copy(), np.arange(len(target)), resamples=50)
        self.assertEqual(result['difference'], 0)
        self.assertEqual(result['interval_95'], [0, 0])


if __name__ == '__main__':
    unittest.main()
