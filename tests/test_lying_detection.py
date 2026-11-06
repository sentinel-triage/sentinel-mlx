from pathlib import Path
import sys
import unittest
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'posture'), str(ROOT/'training'/'lying_detection')]
from posture_head import ROTATIONS, box_iou, nms, rotate_view, unrotate_boxes
from score_options import extra_boxes, miss_reason, option_boxes, outcome, select, split_views


def bounding_box(image):
    columns, rows = np.nonzero(np.asarray(image).T)
    return [columns.min(), rows.min(), columns.max()+1, rows.max()+1]


class RotationTests(unittest.TestCase):
    def test_boxes_map_back_to_the_upright_image(self):
        canvas = np.zeros((40, 100), dtype=np.uint8)
        canvas[5:15, 20:60] = 255
        image = Image.fromarray(canvas)
        for degrees in (0, *ROTATIONS):
            view = image if degrees == 0 else rotate_view(image, degrees)
            mapped = unrotate_boxes([bounding_box(view)], degrees, image.width, image.height)[0]
            np.testing.assert_array_equal(mapped, [20, 5, 60, 15], str(degrees))

    def test_frames_and_images_rotate_the_same_way(self):
        frame = np.random.default_rng(0).integers(0, 255, (6, 10, 3), dtype=np.uint8)
        for degrees in ROTATIONS:
            np.testing.assert_array_equal(rotate_view(frame, degrees), np.asarray(rotate_view(Image.fromarray(frame), degrees)))

    def test_an_unknown_rotation_is_rejected(self):
        with self.assertRaises(ValueError):
            unrotate_boxes([[0, 0, 1, 1]], 45, 10, 10)


class OptionTests(unittest.TestCase):
    def rows(self, *values):
        return np.array(values, dtype=np.float32).reshape(-1, 6)

    def test_nms_keeps_the_most_confident_of_overlapping_boxes(self):
        kept = nms(self.rows([0, 0, 10, 10, .5, 0], [0, 0, 10, 11, .9, 0], [50, 50, 60, 60, .2, 0]))
        np.testing.assert_allclose(sorted(kept[:, 4].tolist()), [.2, .9], atol=1e-6)

    def test_box_iou(self):
        boxes = np.array([[0., 0., 10., 10.], [20., 20., 30., 30.], [5., 0., 15., 10.]])
        np.testing.assert_allclose(box_iou(np.array([0., 0., 10., 10.]), boxes), [1, 0, 1/3], atol=1e-6)

    def test_upright_option_ignores_rotated_views_and_applies_its_threshold(self):
        views = {0: self.rows([0, 0, 10, 10, .3, 0]), 90: self.rows([20, 20, 30, 30, .9, 0]), 270: self.rows()}
        self.assertEqual(len(option_boxes(views, .25, False)), 1)
        self.assertEqual(len(option_boxes(views, .40, False)), 0)
        self.assertEqual(option_boxes(views, .40, True)[0, 0], 20)

    def test_outcome_separates_found_from_unmatched(self):
        rows = self.rows([0, 0, 10, 10, .9, 0], [50, 50, 60, 60, .9, 0])
        self.assertEqual(outcome(np.array([0., 0., 10., 10.]), rows), (True, 1))
        self.assertEqual(outcome(np.array([0., 0., 10., 10.]), self.rows()), (False, 0))

    def test_extra_boxes_separate_a_second_box_on_the_person_from_boxes_elsewhere(self):
        box = np.array([0., 0., 10., 20.])
        self.assertEqual(extra_boxes(box, self.rows()), (False, 0))
        self.assertEqual(extra_boxes(box, self.rows([0, 0, 10, 20, .9, 0])), (False, 0))
        # A partial box inside the person, plus one on someone else.
        self.assertEqual(extra_boxes(box, self.rows([0, 0, 10, 20, .9, 0], [0, 0, 4, 4, .3, 0], [50, 50, 60, 60, .3, 0])), (True, 1))
        # A partial box alone does not count as a found person with a second box.
        self.assertEqual(extra_boxes(box, self.rows([0, 0, 4, 4, .3, 0])), (False, 0))

    def test_split_views_groups_people_by_image_and_rotation(self):
        detections = np.array([[1, 0, 0, 0, 5, 5, .9, 0], [0, 90, 0, 0, 5, 5, .8, 0], [1, 0, 0, 0, 5, 5, .7, 59]], dtype=np.float32)
        views, upright = split_views(detections, 3)
        self.assertEqual(len(views[1][0]), 1); self.assertEqual(len(upright[1]), 2)
        self.assertEqual(len(views[0][90]), 1); self.assertEqual(len(views[2][0]), 0)

    def test_miss_reasons(self):
        box = np.array([0., 0., 10., 10.])
        cases = [([[0, 0, 10, 10, .9, 0]], 'found'), ([[0, 0, 10, 10, .2, 0]], 'low_confidence'),
                 ([[0, 0, 10, 10, .9, 59]], 'other_class_box'), ([[0, 0, 4, 10, .9, 0]], 'poor_box'), ([], 'nothing')]
        for rows, expected in cases:
            self.assertEqual(miss_reason(box, self.rows(*rows), .4)[0], expected)


class SelectionTests(unittest.TestCase):
    classes = ['lying', 'sitting']

    def option(self, threshold, passes, lying, sitting, unmatched):
        return {'threshold': threshold, 'passes': passes, 'recall': {'lying': lying, 'sitting': sitting}, 'unmatched_per_image': unmatched}

    def test_gates_remove_noisy_options_and_recall_losses(self):
        options = {'U40': self.option(.4, 1, .80, .95, .10), 'U10': self.option(.1, 1, .95, .97, .90),
                   'R40': self.option(.4, 3, .92, .90, .12), 'U25': self.option(.25, 1, .88, .96, .20)}
        chosen, passing = select(options, self.classes)
        self.assertEqual(chosen, 'U25'); self.assertEqual(passing, ['U25', 'U40'])

    def test_ties_prefer_one_pass_and_then_the_higher_threshold(self):
        options = {'U40': self.option(.4, 1, .80, .95, .10), 'U30': self.option(.3, 1, .90, .95, .12),
                   'U25': self.option(.25, 1, .905, .95, .15), 'R40': self.option(.4, 3, .908, .95, .12)}
        self.assertEqual(select(options, self.classes)[0], 'U30')


if __name__ == '__main__':
    unittest.main()
