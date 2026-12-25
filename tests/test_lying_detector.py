from pathlib import Path
import sys
import tempfile
import unittest
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'posture'), str(ROOT/'training'/'lying_detector'), str(ROOT/'training'/'lying_detection')]
from compare_detectors import check_aligned, head_scores, paired_recall, spread
from posture_head import rotate_view, unrotate_boxes
from prepare_train import other_people, read_fpds_label
from score_options import save_outcomes
from select_detector import choose, measures, needs_stage_two, passes, score
from train_detector import (BATCH, EPOCHS, LEARNING_RATE, MAX_LABELS, POLAR_OTHERS_PER_CLASS, WARMUP_STEPS, TrainableAverage, collate, epoch_indices,
                            freeze_batch_norm_statistics, learning_rate, letterbox, mirror_boxes, rotate_boxes, set_trainable)


class BoxTests(unittest.TestCase):
    boxes = np.array([[10., 20., 40., 90.], [0., 0., 5., 5.]], dtype=np.float32)

    def test_rotation_is_the_inverse_of_unrotate(self):
        for degrees in (90, 270):
            rotated = rotate_boxes(self.boxes, degrees, 200, 100)
            np.testing.assert_allclose(unrotate_boxes(rotated, degrees, 200, 100), self.boxes)

    def test_rotated_box_still_covers_the_marked_pixels(self):
        image = np.zeros((100, 200, 3), dtype=np.uint8); image[20:90, 10:40] = 255
        for degrees in (90, 270):
            turned = np.array(rotate_view(Image.fromarray(image), degrees))
            ys, xs = np.nonzero(turned[..., 0])
            box = rotate_boxes(self.boxes[:1], degrees, 200, 100)[0]
            np.testing.assert_allclose([xs.min(), ys.min(), xs.max()+1, ys.max()+1], box)

    def test_mirror(self):
        np.testing.assert_allclose(mirror_boxes(self.boxes[:1], 200)[0], [160, 20, 190, 90])

    def test_letterbox_normalizes_centered_boxes_and_drops_tiny_ones(self):
        image = Image.new('RGB', (320, 160))
        pixels, xywh = letterbox(image, [[0., 0., 320., 160.], [10., 10., 10.5, 10.5]])
        self.assertEqual(pixels.shape, (640, 640, 3))
        np.testing.assert_allclose(xywh, [[.5, .5, 1, .5]], atol=1e-6)


class SamplingTests(unittest.TestCase):
    records = [{'source': 'polar', 'group': 'lying'}]*5+[{'source': 'polar', 'group': 'other'}]*(POLAR_OTHERS_PER_CLASS+10)+[{'source': 'fpds', 'group': 'fallen'}]*3

    def test_every_lying_image_and_a_capped_sample_of_the_rest(self):
        chosen = epoch_indices(self.records, ['polar'], np.random.default_rng(0))
        self.assertEqual(len(chosen), 5+POLAR_OTHERS_PER_CLASS)
        self.assertEqual(sum(self.records[i]['group'] == 'lying' for i in chosen), 5)

    def test_fpds_frames_join_only_when_named(self):
        chosen = epoch_indices(self.records, ['polar', 'fpds'], np.random.default_rng(0))
        self.assertEqual(sum(self.records[i]['source'] == 'fpds' for i in chosen), 3)


class CollateTests(unittest.TestCase):
    def test_targets_are_padded_with_an_out_of_range_batch_index(self):
        samples = [(np.zeros((640, 640, 3), dtype=np.uint8), np.array([[.5, .5, .1, .1]], dtype=np.float32)),
                   (np.zeros((640, 640, 3), dtype=np.uint8), np.empty((0, 4), dtype=np.float32))]
        images, targets = collate(samples)
        self.assertEqual(images.shape, (2, 640, 640, 3))
        self.assertEqual(targets['bboxes'].shape, (MAX_LABELS, 4))
        self.assertEqual(targets['batch_idx'][:2].tolist(), [0, BATCH])
        self.assertEqual(int(targets['cls'].sum()), 0)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = [nn.Sequential(nn.Linear(2, 2), nn.BatchNorm(2)), nn.Sequential(nn.Linear(2, 2), nn.BatchNorm(2))]


class FreezingTests(unittest.TestCase):
    def test_head_scope_trains_only_the_last_layer_and_never_statistics(self):
        net = Tiny(); set_trainable(net, 'head')
        names = [k for k, _ in tree_flatten(net.trainable_parameters())]
        self.assertTrue(names and all(k.startswith('model.1.') for k in names))
        self.assertFalse(any('running' in k for k in names))

    def test_all_scope_trains_everything_except_statistics(self):
        net = Tiny(); set_trainable(net, 'all')
        names = [k for k, _ in tree_flatten(net.trainable_parameters())]
        self.assertTrue(any(k.startswith('model.0.') for k in names))
        self.assertFalse(any('running' in k for k in names))

    def test_statistics_stop_updating_when_frozen(self):
        net = Tiny(); net.train(); freeze_batch_norm_statistics(net)
        self.assertFalse(net.model[0].layers[1].training)

    def test_average_touches_only_trainable_weights(self):
        net = Tiny(); set_trainable(net, 'head')
        self.assertTrue(all(k.startswith('model.1.') for k in TrainableAverage(net).shadow))


class ScheduleTests(unittest.TestCase):
    def test_warmup_then_linear_decay(self):
        self.assertAlmostEqual(learning_rate(WARMUP_STEPS-1, 0), LEARNING_RATE)
        self.assertLess(learning_rate(0, 0), LEARNING_RATE/50)
        self.assertLess(learning_rate(10**6, EPOCHS-1), LEARNING_RATE/4)


class PseudoLabelTests(unittest.TestCase):
    def test_only_distinct_people_are_added(self):
        box = np.array([0., 0., 100., 100.])
        rows = np.array([[0., 0., 100., 100., .9, 0.], [10., 10., 40., 40., .8, 0.], [200., 0., 300., 100., .7, 0.]], dtype=np.float32)
        np.testing.assert_array_equal(other_people(box, rows), [[200, 0, 300, 100]])

    def test_fpds_label_columns(self):
        boxes, fallen = read_fpds_label('1 169 566 376 474\n')
        np.testing.assert_array_equal(boxes[0], [169, 376, 566, 474]); self.assertTrue(fallen[0])


def row(name, scope, data, threshold, fallen, lying, not_fallen=.56, unmatched=.05):
    return {'candidate': name, 'scope': scope, 'data': data, 'threshold': threshold, 'fallen': fallen, 'lying': lying,
            'others': {'sitting': .96, 'standing': .98, 'other': .96, 'not_fallen': not_fallen}, 'unmatched': {'polar': unmatched, 'fpds': unmatched}}


class SelectionTests(unittest.TestCase):
    base = row('U40', 'head', 'polar', .40, .44, .79)

    def test_measures_read_both_reports(self):
        polar = {'recall': {'lying': .8, 'sitting': .9, 'standing': .95, 'other': .85}, 'unmatched_per_image': .1}
        fpds = {'fallen_recall': .5, 'not_fallen_recall': .6, 'unmatched_boxes_per_image': .2}
        m = measures(polar, fpds)
        self.assertAlmostEqual(score(m), .65); self.assertEqual(m['unmatched'], {'polar': .1, 'fpds': .2}); self.assertEqual(m['others']['not_fallen'], .6)

    def test_gates_reject_extra_boxes_and_lost_recall(self):
        self.assertTrue(passes(row('a', 'head', 'polar', .3, .7, .85, unmatched=.25), self.base))
        self.assertFalse(passes(row('a', 'head', 'polar', .3, .7, .85, unmatched=.26), self.base))
        self.assertFalse(passes(row('a', 'head', 'polar', .3, .7, .85, not_fallen=.55), self.base))

    def test_ties_prefer_head_then_polar_only_then_higher_threshold(self):
        whole = row('w', 'all', 'polar', .4, .80, .90); head = row('h', 'head', 'polar', .3, .795, .90)
        self.assertEqual(choose([whole, head], self.base)['candidate'], 'h')
        both = row('b', 'head', 'polar-fpds', .4, .80, .90)
        self.assertEqual(choose([both, head], self.base)['candidate'], 'h')
        high = row('t', 'head', 'polar', .4, .79, .90)
        self.assertEqual(choose([head, high], self.base)['candidate'], 't')

    def test_a_clear_winner_beats_the_preferences(self):
        whole = row('w', 'all', 'polar', .4, .90, .90); head = row('h', 'head', 'polar', .3, .70, .90)
        self.assertEqual(choose([whole, head], self.base)['candidate'], 'w')

    def test_nothing_passes(self):
        self.assertIsNone(choose([row('a', 'head', 'polar', .3, .9, .9, not_fallen=.1)], self.base))

    def test_stage_two_runs_unless_a_passing_head_gets_halfway(self):
        reference = row('R30', 'head', 'polar', .3, .83, .90)
        halfway = (score(self.base)+score(reference))/2
        self.assertFalse(needs_stage_two([row('h', 'head', 'polar', .3, .75, .80)], self.base, reference)[0])
        self.assertTrue(needs_stage_two([row('h', 'head', 'polar', .3, .50, .80)], self.base, reference)[0])
        self.assertAlmostEqual(needs_stage_two([], self.base, reference)[1], halfway)
        self.assertTrue(needs_stage_two([], self.base, reference)[0])



class ComparisonTests(unittest.TestCase):
    @staticmethod
    def outcomes(**found):
        return {'names': np.array(['a', 'b', 'c', 'd']), 'images': np.arange(4), 'groups': np.array(['fallen', 'fallen', 'not_fallen', 'not_fallen']),
                **{f'found_{k}': np.array(v, dtype=bool) for k, v in found.items()}}

    def test_seeds_are_averaged_per_person_before_the_paired_difference(self):
        current = self.outcomes(U40=[0, 0, 1, 1], R30=[1, 1, 1, 1])
        tuned = [self.outcomes(U10=[1, 0, 1, 1]), self.outcomes(U10=[1, 1, 1, 0])]
        result = paired_recall(current, tuned, 'U10')
        self.assertEqual(result['fallen']['fine_tuned']['per_seed'], [.5, 1])
        self.assertAlmostEqual(result['fallen']['fine_tuned']['mean'], .75)
        self.assertAlmostEqual(result['fallen']['fine_tuned - U40']['gain'], .75)
        self.assertAlmostEqual(result['fallen']['fine_tuned - R30']['gain'], -.25)
        self.assertAlmostEqual(result['not_fallen']['fine_tuned - U40']['gain'], -.25)
        self.assertEqual(result['fallen']['people'], 2)

    def test_outcomes_for_different_people_are_refused(self):
        current, other = self.outcomes(U40=[0]*4, R30=[0]*4), self.outcomes(U10=[0]*4)
        other['names'] = np.array(['a', 'b', 'c', 'z'])
        with self.assertRaises(ValueError):
            check_aligned(current, other)
        with self.assertRaises(ValueError):
            paired_recall(current, [other], 'U10')

    def test_saved_outcomes_load_without_pickle(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'deep'/'outcomes.npz'
            save_outcomes(path, ['a', 'b'], np.arange(2), np.array(['lying', 'other']), {'U10': np.array([1, 0])})
            loaded = np.load(path)
        self.assertEqual(loaded['names'].tolist(), ['a', 'b'])
        self.assertEqual(loaded['found_U10'].dtype, bool)

    def test_spread_of_one_and_many_seeds(self):
        self.assertEqual(spread([.5])['sd'], 0)
        self.assertAlmostEqual(spread([0, 1])['mean'], .5)
        self.assertAlmostEqual(spread(v for v in (0, 1))['sd'], .7071067, places=5)

    def test_head_scores_average_the_posture_seeds(self):
        report = {'heads': {'a': {'macro_f1_missed_as_errors': .8, 'per_class': {'lying': {'f1': .6}}},
                            'b': {'macro_f1_missed_as_errors': .6, 'per_class': {'lying': {'f1': .8}}}}}
        self.assertAlmostEqual(head_scores(report)['head_macro_f1'], .7)
        self.assertAlmostEqual(head_scores(report)['head_lying_f1'], .7)


if __name__ == '__main__':
    unittest.main()
