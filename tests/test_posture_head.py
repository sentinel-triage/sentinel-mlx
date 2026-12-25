import importlib.util
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch
import mlx.core as mx
import numpy as np
from PIL import Image
from posture_head import (CLASSES, ROI_CHANNELS, ROI_SIZE, VARIANTS, PostureHead, SinglePassPosture,
                          box_geometry, forward_with_features, load_head, roi_align, save_head)
from temporal_tracking import PostureClock

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT/'models'/'yolo26n.npz'


class RoiAlignTests(unittest.TestCase):
    def ramp(self, height=40, width=60):
        # Each cell holds its own center coordinates in input pixels at stride 8.
        xs, ys = np.meshgrid((np.arange(width)+.5)*8, (np.arange(height)+.5)*8)
        return mx.array(np.stack([xs, ys], axis=-1).astype(np.float32))

    def test_samples_requested_region_in_input_coordinates(self):
        box = [80., 160., 240., 320.]
        out = np.array(roi_align(self.ramp(), mx.array([box]), 8))[0]
        self.assertEqual(out.shape, (ROI_SIZE, ROI_SIZE, 2))
        expected = (np.arange(ROI_SIZE)+.5)/ROI_SIZE
        np.testing.assert_allclose(out[0, :, 0], 80+160*expected, atol=1e-3)
        np.testing.assert_allclose(out[:, 0, 1], 160+160*expected, atol=1e-3)

    def test_boxes_are_independent_and_clamped_to_the_map(self):
        boxes = mx.array([[80., 160., 240., 320.], [-400., -400., 4000., 4000.]])
        batch = np.array(roi_align(self.ramp(), boxes, 8))
        np.testing.assert_allclose(batch[0], np.array(roi_align(self.ramp(), boxes[:1], 8))[0], atol=1e-4)
        self.assertGreaterEqual(batch[1, :, :, 0].min(), 4)
        self.assertLessEqual(batch[1, :, :, 0].max(), 59.5*8)

    def test_geometry_separates_wide_and_tall_boxes(self):
        g = box_geometry([[0, 0, 100, 50], [0, 0, 50, 100]], 200, 100)
        self.assertLess(g[0, 0], 0); self.assertGreater(g[1, 0], 0)
        self.assertAlmostEqual(float(g[0, 1]), float(np.log(.25)), places=5)


class HeadTests(unittest.TestCase):
    def test_every_variant_scores_a_batch_and_survives_a_roundtrip(self):
        rois = mx.array(np.random.default_rng(0).normal(size=(3, ROI_SIZE, ROI_SIZE, ROI_CHANNELS)).astype(np.float32))
        geometry = mx.array(np.zeros((3, 2), dtype=np.float32))
        for variant in VARIANTS:
            head = PostureHead(variant, np.ones(ROI_CHANNELS, np.float32), 2*np.ones(ROI_CHANNELS, np.float32))
            head.eval()
            self.assertEqual(head(rois, geometry).shape, (3, len(CLASSES)))
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder)/'head.safetensors'
                save_head(head, path, seed=1)
                loaded = load_head(path)
            self.assertEqual(loaded.variant, variant)
            np.testing.assert_allclose(np.array(head(rois, geometry)), np.array(loaded(rois, geometry)), atol=1e-6)

    def test_feature_statistics_are_not_trained(self):
        trainable = PostureHead('multiscale').trainable_parameters()
        self.assertNotIn('mean', trainable); self.assertNotIn('std', trainable)

    def test_geometry_only_reaches_the_geometry_variant(self):
        rois = mx.zeros((1, ROI_SIZE, ROI_SIZE, ROI_CHANNELS))
        a, b = mx.array([[0., 0.]]), mx.array([[3., -3.]])
        for variant, differs in [('multiscale', False), ('multiscale_geometry', True), ('blueprint', False)]:
            head = PostureHead(variant); head.eval()
            changed = not np.allclose(np.array(head(rois, a)), np.array(head(rois, b)))
            self.assertEqual(changed, differs, variant)


@unittest.skipUnless(WEIGHTS.exists(), 'needs models/yolo26n.npz')
class SinglePassTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from yolo26mlx import YOLO
        cls.yolo = YOLO(str(WEIGHTS), verbose=False)
        cls.frame = np.random.default_rng(0).integers(0, 255, (360, 640, 3), dtype=np.uint8)
        cls.frame[100:300, 200:320] = 200

    def test_forward_matches_the_detector_and_exposes_the_neck(self):
        runner = SinglePassPosture(self.yolo, compiled=False)
        image, _, _ = runner.preprocess(self.frame)
        output, features = forward_with_features(self.yolo.model, image)
        np.testing.assert_array_equal(np.array(output), np.array(self.yolo.model._forward_once(image)))
        self.assertEqual([f.shape[-1] for f in features], [64, 128, 256])
        self.assertEqual([image.shape[1]//f.shape[1] for f in features], [8, 16, 32])

    def test_boxes_match_yolo_predict(self):
        expected = self.yolo.predict(self.frame, conf=.001)[0].boxes
        rows = np.column_stack((np.array(expected.xyxy).reshape(-1, 4), np.array(expected.conf).reshape(-1), np.array(expected.cls).reshape(-1)))
        rows = rows[rows[:, 5] == 0]
        detections, _ = SinglePassPosture(self.yolo, PostureHead('multiscale_geometry')).predict(self.frame, conf=.001)
        np.testing.assert_allclose(detections, rows, atol=1e-3)

    def test_probabilities_align_with_person_boxes(self):
        head = PostureHead('multiscale_geometry'); head.eval()
        detections, output = SinglePassPosture(self.yolo, head).predict(self.frame, conf=.001)
        self.assertEqual(len(detections), len(output))
        if len(output):
            np.testing.assert_allclose(output.sum(axis=1), 1, atol=1e-4)

    def test_rotated_passes_keep_upright_boxes_and_stay_inside_the_frame(self):
        runner = SinglePassPosture(self.yolo, PostureHead('multiscale_geometry'))
        upright, _ = runner.predict(self.frame, conf=.001)
        merged, output = runner.predict(self.frame, conf=.001, rotated=True)
        self.assertEqual(len(merged), len(output))
        self.assertGreaterEqual(len(merged), 1 if len(upright) else 0)
        self.assertTrue((merged[:, [0, 2]] <= self.frame.shape[1]+1e-3).all())
        self.assertTrue((merged[:, [1, 3]] <= self.frame.shape[0]+1e-3).all())
        self.assertTrue((merged[:, :4] >= -1e-3).all())

    def test_no_person_returns_empty_arrays(self):
        detections, output = SinglePassPosture(self.yolo, PostureHead('multiscale')).predict(self.frame, conf=1.0)
        self.assertEqual(detections.shape, (0, 6)); self.assertEqual(output.shape, (0, 4))

    def test_box_mapping_reads_the_same_person_in_pil_and_bgr_input(self):
        runner = SinglePassPosture(self.yolo, compiled=False)
        rgb = self.frame[:, :, ::-1].copy()
        box = np.array([[200., 100., 320., 300.]])
        rois = []
        for source in [self.frame, Image.fromarray(rgb)]:
            image, _, info = runner.preprocess(source)
            _, features = runner.forward(image)
            rois.append(np.array(runner.roi(features, box, info)))
        np.testing.assert_allclose(rois[0], rois[1], atol=1e-4)


class ClockTests(unittest.TestCase):
    def test_supplied_posture_replaces_the_aspect_rule(self):
        tall = np.array([0., 0., 10., 100.])
        observed = PostureClock().update([(1, tall, .9, 'LYING')], 1.0)
        self.assertEqual(observed[0].posture, 'LYING')
        self.assertEqual(PostureClock().update([(1, tall, .9)], 1.0)[0].posture, 'STANDING')


class WebcamHeadTests(unittest.TestCase):
    def test_demo_uses_the_head_instead_of_the_aspect_rule(self):
        stub = ModuleType('yolo26mlx'); stub.YOLO = Mock()
        with patch.dict(sys.modules, {'yolo26mlx': stub}):
            spec = importlib.util.spec_from_file_location('sentinel_demo_head_test', ROOT/'webcam_demo.py')
            demo = importlib.util.module_from_spec(spec); spec.loader.exec_module(demo)
        # A tall box: the aspect rule would say STANDING, the head says LYING, then OTHER.
        tall = np.array([[20, 50, 70, 150, .9, 0]], dtype=np.float32)
        runner = Mock()
        runner.predict.side_effect = [(tall, np.array([[.7, .1, .1, .1]], dtype=np.float32)),
                                      (tall, np.array([[.1, .1, .1, .7]], dtype=np.float32))]
        capture = Mock(); capture.isOpened.return_value = True
        capture.read.side_effect = [(True, np.zeros((480, 640, 3), np.uint8)),
                                    (True, np.zeros((480, 640, 3), np.uint8)), (False, None)]
        with patch.object(demo, 'YOLO'), patch('posture_head.load_head'), \
                patch('posture_head.SinglePassPosture', return_value=runner), \
                patch.object(demo.cv2, 'VideoCapture', return_value=capture), \
                patch.object(demo.cv2, 'namedWindow'), patch.object(demo.cv2, 'imshow') as display, \
                patch.object(demo.cv2, 'waitKey', return_value=-1), patch.object(demo.cv2, 'destroyAllWindows'), \
                patch.object(demo, 'render_sidebar', wraps=demo.render_sidebar) as sidebar, \
                patch.object(sys, 'argv', ['webcam_demo.py', '--posture-head', 'head.safetensors']):
            demo.main()
        self.assertEqual(display.call_count, 2)
        first, second = [call.args[3].copy() for call in sidebar.call_args_list]
        self.assertEqual(first['LYING'], 1); self.assertEqual(second['OTHER'], 1)
        self.assertEqual(first['STANDING'] + second['STANDING'], 0)
        self.assertEqual(runner.predict.call_args.kwargs, {'conf': demo.CONF_THRESHOLD, 'rotated': False})
        capture.release.assert_called_once()


class WebcamRotatedTests(unittest.TestCase):
    def load_demo(self):
        stub = ModuleType('yolo26mlx'); stub.YOLO = Mock()
        with patch.dict(sys.modules, {'yolo26mlx': stub}):
            spec = importlib.util.spec_from_file_location('sentinel_demo_rotated_test', ROOT/'webcam_demo.py')
            demo = importlib.util.module_from_spec(spec); spec.loader.exec_module(demo)
        return demo

    def test_rotated_detection_uses_its_threshold_and_shows_low_confidence_boxes(self):
        demo = self.load_demo()
        box = np.array([[20, 50, 70, 150, .35, 0]], dtype=np.float32)
        runner = Mock(); runner.predict.return_value = (box, np.array([[.7, .1, .1, .1]], dtype=np.float32))
        capture = Mock(); capture.isOpened.return_value = True
        capture.read.side_effect = [(True, np.zeros((480, 640, 3), np.uint8)), (False, None)]
        with patch.object(demo, 'YOLO'), patch('posture_head.load_head'), \
                patch('posture_head.SinglePassPosture', return_value=runner), \
                patch.object(demo.cv2, 'VideoCapture', return_value=capture), \
                patch.object(demo.cv2, 'namedWindow'), patch.object(demo.cv2, 'imshow'), \
                patch.object(demo.cv2, 'waitKey', return_value=-1), patch.object(demo.cv2, 'destroyAllWindows'), \
                patch.object(demo, 'render_sidebar', wraps=demo.render_sidebar) as sidebar, \
                patch.object(sys, 'argv', ['webcam_demo.py', '--posture-head', 'h', '--rotated-detection']):
            demo.main()
        self.assertEqual(runner.predict.call_args.kwargs, {'conf': demo.ROTATED_CONF_THRESHOLD, 'rotated': True})
        self.assertEqual(sidebar.call_args.args[3]['LYING'], 1)

    def test_rotated_detection_rejects_unevaluated_combinations(self):
        demo = self.load_demo()
        for argv in (['--rotated-detection'], ['--posture-head', 'h', '--rotated-detection', '--track']):
            with patch.object(sys, 'argv', ['webcam_demo.py', *argv]), patch('sys.stderr'), self.assertRaises(SystemExit):
                demo.main()

    def run_demo_once(self, demo, argv):
        box = np.array([[20, 50, 70, 150, .12, 0]], dtype=np.float32)
        runner = Mock(); runner.predict.return_value = (box, np.array([[.7, .1, .1, .1]], dtype=np.float32))
        capture = Mock(); capture.isOpened.return_value = True
        capture.read.side_effect = [(True, np.zeros((480, 640, 3), np.uint8)), (False, None)]
        with patch.object(demo, 'YOLO') as yolo, patch('posture_head.load_head'), \
                patch('posture_head.SinglePassPosture', return_value=runner), \
                patch.object(demo.cv2, 'VideoCapture', return_value=capture), \
                patch.object(demo.cv2, 'namedWindow'), patch.object(demo.cv2, 'imshow'), \
                patch.object(demo.cv2, 'waitKey', return_value=-1), patch.object(demo.cv2, 'destroyAllWindows'), \
                patch.object(demo, 'render_sidebar', wraps=demo.render_sidebar) as sidebar, \
                patch.object(sys, 'argv', ['webcam_demo.py', *argv]):
            demo.main()
        return yolo, runner, sidebar

    def test_fine_tuned_weights_load_at_their_frozen_threshold_in_one_pass(self):
        demo = self.load_demo()
        yolo, runner, sidebar = self.run_demo_once(demo, ['--posture-head', 'h', '--detector-weights', 'runs/x/yolo26n.npz'])
        yolo.assert_called_once_with('runs/x/yolo26n.npz')
        self.assertEqual(runner.predict.call_args.kwargs, {'conf': demo.FINE_TUNED_CONF_THRESHOLD, 'rotated': False})
        self.assertEqual(sidebar.call_args.args[3]['LYING'], 1)

    def test_the_default_detector_and_threshold_do_not_change(self):
        demo = self.load_demo()
        yolo, runner, _ = self.run_demo_once(demo, ['--posture-head', 'h'])
        yolo.assert_called_once_with(demo.MODEL_PATH)
        self.assertEqual(runner.predict.call_args.kwargs, {'conf': demo.CONF_THRESHOLD, 'rotated': False})

    def test_fine_tuned_weights_reject_unevaluated_combinations(self):
        demo = self.load_demo()
        for extra in (['--track'], ['--posture-head', 'h', '--rotated-detection']):
            with patch.object(sys, 'argv', ['webcam_demo.py', '--detector-weights', 'w', *extra]), patch('sys.stderr'), self.assertRaises(SystemExit):
                demo.main()


if __name__ == '__main__':
    unittest.main()
