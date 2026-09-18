import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np
from PIL import Image
import torch

path = Path(__file__).resolve().parents[1]/'training'/'posture'/'model.py'
spec = importlib.util.spec_from_file_location('posture_model_test', path)
model_module = importlib.util.module_from_spec(spec); spec.loader.exec_module(model_module)


class PostureTests(unittest.TestCase):
    def test_letterbox_preserves_orientation_and_padding(self):
        image = Image.new('RGB', (40, 100), (255, 0, 0))
        output = np.asarray(model_module.letterbox(image))
        self.assertEqual(output.shape, (160, 160, 3))
        self.assertEqual(output[80, 80].tolist(), [255, 0, 0])
        self.assertEqual(output[80, 0].tolist(), [114, 114, 114])
        tensor = model_module.tensor_image(image)
        self.assertEqual(tuple(tensor.shape), (3, 160, 160))
        self.assertEqual(tensor.max(), 1.)

    def test_metrics_penalize_missing_class(self):
        result = model_module.classification_metrics([0, 1, 2, 3], [0, 1, 2, 2])
        self.assertEqual(result['accuracy'], .75)
        self.assertEqual(result['per_class']['other']['recall'], 0)
        self.assertEqual(result['per_class']['standing']['precision'], .5)

    def test_model_batch_and_checkpoint_roundtrip(self):
        torch.set_num_threads(2)
        original = model_module.PostureNet().eval()
        restored = model_module.PostureNet().eval()
        restored.load_state_dict(original.state_dict())
        inputs = torch.rand(2, 3, 160, 160)
        with torch.inference_mode():
            expected = original(inputs)
            self.assertEqual(tuple(expected.shape), (2, 4))
            torch.testing.assert_close(expected, restored(inputs))
        self.assertLess(sum(p.numel() for p in original.parameters()), 1_100_000)



prepare_path = path.with_name('prepare.py')
prepare_spec = importlib.util.spec_from_file_location('posture_prepare_test', prepare_path)
prepare = importlib.util.module_from_spec(prepare_spec); prepare_spec.loader.exec_module(prepare)

class PreparationTests(unittest.TestCase):
    def test_same_source_asset_groups_across_action_queries(self):
        self.assertEqual(prepare.source_key('[stand]_getty_p8_123.jpg'), prepare.source_key('[sit]_getty_p99_123.jpg'))
        self.assertNotEqual(prepare.source_key('[sit]_getty_p99_124.jpg'), prepare.source_key('[sit]_getty_p99_123.jpg'))

    def test_ambiguous_and_out_of_bounds_are_excluded(self):
        person = {'actions': {'sit': 1}, 'bndbox': {'xmin': 10, 'ymin': 10, 'xmax': 40, 'ymax': 70}}
        self.assertEqual(prepare.validate_person(person, 100, 100)[0], 'sit')
        person['actions']['stand'] = 1
        self.assertIsNone(prepare.validate_person(person, 100, 100))
        person['actions']['stand'] = 0; person['bndbox']['xmax'] = 101
        self.assertIsNone(prepare.validate_person(person, 100, 100))

    def test_duplicate_groups_transitive(self):
        groups = prepare.Groups(4); groups.join(0, 1); groups.join(1, 2)
        self.assertEqual(groups.root(0), groups.root(2))
        self.assertNotEqual(groups.root(0), groups.root(3))

if __name__ == '__main__': unittest.main()
