import json
from pathlib import Path
import tempfile
import unittest
from pipeline import audit, prepare


class DatasetAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.manifest = self.root / 'manifest.json'
        self.data = {'names': ['person'], 'samples': []}
        for i, split in enumerate(('train', 'val', 'test')):
            # Audit fixtures only: image decoding is explicitly outside this unit test.
            (self.root / f'{i}.jpg').write_bytes(f'fixture-{i}'.encode())
            (self.root / f'{i}.txt').write_text('0 0.5 0.5 0.5 0.5\n')
            self.data['samples'].append(dict(image=f'{i}.jpg', label=f'{i}.txt',
                split=split, scene_id=f'scene-{i}', session_id=f'session-{i}',
                subject_ids=[f'subject-{i}'], rights_reference='fixture'))
        self.save()

    def save(self):
        self.manifest.write_text(json.dumps(self.data))

    def test_valid_prepare(self):
        path = prepare(self.manifest, self.root / 'prepared')
        self.assertEqual(audit(self.manifest)[2]['train'], [1])
        self.assertEqual(json.loads(path.read_text())['names'], ['person'])
        self.assertEqual(len(list((path.parent / 'labels').rglob('*.txt'))), 3)

    def test_group_leakage(self):
        self.data['samples'][1]['subject_ids'] = ['subject-0']
        self.save()
        with self.assertRaisesRegex(ValueError, 'leakage'):
            audit(self.manifest)

    def test_duplicate_content(self):
        (self.root / '1.jpg').write_bytes((self.root / '0.jpg').read_bytes())
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            audit(self.manifest)

    def test_invalid_boxes(self):
        for text in ('0 nan 0.5 0.2 0.2', '0 0.1 0.5 0.8 0.5', '1 0.5 0.5 0.5 0.5'):
            with self.subTest(text=text):
                (self.root / '0.txt').write_text(text)
                with self.assertRaises(ValueError):
                    audit(self.manifest)

    def test_empty_dataset(self):
        self.data['samples'] = []
        self.save()
        with self.assertRaisesRegex(ValueError, 'No samples'):
            audit(self.manifest)

    def test_missing_class(self):
        (self.root / '2.txt').write_text('')
        with self.assertRaisesRegex(ValueError, 'Every class'):
            audit(self.manifest)

    def test_no_overwrite(self):
        target = self.root / 'prepared'
        prepare(self.manifest, target)
        with self.assertRaisesRegex(ValueError, 'exists'):
            prepare(self.manifest, target)

    def test_missing_rights(self):
        del self.data['samples'][0]['rights_reference']
        self.save()
        with self.assertRaisesRegex(ValueError, 'authorization'):
            audit(self.manifest)


if __name__ == '__main__':
    unittest.main()
