import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'external_validation'), str(ROOT/'training'/'datasets'), str(ROOT/'training'/'lying_detection')]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = load('sentinel_bench', ROOT/'sentinel-data'/'sentinel-bench'/'sentinel_bench.py')
mci = load('sentinel_mci', ROOT/'sentinel-data'/'sentinel-mci'/'sentinel_mci.py')


def write_png_header(path, width, height):
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+struct.pack('>I', 13)+b'IHDR'+struct.pack('>II', width, height)+b'\x08\x02\x00\x00\x00')


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))


class BenchGeometry(unittest.TestCase):
    def test_matches_the_study_code(self):
        from posture_head import box_iou
        from evaluate_c2a import greedy_match, recall_gain
        rng = np.random.default_rng(0)

        def random_boxes(count):
            # Sorting each (x, y) column of two corners gives x1 <= x2 and y1 <= y2.
            return np.sort(rng.uniform(0, 100, (count, 2, 2)).astype(np.float32), axis=1).reshape(-1, 4)
        for _ in range(50):
            truth, boxes = random_boxes(rng.integers(0, 5)), random_boxes(rng.integers(0, 6))
            np.testing.assert_array_equal(bench.greedy_match(truth, boxes, .2), greedy_match(truth, boxes, .2))
            if len(truth) and len(boxes):
                np.testing.assert_array_equal(bench.box_iou(truth[0], boxes), box_iou(truth[0], boxes))
        images = np.repeat(np.arange(30), 2)
        first, second = rng.random(60) < .5, rng.random(60) < .7
        mask = rng.random(60) < .6
        self.assertEqual(bench.recall_gain(first.astype(float), second.astype(float), images, mask),
                         recall_gain(first.astype(float), second.astype(float), images, mask))


class BenchTracks(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def efpds(self):
        data = self.root/'efpds'
        (data/'split4').mkdir(parents=True)
        frames = {'split4/a': '1 10 50 10 30\n-1 60 80 0 60\n', 'split4/b': '', 'split4/c': '1 0 120 0 20\n'}
        for name, text in frames.items():
            (data/f'{name}.txt').write_text(text)
            write_png_header(data/f'{name}.png', 100, 100)
        images = [{'image': n, 'split_group': 'split4'} for n in frames]
        return data, images

    def test_efpds_truth_and_scores(self):
        data, images = self.efpds()
        truth = bench.efpds_truth(data, images)
        np.testing.assert_array_equal(truth['split4/a'][0], [[10, 10, 50, 30], [60, 0, 80, 60]])
        np.testing.assert_array_equal(truth['split4/c'][0], [[0, 0, 100, 20]])   # clipped to the image
        self.assertEqual(truth['split4/b'][0].shape, (0, 4))
        submission = self.root/'sub.jsonl'
        write_jsonl(submission, [{'image': 'split4/a', 'boxes': [[10, 10, 50, 30, .9], [0, 80, 5, 90, .5]]},
                                 {'image': 'split4/b', 'boxes': [[1, 1, 5, 5, .4]]}])
        boxes, missing = bench.read_submission(submission, images)
        self.assertEqual(missing, 1)
        report = bench.score_efpds(truth, images, boxes)
        self.assertEqual(report['fallen_recall'], .5)
        self.assertEqual(report['not_fallen_recall'], 0.)
        self.assertEqual(report['boxes_on_images_without_people'], 1)
        self.assertAlmostEqual(report['unmatched_boxes_per_image'], 2/3)
        self.assertEqual(report['people'], {'fallen': 2, 'not_fallen': 1})
        self.assertEqual(bench.truth_digest(truth, images), bench.truth_digest(bench.efpds_truth(data, images), images))
        compared = bench.compare('efpds_test', images, [boxes], [boxes], truth)
        self.assertEqual(compared['fallen']['gain'], 0.)

    def test_submission_checks(self):
        _, images = self.efpds()
        bad = self.root/'bad.jsonl'
        write_jsonl(bad, [{'image': 'split9/x', 'boxes': []}])
        with self.assertRaises(ValueError):
            bench.read_submission(bad, images)
        write_jsonl(bad, [{'image': 'split4/a', 'boxes': []}, {'image': 'split4/a', 'boxes': []}])
        with self.assertRaises(ValueError):
            bench.read_submission(bad, images)
        write_jsonl(bad, [{'image': 'split4/a', 'boxes': [[5, 5, 1, 1, .9]]}])
        with self.assertRaises(ValueError):
            bench.read_submission(bad, images)
        write_jsonl(bad, [{'image': 'split4/a', 'boxes': [[1, 1, 5, 5, .2], [1, 1, 6, 6, .6]]}])
        boxes, _ = bench.read_submission(bad, images, threshold=.5)
        self.assertEqual(len(boxes['split4/a']), 1)

    def test_polar_truth_and_scores(self):
        archive = self.root/'POLAR.zip'
        person = {'actions': {'lying': 1, 'sit': 0}, 'bndbox': {'xmin': 10, 'ymin': 20, 'xmax': 90, 'ymax': 60}}
        with zipfile.ZipFile(archive, 'w') as z:
            z.writestr('Annotations/test/a.json', json.dumps({'filename': 'a.jpg', 'width': 100, 'height': 100, 'persons': [person]}))
            z.writestr('Annotations/test/b.json', json.dumps({'filename': 'b.jpg', 'width': 100, 'height': 100,
                                                              'persons': [person | {'actions': {'stand': 1}}]}))
            z.writestr('Annotations/test/c.json', json.dumps({'filename': 'c.jpg', 'width': 100, 'height': 100, 'persons': [person, person]}))
        images = [{'image': 'images/test/a.jpg'}, {'image': 'images/test/b.jpg'}]
        truth = bench.polar_truth(archive, images)
        self.assertEqual(int(truth['images/test/b.jpg'][1][0]), 2)
        boxes = {'images/test/a.jpg': np.array([[10, 20, 90, 60, .9], [0, 0, 5, 5, .5]], np.float32),
                 'images/test/b.jpg': np.empty((0, 5), np.float32)}
        report = bench.score_polar(truth, images, boxes)
        self.assertEqual(report['recall']['lying'], 1.)
        self.assertEqual(report['recall']['standing'], 0.)
        self.assertEqual(report['unmatched_boxes_per_image'], .5)
        with self.assertRaises(ValueError):
            bench.polar_truth(archive, [{'image': 'images/test/c.jpg'}])

    def test_aider_counts(self):
        images = [{'image': 'AIDER/fire/1.jpg', 'scene': 'fire'}, {'image': 'AIDER/normal/1.jpg', 'scene': 'normal'}]
        boxes = {'AIDER/fire/1.jpg': np.zeros((2, 5), np.float32), 'AIDER/normal/1.jpg': np.zeros((0, 5), np.float32)}
        report = bench.score_aider(images, boxes)
        self.assertEqual(report['all_scenes'], {'boxes_per_image': 1., 'images_with_a_box': .5, 'images': 2})
        self.assertEqual(report['by_scene']['fire']['boxes_per_image'], 2.)


class BenchBuild(unittest.TestCase):
    def test_release_guard_and_close(self):
        import build_bench
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            write_jsonl(folder/'splits'/'efpds_test.jsonl', [{'image': 'x', 'split_group': 'split4'}])
            write_jsonl(folder/'baselines'/'efpds_test'/'U40.jsonl', [{'image': 'x', 'boxes': []}])
            build_bench.assert_no_third_party(folder)
            write_jsonl(folder/'splits'/'efpds_test.jsonl', [{'image': 'x', 'fallen': True}])
            with self.assertRaises(ValueError):
                build_bench.assert_no_third_party(folder)
        self.assertTrue(build_bench.close({'a': [0.1, 2]}, {'a': [0.1+1e-15, 2]}))
        self.assertFalse(build_bench.close({'a': 0.1}, {'a': 0.1001}))

    def test_push_refuses_unready_folders(self):
        import push_to_hub
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            with self.assertRaises(SystemExit):
                push_to_hub.check_folder(folder)
            for name in push_to_hub.REQUIRED:
                (folder/name).write_text('x')
            (folder/'README.md').write_text('---\nlicense: other\nextra_gated_fields:\n---\n> **Status: planned.')
            with self.assertRaises(SystemExit):
                push_to_hub.check_folder(folder)
            (folder/'README.md').write_text('---\nlicense: other\nextra_gated_fields:\n---\n')
            self.assertEqual(push_to_hub.check_folder(folder)[0], 3)


class DatasetCards(unittest.TestCase):
    def test_cards_ask_for_access_and_point_at_real_files(self):
        from huggingface_hub import DatasetCard
        for name in ('sentinel-bench', 'sentinel-mci'):
            data = DatasetCard.load(ROOT/'sentinel-data'/name/'README.md').data.to_dict()
            self.assertEqual((data['license'], data['license_name']), ('other', 'sentinel-research-data-license-1.0'))
            self.assertEqual(data['license_link'], 'LICENSE.md')
            self.assertTrue(any('non-commercial' in k for k in data['extra_gated_fields']))
        bench_card = DatasetCard.load(ROOT/'sentinel-data'/'sentinel-bench'/'README.md').data.to_dict()
        paths = {f['path'] for c in bench_card['configs'] for f in c['data_files']}
        self.assertEqual(paths, {f'splits/{t}.jsonl' for t in bench.TRACKS})
        self.assertIn('Status: planned', (ROOT/'sentinel-data'/'sentinel-mci'/'README.md').read_text())


class MciExample(unittest.TestCase):
    def test_shipped_example_follows_the_schema(self):
        errors, warnings = mci.validate(ROOT/'sentinel-data'/'sentinel-mci'/'example')
        self.assertEqual((errors, warnings), ([], []))

    def test_posture_maps_are_complete(self):
        self.assertEqual(set(mci.TO_POLAR), set(mci.POSTURES))
        self.assertTrue(mci.DOWN <= set(mci.POSTURES))
        self.assertEqual({mci.TO_POLAR[p] for p in mci.DOWN}, {'lying'})


class MciCollection(unittest.TestCase):
    """A small valid collection: three locations, separate people, two cameras' worth of frames."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        people = {'S001': ['P001', 'P002'], 'S002': ['P001', 'P003'], 'S003': ['P004'], 'S004': ['P005', 'P006']}
        locations = {'S001': 'L01', 'S002': 'L01', 'S003': 'L02', 'S004': 'L03'}
        consent = [{'participant_id': f'P00{i}', 'consent_version': 'TCLE-v1', 'signed': '2027-01-10', 'adult': True,
                    'scopes': ['research', 'controlled_release']} for i in range(1, 7)]
        consent[1]['scopes'].append('unblurred_release')
        write_jsonl(self.root/'consent'/'registry.jsonl', consent)
        reference = []
        for session, pids in people.items():
            (self.root/'sessions').mkdir(exist_ok=True)
            (self.root/'sessions'/f'{session}.json').write_text(json.dumps({
                'session_id': session, 'location_id': locations[session], 'date': '2027-01-10', 'scenario_id': 'collapse-1',
                'environment': 'outdoor', 'lighting': 'daylight', 'obscurant': 'none', 'debris_props': True,
                'cameras': [{'camera_id': 'C01', 'device': 'phone', 'mount': 'handheld', 'height_m': 1.4, 'width': 64, 'height': 48, 'fps': 30}]}))
            records = []
            for t in range(3):
                frame = f'{session}/C01/{t:06d}.jpg'
                path = self.root/'frames'/frame
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(f'{session}{t}'.encode())
                persons = [{'track_id': k, 'participant_id': pid, 'role': 'casualty', 'box_xyxy': [2+k, 2, 20+k, 40],
                            'posture': 'lying_side' if k == 0 else 'standing', 'posture_uncertain': False, 'occlusion': 'none', 'truncated': False}
                           for k, pid in enumerate(pids)]
                records.append({'frame': frame, 'sha256': mci.sha256(path), 'session_id': session, 'camera_id': 'C01', 'time_s': t*.5,
                                'width': 64, 'height': 48, 'annotator': 'A01', 'faces_blurred': True, 'persons': persons})
            write_jsonl(self.root/'labels'/f'{session}.jsonl', records)
            reference += [{'session_id': session, 'participant_id': pid, 'card_id': 'K1', 'scripted_ambulatory': False,
                           'start_category': 'immediate', 'assessor': 'R01', 'assessor_certification': 'APH'} for pid in pids]
        write_jsonl(self.root/'reference'/'start.jsonl', reference)

    def tearDown(self):
        self.dir.cleanup()

    def edit_labels(self, session, change):
        path = self.root/'labels'/f'{session}.jsonl'
        records = mci.read_jsonl(path)
        change(records)
        write_jsonl(path, records)

    def test_valid_collection(self):
        errors, warnings = mci.validate(self.root, hash_frames=True)
        self.assertEqual(errors, [])
        self.assertEqual(warnings, [])

    def test_errors_are_found(self):
        def corrupt(records):
            records[0]['persons'][0]['box_xyxy'] = [2, 2, 90, 40]
            records[1]['persons'][0]['participant_id'] = 'P099'
            records[2]['persons'][0]['posture'] = 'lying'
            records[2]['width'] = 640
        self.edit_labels('S001', corrupt)
        errors, _ = mci.validate(self.root)
        text = '\n'.join(errors)
        for expected in ('box outside', 'no consent record', "'lying' not in", 'frame size differs', 'changes participant'):
            self.assertIn(expected, text)
        (self.root/'frames'/'S002'/'C01'/'000000.jpg').write_bytes(b'changed')
        self.assertIn('checksum differs', '\n'.join(mci.validate(self.root, hash_frames=True)[0]))

    def test_split_keeps_places_and_people_apart(self):
        result = mci.split(self.root)
        self.assertEqual(result['groups'], 3)
        self.assertEqual(result['sessions']['S001'], result['sessions']['S002'])
        self.assertEqual(len(set(result['sessions'].values())), 3)
        self.edit_labels('S004', lambda r: [p.update(participant_id='P004') for x in r for p in x['persons'][:1]])
        with self.assertRaises(ValueError):
            mci.split(self.root)

    def test_agreement(self):
        labels = mci.read_jsonl(self.root/'labels'/'S001.jsonl')
        write_jsonl(self.root/'double'/'A01'/'S001.jsonl', labels)
        for r in labels:
            r['persons'][1]['posture'] = 'sitting'
        write_jsonl(self.root/'double'/'A02'/'S001.jsonl', labels)
        result = mci.agreement(self.root, 'A01', 'A02')
        self.assertEqual(result['people_both'], 6)
        self.assertEqual(result['posture_agreement'], .5)
        self.assertEqual(result['down_kappa'], 1.)
        self.assertEqual(result['mean_box_iou'], 1.)

    def test_package_leaves_out_frames_it_may_not_release(self):
        def mixed(records):
            records[0]['faces_blurred'] = False                       # P001 has no unblurred consent
            records[1]['persons'].append(records[1]['persons'][0] | {'track_id': 9, 'participant_id': 'unknown'})
        self.edit_labels('S001', mixed)
        registry = mci.read_jsonl(self.root/'consent'/'registry.jsonl')
        registry[4]['withdrawn'] = '2027-02-01'                       # P005, in S004
        write_jsonl(self.root/'consent'/'registry.jsonl', registry)
        splits = mci.split(self.root)
        summary = mci.package(self.root, splits, self.root/'release')
        self.assertEqual(summary['dropped_frames'], {'face not blurred': 1, 'unidentified person in frame': 1, 'participant withdrew': 3})
        self.assertEqual(sum(summary['frames'].values()), 12-5)
        rows = [r for s in mci.SPLITS if (self.root/'release'/'data'/s/'metadata.jsonl').exists()
                for r in mci.read_jsonl(self.root/'release'/'data'/s/'metadata.jsonl')]
        self.assertEqual(len(rows), 7)
        self.assertTrue(all((self.root/'release'/'data'/splits['sessions'][r['session_id']]/r['file_name']).exists() for r in rows))
        self.assertEqual({p['posture_polar'] for r in rows for p in r['persons']}, {'lying', 'standing'})
        released = {(r['session_id'], r['participant_id']) for r in mci.read_jsonl(self.root/'release'/'reference.jsonl')}
        self.assertNotIn(('S004', 'P005'), released)
        self.assertTrue((self.root/'release'/'checksums.sha256').exists())


if __name__ == '__main__':
    unittest.main()
