"""Audit POLAR original JSON, deduplicate source images, create capped crop pilot."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import zipfile
import numpy as np
from PIL import Image
from scipy.fft import dctn

CLASSES = ['lying', 'sitting', 'standing', 'other']
MAP = {'lying': 0, 'sit': 1, 'stand': 2, 'squat': 3, 'run': 3, 'stretch': 3, 'walk': 3, 'jump': 3, 'bendover': 3}
SOURCE_ORDER = ['squat', 'run', 'sit', 'stretch', 'walk', 'jump', 'bendover', 'stand', 'lying']
REVISION = '19442e2dc5771c362f97074002bc3b7d4a694b55'


def source_key(name):
    # Same Getty asset may appear under several queried actions/page numbers.
    match = re.search(r'_getty_p\d+_(.+)$', name)
    return 'getty:'+match.group(1).lower() if match else re.sub(r'^\[[^]]+\]_', '', name).lower()


def validate_person(person, width, height):
    active = [k for k, v in person['actions'].items() if v]
    if len(active) != 1 or active[0] not in MAP:
        return None
    b = person['bndbox']
    box = [float(b[k]) for k in ['xmin', 'ymin', 'xmax', 'ymax']]
    if not all(math.isfinite(v) for v in box): return None
    if box[0] < 0 or box[1] < 0 or box[2] > width or box[3] > height: return None
    if box[2]-box[0] < 16 or box[3]-box[1] < 16: return None
    return active[0], box


class Groups:
    def __init__(self, count): self.parent = list(range(count))
    def root(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]; i = self.parent[i]
        return i
    def join(self, i, j): self.parent[self.root(j)] = self.root(i)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--zip', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--seed', type=int, default=42)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=False)
    z = zipfile.ZipFile(a.zip)
    annotations = sorted(n for n in z.namelist() if n.startswith('Annotations/') and n.endswith('.json'))
    invalid = Counter()
    def inspect(name):
        x = json.loads(z.read(name)); split = name.split('/')[1]
        image_name = 'images/'+split+'/'+x['filename']
        try:
            raw = z.read(image_name)
            with Image.open(io.BytesIO(raw)) as opened:
                image = opened.convert('RGB'); image.load()
            if image.size != (x['width'], x['height']): return {'error': 'dimension_mismatch'}
            pixels = np.asarray(image.resize((32, 32), Image.Resampling.LANCZOS).convert('L'), dtype=float)
            coeff = dctn(pixels, norm='ortho')[:8, :8].flatten()
            bits = coeff > np.median(coeff[1:]); bits[0] = False
            phash = int.from_bytes(np.packbits(bits).tobytes(), 'big')
            digest = hashlib.sha256(image.tobytes()+str(image.size).encode()).hexdigest()
            return {'source_image': image_name, 'original': x.get('originalname', x['filename']),
                    'split': split, 'sha256': hashlib.sha256(raw).hexdigest(), 'pixel_sha256': digest,
                    'phash': phash, 'width': image.width, 'height': image.height, 'persons': x['persons']}
        except (OSError, ValueError, KeyError) as e: return {'error': type(e).__name__}
    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, row in enumerate(pool.map(inspect, annotations)):
            if 'error' in row: invalid[row['error']] += 1
            else: rows.append(row)
            if (i+1) % 5000 == 0: print('Audited', i+1, 'images', flush=True)
    groups = Groups(len(rows)); exact = {}; buckets = defaultdict(list); links = Counter()
    # Five disjoint bit bands guarantee a match candidate for Hamming distance <=4.
    bands = [(0, 13), (13, 13), (26, 13), (39, 13), (52, 12)]
    for i, row in enumerate(rows):
        for key in ['original', 'sha256', 'pixel_sha256']:
            value = source_key(row[key]) if key == 'original' else row[key]
            token = (key, value)
            if token in exact: groups.join(i, exact[token]); links[key] += 1
            else: exact[token] = i
        code = row['phash']; candidates = set()
        for band, (shift, size) in enumerate(bands): candidates.update(buckets[(band, (code>>shift)&((1<<size)-1))])
        for j in candidates:
            if (code ^ rows[j]['phash']).bit_count() <= 4:
                groups.join(i, j); links['phash_distance_le_4'] += 1
        for band, (shift, size) in enumerate(bands): buckets[(band, (code>>shift)&((1<<size)-1))].append(i)
    clusters = defaultdict(list)
    for i in range(len(rows)): clusters[groups.root(i)].append(i)
    priority = {'train': 0, 'val': 1, 'test': 2}; retained = []; removed = []
    for members in clusters.values():
        # Keep only one image per duplicate cluster, preferentially held-out data.
        keep = sorted(members, key=lambda i: (-priority[rows[i]['split']], rows[i]['source_image']))[0]
        rows[keep]['group_id'] = hashlib.sha256('|'.join(sorted(rows[i]['source_image'] for i in members)).encode()).hexdigest()
        retained.append(rows[keep])
        removed.extend(rows[i]['source_image'] for i in members if i != keep)
    candidates = defaultdict(list); label_mismatches = 0; invalid_people = 0
    for row in retained:
        for index, person in enumerate(row['persons']):
            valid = validate_person(person, row['width'], row['height'])
            if valid is None: invalid_people += 1; continue
            action, box = valid
            sample = {k: row[k] for k in ['source_image', 'original', 'split', 'sha256', 'pixel_sha256', 'group_id']}
            sample.update(person_index=index, source_action=action, class_id=MAP[action], box=box)
            candidates[(row['split'], MAP[action])].append(sample)
        # Conversion audit: original JSON takes precedence over the mirror card.
        label_name = row['source_image'].replace('images/', 'labels/').rsplit('.', 1)[0]+'.txt'
        lines = z.read(label_name).decode().strip().splitlines()
        for person, line in zip(row['persons'], lines):
            active = [k for k,v in person['actions'].items() if v]
            if len(active) == 1 and SOURCE_ORDER[int(line.split()[0])] != active[0]: label_mismatches += 1
    rng = random.Random(a.seed); selected = []; counts = {}
    for split, cap in [('train', 1200), ('val', 250), ('test', 300)]:
        for class_id in range(4):
            pool = sorted(candidates[(split, class_id)], key=lambda r: (r['source_image'], r['person_index']))
            rng.shuffle(pool); chosen = pool[:cap]
            if len(chosen) < 50: raise ValueError(f'Insufficient data: {split}/{class_id}')
            selected.extend(chosen); counts[split+'/'+CLASSES[class_id]] = len(chosen)
    for i, sample in enumerate(selected):
        with Image.open(io.BytesIO(z.read(sample['source_image']))) as opened:
            image = opened.convert('RGB')
        box = sample['box']
        crop = image.crop((math.floor(box[0]), math.floor(box[1]), math.ceil(box[2]), math.ceil(box[3])))
        crop_path = Path('crops')/sample['split']/f'{Path(sample["source_image"]).stem}_{sample["person_index"]}.jpg'
        (a.out/crop_path).parent.mkdir(parents=True, exist_ok=True)
        crop.save(a.out/crop_path, quality=95)
        sample['crop'] = crop_path.as_posix()
        sample['crop_sha256'] = hashlib.sha256((a.out/crop_path).read_bytes()).hexdigest()
    archive_hash = hashlib.file_digest(a.zip.open('rb'), 'sha256').hexdigest()
    audit = {'source': 'POLAR, Ma & Liang (2021), doi:10.17632/hvnsh7rwz7.1',
             'mirror_revision': REVISION, 'archive_sha256': archive_hash,
             'license_declared_by_original_repository': 'CC BY 4.0',
             'rights_limit': 'Original filenames include Getty assets; repository declaration is not an independent rights audit. No images redistributed.',
             'images_in_archive': len(annotations), 'invalid_images': dict(invalid),
             'duplicates_removed': len(removed), 'duplicate_link_counts': dict(links),
             'invalid_or_ambiguous_or_small_people': invalid_people, 'yolo_json_class_mismatches': label_mismatches,
             'selected_counts': counts, 'seed': a.seed, 'classes': CLASSES,
             'mapping': MAP, 'deduplication': 'source asset ID, raw/pixel SHA256, transitive pHash Hamming<=4; keep test then val then train',
             'split_limit': 'Original split preserved. No subject/session IDs; near-duplicate audit cannot establish scene or subject independence.',
             'label_limit': 'Original action annotations. Other groups six remaining actions; walking is not evidence of minor injury.'}
    (a.out/'manifest.json').write_text(json.dumps({'audit': audit, 'samples': selected}, indent=2))
    (a.out/'audit.json').write_text(json.dumps(audit, indent=2))
    (a.out/'removed_duplicates.json').write_text(json.dumps(removed, indent=2))
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == '__main__': main()
