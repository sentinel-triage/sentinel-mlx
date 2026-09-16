"""Audited local YOLO detection training; no clinical severity labels."""
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import shutil
import subprocess


def audit(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    data = json.loads(manifest_path.read_text())
    names = data['names']
    if not names or len(set(names)) != len(names) or not all(isinstance(n, str) and n for n in names):
        raise ValueError('names must be a nonempty list of unique class names')
    rows = data['samples']
    if not rows:
        raise ValueError('No samples: collect and annotate data before training')
    groups, hashes, images = {}, {}, set()
    counts = {s: [0] * len(names) for s in ('train', 'val', 'test')}
    resolved = []
    for row in rows:
        split = row['split']
        if split not in counts:
            raise ValueError('Invalid split')
        if not row.get('rights_reference'):
            raise ValueError('Each sample requires a rights/authorization reference')
        for field in ('scene_id', 'session_id', 'subject_ids'):
            if field not in row:
                raise ValueError('Missing grouping field: ' + field)
        if not row['scene_id'] or not row['session_id'] or not isinstance(row['subject_ids'], list):
            raise ValueError('Invalid grouping metadata')
        for field, values in [('scene_id', [row['scene_id']]), ('session_id', [row['session_id']]), ('subject_id', row['subject_ids'])]:
            for value in values:
                if not isinstance(value, str) or not value:
                    raise ValueError('Group identifiers must be nonempty strings')
                key = (field, value)
                if key in groups and groups[key] != split:
                    raise ValueError('Group leakage across splits: ' + str(key))
                groups[key] = split
        image = (manifest_path.parent / row['image']).resolve()
        label = (manifest_path.parent / row['label']).resolve()
        if not image.is_file() or not label.is_file():
            raise ValueError('Missing image or explicit label file')
        if image.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
            raise ValueError('Use JPEG or PNG images')
        if image in images:
            raise ValueError('Repeated image path')
        images.add(image)
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        if digest in hashes:
            raise ValueError('Duplicate image content: ' + str(image))
        hashes[digest] = split
        for line in label.read_text().splitlines():
            fields = line.split()
            if len(fields) != 5:
                raise ValueError('Detection label must be: class cx cy width height')
            cls = int(fields[0])
            cx, cy, w, h = map(float, fields[1:])
            if not 0 <= cls < len(names) or not all(math.isfinite(x) for x in (cx, cy, w, h)):
                raise ValueError('Invalid class or non-finite box')
            if not (0 < w <= 1 and 0 < h <= 1 and w/2 <= cx <= 1-w/2 and h/2 <= cy <= 1-h/2):
                raise ValueError('Box outside normalized image coordinates')
            counts[split][cls] += 1
        resolved.append((split, image, label, digest))
    for split, per_class in counts.items():
        if any(n == 0 for n in per_class):
            raise ValueError('Every class needs labeled examples in ' + split)
    return data, resolved, counts


def prepare(manifest, destination):
    data, rows, counts = audit(manifest)
    destination = Path(destination).resolve()
    if destination.exists():
        raise ValueError('Destination already exists; choose a new version')
    destination.mkdir(parents=True)
    for split, image, label, digest in rows:
        for folder in ('images', 'labels'):
            (destination / folder / split).mkdir(parents=True, exist_ok=True)
        shutil.copy2(image, destination / 'images' / split / (digest + image.suffix.lower()))
        shutil.copy2(label, destination / 'labels' / split / (digest + '.txt'))
    config = {'path': str(destination), 'train': 'images/train', 'val': 'images/val',
              'test': 'images/test', 'names': data['names']}
    # JSON is valid YAML and safely preserves class names and paths.
    (destination / 'data.yaml').write_text(json.dumps(config, indent=2))
    (destination / 'manifest.json').write_text(json.dumps(data, indent=2))
    (destination / 'audit.json').write_text(json.dumps({'counts': counts, 'images': len(rows)}, indent=2))
    return destination / 'data.yaml'


def train(args):
    # Validate before importing ML packages or downloading any checkpoint.
    config = prepare(args.manifest, args.dataset_out)
    from ultralytics import YOLO
    model = YOLO(args.model)
    result = model.train(data=str(config), imgsz=args.imgsz, epochs=args.epochs,
                        batch=args.batch, device=args.device, seed=args.seed,
                        workers=0, patience=20, project=args.runs, name=args.name,
                        exist_ok=False, deterministic=True, hsv_h=0.0, hsv_s=0.0,
                        flipud=0.0, degrees=0.0)
    run = Path(model.trainer.save_dir)
    versions = {p: importlib.metadata.version(p) for p in ('ultralytics', 'torch')}
    (run / 'sentinel-run.json').write_text(json.dumps({
        'versions': versions, 'arguments': vars(args),
        'manifest_sha256': hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
        'note': 'Validation selects candidates. Do not tune on test. No clinical validation.'
    }, indent=2))
    with (run / 'environment.txt').open('w') as out:
        import sys
        subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=out, check=True)
    return result


def export(args):
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file() or checkpoint.suffix != '.pt':
        raise ValueError('Provide a local compatible .pt checkpoint, not MLX .npz')
    from ultralytics import YOLO
    target = Path(args.out).resolve()
    target.mkdir(parents=True, exist_ok=False)
    # Isolate each export so FP16 and INT8 cannot overwrite each other.
    local = target / checkpoint.name
    shutil.copy2(checkpoint, local)
    exported = YOLO(str(local)).export(format='coreml', imgsz=args.imgsz,
                                      quantize=args.bits, nms=False)
    (target / 'export.json').write_text(json.dumps({
        'source_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'precision_bits': args.bits, 'imgsz': args.imgsz, 'artifact': str(exported),
        'ultralytics': importlib.metadata.version('ultralytics'),
        'status': 'Candidate only: accuracy parity and sustained iPhone tests required'
    }, indent=2))
    print(exported)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    check = sub.add_parser('audit')
    check.add_argument('manifest')
    t = sub.add_parser('train')
    t.add_argument('manifest')
    t.add_argument('--dataset-out', required=True)
    t.add_argument('--model', default='yolo26n.pt')
    t.add_argument('--imgsz', type=int, choices=(320, 480, 640), default=640)
    t.add_argument('--epochs', type=int, default=100)
    t.add_argument('--batch', type=int, default=4)
    t.add_argument('--device', default='mps')
    t.add_argument('--seed', type=int, default=42)
    t.add_argument('--runs', default='runs/sentinel')
    t.add_argument('--name', required=True)
    e = sub.add_parser('export')
    e.add_argument('checkpoint')
    e.add_argument('--out', required=True)
    e.add_argument('--imgsz', type=int, choices=(320, 480, 640), default=640)
    e.add_argument('--bits', type=int, choices=(8, 16), default=16)
    args = p.parse_args()
    if args.command == 'audit':
        print(json.dumps(audit(args.manifest)[2], indent=2))
    elif args.command == 'train':
        train(args)
    else:
        export(args)


if __name__ == '__main__':
    main()
