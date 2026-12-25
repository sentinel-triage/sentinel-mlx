"""Fine-tune YOLO26n to find people lying down. One fixed recipe; no epoch is chosen from a score."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
from pathlib import Path
import sys
import threading
import time
import zipfile
import mlx.core as mx
import mlx.nn as nn
from mlx.optimizers import clip_grad_norm
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np
from PIL import Image, ImageOps
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from posture_head import ROTATIONS, rotate_view
from yolo26mlx import YOLO
from yolo26mlx.optim.adamw import AdamW
from yolo26mlx.utils.loss import E2ELoss

SIZE = 640
BATCH = 16
EPOCHS = 8
LEARNING_RATE = .000119
WEIGHT_DECAY = .000125
WARMUP_STEPS = 100
FINAL_LR_FRACTION = .01
POLAR_OTHERS_PER_CLASS = 1500
POLAR_FOCUS = 'lying'
MAX_LABELS = 200
PERSON = 0


def rotate_boxes(boxes, degrees, width, height):
    """Upright xyxy boxes to the view rotated counterclockwise; the inverse of unrotate_boxes."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    x1, y1, x2, y2 = boxes.T
    if degrees == 90:
        return np.stack([y1, width-x2, y2, width-x1], axis=1)
    if degrees == 270:
        return np.stack([height-y2, x1, height-y1, x2], axis=1)
    raise ValueError(f'Unsupported rotation: {degrees}')


def mirror_boxes(boxes, width):
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    boxes[:, [0, 2]] = width-boxes[:, [2, 0]]
    return boxes


def letterbox(image, boxes, size=SIZE):
    """Square letterbox; boxes in pixels become normalized cx, cy, w, h. Tiny boxes are dropped."""
    ratio = size/max(image.size)
    width, height = int(image.width*ratio), int(image.height*ratio)
    left, top = (size-width)//2, (size-height)//2
    canvas = Image.new('RGB', (size, size), (114, 114, 114))
    canvas.paste(image.resize((width, height), Image.Resampling.BILINEAR), (left, top))
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)*ratio+np.array([left, top, left, top], dtype=np.float32)
    boxes = np.clip(boxes, 0, size)
    keep = (boxes[:, 2]-boxes[:, 0] >= 2) & (boxes[:, 3]-boxes[:, 1] >= 2)
    boxes = boxes[keep]
    xywh = np.stack([(boxes[:, 0]+boxes[:, 2])/2, (boxes[:, 1]+boxes[:, 3])/2, boxes[:, 2]-boxes[:, 0], boxes[:, 3]-boxes[:, 1]], axis=1)/size
    return np.asarray(canvas, dtype=np.uint8), xywh.astype(np.float32)


def augment(image, boxes, rng):
    """Half of the images are turned 90 or 270 degrees, then half are mirrored."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if rng.random() < .5:
        degrees = int(rng.choice(ROTATIONS))
        boxes = rotate_boxes(boxes, degrees, image.width, image.height)
        image = rotate_view(image, degrees)
    if rng.random() < .5:
        boxes = mirror_boxes(boxes, image.width)
        image = ImageOps.mirror(image)
    return image, boxes


def epoch_indices(records, sources, rng):
    """All POLAR lying images, a fresh sample of the other POLAR classes, and all chosen E-FPDS frames."""
    chosen = []
    if 'polar' in sources:
        groups = {}
        for index, record in enumerate(records):
            if record['source'] == 'polar':
                groups.setdefault(record['group'], []).append(index)
        for group, members in sorted(groups.items()):
            count = len(members) if group == POLAR_FOCUS else min(POLAR_OTHERS_PER_CLASS, len(members))
            chosen += rng.choice(members, count, replace=False).tolist()
    if 'fpds' in sources:
        chosen += [i for i, record in enumerate(records) if record['source'] == 'fpds']
    return rng.permutation(chosen).tolist()


def collate(samples, batch_size=BATCH):
    """Targets as the library's loss expects them, padded to a fixed length."""
    images = mx.array(np.stack([s[0] for s in samples]), dtype=mx.float32)/255
    batch_idx = np.concatenate([np.full(len(s[1]), i) for i, s in enumerate(samples)]) if samples else np.empty(0)
    boxes = np.concatenate([s[1] for s in samples])[:MAX_LABELS]
    batch_idx = batch_idx[:MAX_LABELS]
    pad = MAX_LABELS-len(boxes)
    return images, {'batch_idx': mx.array(np.concatenate([batch_idx, np.full(pad, batch_size)]), dtype=mx.int32),
                    'cls': mx.full((MAX_LABELS,), PERSON, dtype=mx.int32),
                    'bboxes': mx.array(np.concatenate([boxes, np.zeros((pad, 4), dtype=np.float32)]), dtype=mx.float32)}


def set_trainable(net, scope):
    """Only the detection head, or everything. BatchNorm statistics are never trainable."""
    net.freeze()
    (net if scope == 'all' else net.model[-1]).unfreeze()

    def keep_statistics(_, module):
        if isinstance(module, nn.BatchNorm):
            module.freeze(keys=['running_mean', 'running_var'], recurse=False)
    net.apply_to_modules(keep_statistics)


def freeze_batch_norm_statistics(net):
    def to_eval(_, module):
        if isinstance(module, nn.BatchNorm):
            module._set_training_mode(False)
    net.apply_to_modules(to_eval)


def learning_rate(step, epoch, epochs=EPOCHS):
    fraction = max(1-epoch/epochs, 0)*(1-FINAL_LR_FRACTION)+FINAL_LR_FRACTION
    return LEARNING_RATE*fraction*min((step+1)/WARMUP_STEPS, 1)


class TrainableAverage:
    """Exponential average of trainable weights only, so frozen weights stay byte-identical."""
    def __init__(self, net, decay=.9999, tau=2000):
        self.shadow = {k: mx.array(v) for k, v in tree_flatten(net.trainable_parameters())}
        self.updates, self.decay, self.tau = 0, decay, tau

    def update(self, net):
        self.updates += 1
        d = self.decay*(1-math.exp(-self.updates/self.tau))
        current = dict(tree_flatten(net.trainable_parameters()))
        self.shadow = {k: d*v+(1-d)*current[k] for k, v in self.shadow.items()}

    def apply(self, net):
        net.update(tree_unflatten(list(self.shadow.items())))


class Loader:
    def __init__(self, records, polar_zip, seed):
        self.records, self.polar_zip, self.seed = records, polar_zip, seed
        self.local = threading.local()

    def open(self, record):
        if record['source'] == 'polar':
            if not hasattr(self.local, 'archive'):
                self.local.archive = zipfile.ZipFile(self.polar_zip)
            data = self.local.archive.read(record['path'])
            with Image.open(io.BytesIO(data)) as opened:
                return opened.convert('RGB')
        with Image.open(record['path']) as opened:
            return opened.convert('RGB')

    def __call__(self, job):
        epoch, position, index = job
        record = self.records[index]
        rng = np.random.default_rng([self.seed, epoch, position])
        image, boxes = augment(self.open(record), record['boxes'], rng)
        return letterbox(image, boxes)


def batches(loader, indices, epoch, workers=6, ahead=4):
    jobs = [(epoch, p, i) for p, i in enumerate(indices)]
    groups = [jobs[i:i+BATCH] for i in range(0, len(jobs)-BATCH+1, BATCH)]
    with ThreadPoolExecutor(workers) as pool:
        pending = deque()
        for group in groups:
            pending.append([pool.submit(loader, job) for job in group])
            if len(pending) > ahead:
                yield [f.result() for f in pending.popleft()]
        while pending:
            yield [f.result() for f in pending.popleft()]


def main():
    p = argparse.ArgumentParser(); p.add_argument('--index', type=Path, required=True); p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--sources', nargs='+', choices=['polar', 'fpds'], required=True); p.add_argument('--scope', choices=['head', 'all'], required=True)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--seed', type=int, default=42); p.add_argument('--max-batches', type=int, default=0, help='smoke test only')
    a = p.parse_args()
    if (a.out/'yolo26n.npz').exists():
        raise FileExistsError(a.out)
    index = json.loads(a.index.read_text())
    records = [r for r in index['records'] if r['source'] in a.sources]
    mx.random.seed(a.seed); rng = np.random.default_rng(a.seed)
    model = YOLO(str(a.weights), verbose=False); net = model.model
    start = dict(tree_flatten(net.parameters()))
    start = {k: np.array(v) for k, v in start.items()}
    set_trainable(net, a.scope)
    net.train(); freeze_batch_norm_statistics(net)
    loss_fn = E2ELoss(model=net); loss_fn.set_epochs(EPOCHS)
    optimizer = AdamW(model=net, lr=LEARNING_RATE, betas=(.9, .999), eps=1e-8, weight_decay=WEIGHT_DECAY, bias_correction=True)
    average = TrainableAverage(net)
    loader = Loader(records, index['polar_zip'], a.seed)
    def objective(module, images, targets):
        return loss_fn(module(images), targets)[0]
    gradient = nn.value_and_grad(net, objective)
    a.out.mkdir(parents=True, exist_ok=True)
    history, step, started = [], 0, time.monotonic()
    print(f'{len(records)} records, trainable {sum(v.size for _, v in tree_flatten(net.trainable_parameters())):,}', flush=True)
    for epoch in range(EPOCHS):
        indices = epoch_indices(records, a.sources, rng)
        total, count, clock = 0., 0, time.monotonic()
        for samples in batches(loader, indices, epoch):
            optimizer.learning_rate = learning_rate(step, epoch)
            images, targets = collate(samples)
            loss, grads = gradient(net, images, targets)
            grads, _ = clip_grad_norm(grads, max_norm=10.)
            optimizer.step(net, grads)
            average.update(net)
            mx.eval(loss, net.parameters(), optimizer.state, average.shadow)
            total += float(loss); count += 1; step += 1
            if count % 8 == 0:
                mx.clear_cache()
            if count % 50 == 0:
                print(f'epoch {epoch+1} batch {count}/{len(indices)//BATCH} loss {total/count:.3f} {(time.monotonic()-clock)/count:.3f}s/batch', flush=True)
            if a.max_batches and count >= a.max_batches:
                break
        if hasattr(loss_fn, 'update'):
            loss_fn.update()
        history.append({'epoch': epoch+1, 'images': len(indices), 'loss': total/max(count, 1), 'seconds': time.monotonic()-clock})
        print(json.dumps(history[-1]), flush=True)
        if a.max_batches:
            break
    average.apply(net); net.eval()
    final = {k: np.array(v) for k, v in tree_flatten(net.parameters())}
    head_prefix = f'model.layers.{len(net.model)-1}.'
    statistics_unchanged = all(np.array_equal(final[k], start[k]) for k in start if 'running_' in k)
    untouched = None if a.scope == 'all' else all(np.array_equal(final[k], start[k]) for k in start if not k.startswith(head_prefix))
    net.save_weights(str(a.out/'yolo26n.npz'))
    (a.out/'history.json').write_text(json.dumps({
        'sources': a.sources, 'scope': a.scope, 'seed': a.seed, 'epochs': EPOCHS, 'batch': BATCH, 'learning_rate': LEARNING_RATE, 'weight_decay': WEIGHT_DECAY,
        'records': len(records), 'steps': step, 'minutes': (time.monotonic()-started)/60, 'features_unchanged': untouched, 'batch_norm_statistics_unchanged': statistics_unchanged, 'history': history}, indent=2))
    print('saved', a.out, 'features unchanged:', untouched, 'statistics unchanged:', statistics_unchanged, flush=True)


if __name__ == '__main__': main()
