"""Train the head on cached features; choose the epoch on validation only."""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'posture')]
from model import classification_metrics
from posture_head import VARIANTS, PostureHead, save_head


def probabilities(head, rois, geometry, batch=256):
    head.eval()
    output = []
    for start in range(0, len(rois), batch):
        logits = head(mx.array(np.asarray(rois[start:start+batch])), mx.array(geometry[start:start+batch]))
        output.append(np.array(mx.softmax(logits, axis=1)))
    return np.concatenate(output)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--features', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--variant', choices=VARIANTS, required=True)
    p.add_argument('--seed', type=int, default=42); p.add_argument('--epochs', type=int, default=30)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=False)
    mx.random.seed(a.seed); rng = np.random.default_rng(a.seed)
    train, flipped = np.load(a.features/'train.npy'), np.load(a.features/'train-flip.npy')
    geometry, labels = np.load(a.features/'train-geometry.npy'), np.load(a.features/'train-labels.npy')
    val = np.load(a.features/'val.npy', mmap_mode='r')
    val_geometry, val_labels = np.load(a.features/'val-geometry.npy'), np.load(a.features/'val-labels.npy')
    mean, std = train.mean(axis=(0, 1, 2)), train.std(axis=(0, 1, 2))
    head = PostureHead(a.variant, mean, np.maximum(std, 1e-6))
    optimizer = optim.AdamW(learning_rate=.002, weight_decay=.01)

    def loss_fn(model, x, g, y):
        return nn.losses.cross_entropy(model(x, g), y, label_smoothing=.05, reduction='mean')
    step = nn.value_and_grad(head, loss_fn)
    started, best, history = time.monotonic(), -1.0, []
    batches = math.ceil(len(train)/128)
    for epoch in range(a.epochs):
        head.train()
        order, use_flip = rng.permutation(len(train)), rng.random(len(train)) < .5
        loss_sum = 0.0
        for batch in np.array_split(order, batches):
            x = train[batch].copy()
            mask = use_flip[batch]; x[mask] = flipped[batch[mask]]
            loss, grads = step(head, mx.array(x), mx.array(geometry[batch]), mx.array(labels[batch]))
            optimizer.update(head, grads)
            mx.eval(head.parameters(), optimizer.state)
            loss_sum += float(loss)*len(batch)
        metrics = classification_metrics(val_labels, probabilities(head, val, val_geometry).argmax(1))
        history.append({'epoch': epoch+1, 'loss': loss_sum/len(train), 'val': metrics})
        print(json.dumps({'epoch': epoch+1, 'val_macro_f1': metrics['macro_f1']}), flush=True)
        if metrics['macro_f1'] > best:
            best = metrics['macro_f1']
            save_head(head, a.out/'best.safetensors', seed=a.seed, epoch=epoch+1)
    trainable = sum(v.size for _, v in tree_flatten(head.trainable_parameters()))
    (a.out/'history.json').write_text(json.dumps(history, indent=2))
    (a.out/'config.json').write_text(json.dumps({
        'variant': a.variant, 'seed': a.seed, 'epochs': a.epochs, 'trainable_parameters': trainable,
        'best_val_macro_f1': best, 'seconds': time.monotonic()-started,
        'features_meta': json.loads((a.features/'meta.json').read_text()),
        'selection': 'maximum validation macro F1 across epochs; test unopened'}, indent=2))
    print(json.dumps({'variant': a.variant, 'seed': a.seed, 'best_val_macro_f1': best, 'trainable_parameters': trainable}), flush=True)


if __name__ == '__main__': main()
