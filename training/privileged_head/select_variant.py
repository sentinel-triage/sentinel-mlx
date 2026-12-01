"""Check that alpha 0 reproduces the existing head, then freeze the teacher variant on validation."""
import argparse
import hashlib
import json
from pathlib import Path
import mlx.core as mx
import numpy as np

VARIANTS = {'a0.5-t1': (.5, 1.), 'a0.5-t3': (.5, 3.), 'a1-t1': (1., 1.), 'a1-t3': (1., 3.)}
SEEDS = [42, 43, 44, 45, 46]


def run_summary(folder):
    config, history = json.loads((folder/'config.json').read_text()), json.loads((folder/'history.json').read_text())
    best = max(history, key=lambda h: h['val']['macro_f1'])
    return {'seed': config['seed'], 'macro_f1': config['best_val_macro_f1'], 'best_epoch': best['epoch'], 'teacher': config.get('teacher')}


def same_weights(first, second):
    a, b = mx.load(str(first)), mx.load(str(second))
    return sorted(a) == sorted(b) and all(np.array_equal(np.array(a[k]), np.array(b[k])) for k in a)


def spread(values):
    return {'macro_f1_mean': float(np.mean(values)), 'macro_f1_sd': float(np.std(values, ddof=1))}


def main():
    p = argparse.ArgumentParser(); p.add_argument('--runs', type=Path, required=True); p.add_argument('--existing', type=Path, required=True)
    p.add_argument('--protocol', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    existing = [run_summary(a.existing/f'multiscale_geometry-seed{s}') for s in SEEDS]
    retrained = [run_summary(a.runs/f'a0-seed{s}') for s in SEEDS]
    reproduction = [{'seed': s, 'existing': e['macro_f1'], 'retrained': r['macro_f1'], 'same_best_epoch': e['best_epoch'] == r['best_epoch'],
                     'same_weights': same_weights(a.existing/f'multiscale_geometry-seed{s}'/'best.safetensors', a.runs/f'a0-seed{s}'/'best.safetensors')}
                    for s, e, r in zip(SEEDS, existing, retrained)]
    if not all(r['existing'] == r['retrained'] and r['same_best_epoch'] for r in reproduction):
        print(json.dumps(reproduction, indent=1))
        raise SystemExit('Alpha 0 does not reproduce the existing head. Stop before choosing a variant.')
    candidates = {}
    for name, (alpha, temperature) in VARIANTS.items():
        runs = [run_summary(a.runs/f'{name}-seed{s}') for s in SEEDS]
        if any(r['teacher'] is None or (r['teacher']['alpha'], r['teacher']['temperature']) != (alpha, temperature) for r in runs):
            raise ValueError(f'{name} runs were not trained with alpha {alpha} and temperature {temperature}')
        candidates[name] = {'alpha': alpha, 'temperature': temperature, **spread([r['macro_f1'] for r in runs]), 'runs': runs}
    selected = max(candidates, key=lambda n: candidates[n]['macro_f1_mean'])
    base = spread([e['macro_f1'] for e in existing])
    selection = {'status': 'frozen before test was opened for any variant of this work', 'criterion': 'highest mean validation macro F1 over seeds 42-46',
                 'protocol_sha256': hashlib.sha256(a.protocol.read_bytes()).hexdigest(), 'existing_head': {**base, 'runs': existing},
                 'alpha_0_reproduction': reproduction, 'candidates': candidates, 'selected': selected,
                 'selected_minus_existing_validation': candidates[selected]['macro_f1_mean']-base['macro_f1_mean']}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(selection, indent=2))
    print(json.dumps({'existing': base, **{n: {k: c[k] for k in ('macro_f1_mean', 'macro_f1_sd')} for n, c in candidates.items()}, 'selected': selected}, indent=1))


if __name__ == '__main__': main()
