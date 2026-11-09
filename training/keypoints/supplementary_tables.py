"""Supplementary Tables S1 and S2: the first POLAR study's design, every method scored in one re-run."""
import argparse
import json
from pathlib import Path
import sys
import warnings
import numpy as np
from scipy.stats import binomtest
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedKFold
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'training'/'keypoints')]
from fit_keypoints import CV_SEED, cross_validated, full
from model import aspect_prediction
from pose_features import COLUMNS, LYING, SITTING, STANDING, THRESHOLDS, aspect_predictions, features, fit_lr, group_rows, matched_rows

RESAMPLES, BASELINE = 2000, 'heuristic_detector'
CLASSES = {'standing': STANDING, 'sitting': SITTING, 'lying': LYING}
SCORES = ('precision', 'recall', 'f1')
SHORT = {'heuristic_gt': 'Heuristic, GT', 'heuristic_detector': 'Heuristic, YOLO', 'learned_alpha': 'Learned $\\alpha$', 'rule': 'Keypoint rule', 'lr': 'Keypoint LR', 'mlp': 'Keypoint MLP'}
METHODS = {'heuristic_gt': 'Heuristic, GT boxes', 'heuristic_detector': 'Heuristic, YOLO26n boxes (deployed)', 'learned_alpha': 'Learned $\\alpha$ threshold (LR on log $\\alpha$)',
           'rule': 'Keypoint rule (YOLO26n-pose)', 'lr': 'Keypoint LR', 'mlp': 'Keypoint MLP'}
# Tables 2 to 4 of the manuscript and the text beside them, tau = 0.40 unless the key says otherwise.
MAIN_TEXT = {'heuristic_gt': {'accuracy': .663, 'macro_f1': .667, 'unmatched': 0, 'standing': .831, 'sitting': .490, 'lying': .698, 'macro_f1_interval': (.650, .684)},
             'heuristic_detector': {'accuracy': .637, 'macro_f1': .652, 'unmatched': 176, 'standing': .841, 'sitting': .475, 'lying': .607, 'macro_f1_interval': (.634, .671)},
             'learned_alpha': {'accuracy': .687, 'macro_f1': .703, 'unmatched': 133, 'standing': .739, 'sitting': .702, 'lying': .590, 'macro_f1_interval': (.686, .720)},
             'rule': {'accuracy': .676, 'macro_f1': .683, 'unmatched': 133, 'standing': .926, 'sitting': .550, 'lying': .522, 'macro_f1_interval': (.664, .702)},
             'lr': {'accuracy': .835, 'macro_f1': .847, 'unmatched': 133, 'standing': .917, 'sitting': .849, 'lying': .700, 'macro_f1_interval': (.834, .861)},
             'mlp': {'accuracy': .841, 'macro_f1': .853, 'unmatched': 133, 'standing': .923, 'sitting': .855, 'lying': .704, 'macro_f1_interval': (.838, .867)}}
MAIN_TEXT_OTHER = {'lying precision, deployed heuristic': ('0.40', BASELINE, 'lying', 'precision', .696, (.659, .732)), 'lying precision, keypoint MLP': ('0.40', 'mlp', 'lying', 'precision', .893, (.866, .918)),
                   'macro-F1 at 0.25, deployed heuristic': ('0.25', BASELINE, None, 'macro_f1', .658, (.639, .675)), 'macro-F1 at 0.25, keypoint rule': ('0.25', 'rule', None, 'macro_f1', .687, (.669, .704)),
                   'macro-F1 at 0.25, keypoint MLP': ('0.25', 'mlp', None, 'macro_f1', .863, (.848, .875)), 'lying recall at 0.25, deployed heuristic': ('0.25', BASELINE, 'lying', 'recall', .633, None)}
MAIN_TEXT_UNMATCHED_025 = {BASELINE: 137, 'mlp': 103}
MAIN_TEXT_PAIRED = {'heuristic_gt': (.015, 280, 211), 'learned_alpha': (.050, 305, 174), 'rule': (.030, 385, 283), 'lr': (.195, 635, 111), 'mlp': (.201, 646, 106)}


def metric_matrix(target, predicted, weights):
    """One row per weight vector: precision, recall and F1 per class, then macro F1 and accuracy."""
    weights = np.atleast_2d(weights).astype(float)
    columns, f1s = [], []
    for value in CLASSES.values():
        truth, said = target == value, predicted == value
        hits = weights[:, truth & said].sum(1)
        precision, recall = hits/np.maximum(weights[:, said].sum(1), 1e-12), hits/np.maximum(weights[:, truth].sum(1), 1e-12)
        f1 = 2*precision*recall/np.maximum(precision+recall, 1e-12)
        columns += [precision, recall, f1]
        f1s.append(f1)
    columns += [np.mean(f1s, axis=0), weights[:, target == predicted].sum(1)/weights.sum(1)]
    return np.stack(columns, axis=1)


def bootstrap_weights(count, resamples=RESAMPLES, seed=CV_SEED):
    """Resample people, each of whom is one image, and reuse the same resamples for every method."""
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, count, count), minlength=count) for _ in range(resamples)])


def summary(target, predicted, weights):
    observed, resampled = metric_matrix(target, predicted, np.ones(len(target)))[0], metric_matrix(target, predicted, weights)
    low, high = np.quantile(resampled, [.025, .975], axis=0)
    entry = lambda i: {'value': float(observed[i]), 'interval_95': [float(low[i]), float(high[i])]}
    per_class = {name: {score: entry(3*c+s) for s, score in enumerate(SCORES)} for c, name in enumerate(CLASSES)}
    return {'macro_f1': entry(9), 'accuracy': entry(10), 'per_class': per_class}


def paired(target, base, new, weights):
    """Macro F1 of new minus base on the same resamples, and an exact McNemar test on per-person correctness."""
    difference = metric_matrix(target, new, weights)[:, 9]-metric_matrix(target, base, weights)[:, 9]
    base_right, new_right = base == target, new == target
    only_new, only_base = int((new_right & ~base_right).sum()), int((base_right & ~new_right).sum())
    point = metric_matrix(target, new, np.ones(len(target)))[0, 9]-metric_matrix(target, base, np.ones(len(target)))[0, 9]
    return {'macro_f1_difference': {'value': float(point), 'interval_95': np.quantile(difference, [.025, .975]).tolist()}, 'only_method_correct': only_new, 'only_heuristic_correct': only_base,
            'mcnemar_exact_p': float(binomtest(only_new, only_new+only_base, .5).pvalue) if only_new+only_base else 1.0}


def learned_alpha(target, found, chosen):
    x, y = features(chosen[found])[:, 51:], target[found]
    predicted = np.zeros(len(y), dtype=int)
    for train, test in StratifiedKFold(5, shuffle=True, random_state=CV_SEED).split(x, y):
        predicted[test] = fit_lr(x[train], y[train]).predict(x[test])
    return full(found, predicted)


def heuristic_on_detector(data, threshold):
    """The deployed heuristic on the matched person box, and how many people have no box."""
    pad = lambda rows: np.hstack([rows, np.zeros((len(rows), COLUMNS-5), dtype=rows.dtype)])
    found, chosen = matched_rows(data['boxes'], [pad(rows) for rows in group_rows(data['detector'], len(data['target']))], threshold)
    return full(found, aspect_predictions(chosen[found])), int((~found).sum())


def runtime_comparison(ultralytics, mlx, weights):
    """The deployed heuristic with person boxes from each runtime, over the same people and resamples."""
    for key in ('names', 'boxes', 'target'):
        if not np.array_equal(ultralytics[key], mlx[key]):
            raise ValueError(f'Caches disagree on {key}')
    target, result = ultralytics['target'], {}
    for name, threshold in THRESHOLDS.items():
        (base, base_unmatched), (new, new_unmatched) = heuristic_on_detector(ultralytics, threshold), heuristic_on_detector(mlx, threshold)
        difference = paired(target, base, new, weights)
        result[name] = {'ultralytics': {**summary(target, base, weights), 'unmatched': base_unmatched}, 'mlx': {**summary(target, new, weights), 'unmatched': new_unmatched},
                        'mlx_minus_ultralytics': {'macro_f1_difference': difference['macro_f1_difference'], 'only_mlx_correct': difference['only_method_correct'],
                                                  'only_ultralytics_correct': difference['only_heuristic_correct'], 'mcnemar_exact_p': difference['mcnemar_exact_p']}}
    return result


def predictions(data, threshold):
    boxes, target = data['boxes'], data['target']
    deployed, deployed_unmatched = heuristic_on_detector(data, threshold)
    found_pose, chosen_pose = matched_rows(boxes, group_rows(data['pose'], len(target)), threshold)
    pose_based, _ = cross_validated(target, found_pose, chosen_pose)
    predicted = {'heuristic_gt': np.array([aspect_prediction(b[2]-b[0], b[3]-b[1]) for b in boxes], dtype=int),
                 BASELINE: deployed,
                 'learned_alpha': learned_alpha(target, found_pose, chosen_pose), 'rule': pose_based['rule'], 'lr': pose_based['lr'], 'mlp': pose_based['mlp']}
    return predicted, {'heuristic_gt': 0, BASELINE: deployed_unmatched, **{m: int((~found_pose).sum()) for m in ('learned_alpha', 'rule', 'lr', 'mlp')}}


def agreement(results):
    at = results['0.40']['methods']
    rows = {}
    for method, main in MAIN_TEXT.items():
        rerun = at[method]
        row = {'macro_f1': [main['macro_f1'], rerun['macro_f1']['value']], 'macro_f1_inside_main_interval': bool(main['macro_f1_interval'][0] <= rerun['macro_f1']['value'] <= main['macro_f1_interval'][1]),
               'accuracy': [main['accuracy'], rerun['accuracy']['value']], 'unmatched': [main['unmatched'], rerun['unmatched']],
               **{name: [main[name], rerun['per_class'][name]['recall']['value']] for name in CLASSES}}
        rows[method] = row
    other = {}
    for label, (tau, method, name, score, value, interval) in MAIN_TEXT_OTHER.items():
        entry = results[tau]['methods'][method]
        found = (entry['per_class'][name][score] if name else entry[score])['value']
        other[label] = {'main_text': value, 're_run': found, 'inside_main_interval': None if interval is None else bool(interval[0] <= found <= interval[1])}
    unmatched = {m: [v, results['0.25']['methods'][m]['unmatched']] for m, v in MAIN_TEXT_UNMATCHED_025.items()}
    pairs = {m: {'main_text': list(v), 're_run': [results['0.40']['paired'][m]['macro_f1_difference']['value'], results['0.40']['paired'][m]['only_method_correct'], results['0.40']['paired'][m]['only_heuristic_correct']]}
             for m, v in MAIN_TEXT_PAIRED.items()}
    return {'tau_0.40': rows, 'other': other, 'unmatched_at_0.25': unmatched, 'paired_at_0.40': pairs}


def number(x):
    return ('--' if x < 0 else '')+f'{abs(x):.3f}'


def bounds(low, high):
    return f'({number(low)} to {number(high)})' if low < 0 else f'({low:.3f}--{high:.3f})'


def value_and_interval(entry, signed=False):
    value = entry['value']
    shown = ('+' if value >= 0 else '--')+f'{abs(value):.3f}' if signed else f'{value:.3f}'
    return f"{shown} {bounds(*entry['interval_95'])}"


def p_value(p):
    if p >= .001:
        return f'{p:.3f}'
    mantissa, exponent = f'{p:.1e}'.split('e')
    return f'{mantissa} $\\times$ 10$^{{{int(exponent)}}}$'


def table(name, caption, spec, header, body):
    return f"""\\begin{{table}}[H]\\centering\\footnotesize
\\parbox{{\\linewidth}}{{\\textbf{{Table {name}.}} {caption}}}\\\\[6pt]
\\begin{{tabular}}{{@{{}}{spec}@{{}}}}
\\toprule
{header}\\\\
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def per_class_body(methods):
    lines = []
    for score, heading in (('precision', 'Precision'), ('recall', 'Recall'), ('f1', 'F1')):
        lines.append(f'\\midrule\\multicolumn{{4}}{{@{{}}l}}{{\\textit{{{heading}}}}}\\\\')
        lines += [' & '.join([label, *(value_and_interval(methods[m]['per_class'][c][score]) for c in CLASSES)])+'\\\\' for m, label in METHODS.items()]
    return '\n'.join(lines)


def pair(values, digits=3):
    return ' / '.join(f'{v:.{digits}f}' for v in values)


def agreement_body(report):
    agree = report['agreement_with_main_text']
    lines = ['\\midrule']
    for method in METHODS:
        row, paired_row = agree['tau_0.40'][method], agree['paired_at_0.40'].get(method)
        cells = [SHORT[method], pair(row['macro_f1']), pair(row['accuracy']), pair(row['unmatched'], 0), *(pair(row[c]) for c in CLASSES),
                 pair([paired_row['main_text'][0], paired_row['re_run'][0]]) if paired_row else '--']
        lines.append(' & '.join(cells)+'\\\\')
    return '\n'.join(lines)


def other_body(report):
    agree = report['agreement_with_main_text']
    verdict = {True: 'inside', False: 'outside', None: 'none given'}
    lines = ['\\midrule']
    for label, row in agree['other'].items():
        lines.append(f"{label[0].upper()+label[1:]} & {row['main_text']:.3f} & {row['re_run']:.3f} & {verdict[row['inside_main_interval']]}\\\\")
    lines += [f"Unmatched at 0.25, {'detector boxes' if m == BASELINE else 'pose boxes'} & {v[0]} & {v[1]} & --\\\\" for m, v in agree['unmatched_at_0.25'].items()]
    return '\n'.join(lines)


def render(report):
    at40, at25 = report['thresholds']['0.40']['methods'], report['thresholds']['0.25']
    agree = report['agreement_with_main_text']
    rows = agree['tau_0.40']
    people = report['per_class_people']
    overall = '\\midrule\n'+'\n'.join(' & '.join([label, value_and_interval(at25['methods'][m]['accuracy']), value_and_interval(at25['methods'][m]['macro_f1']), str(at25['methods'][m]['unmatched'])])+'\\\\' for m, label in METHODS.items())
    pairs = '\\midrule\n'+'\n'.join(' & '.join([label, value_and_interval(at25['paired'][m]['macro_f1_difference'], signed=True), f"{at25['paired'][m]['only_method_correct']} / {at25['paired'][m]['only_heuristic_correct']}", p_value(at25['paired'][m]['mcnemar_exact_p'])])+'\\\\'
                                    for m, label in METHODS.items() if m != BASELINE)
    class_header = 'Method & Standing & Sitting & Lying'
    class_spec = 'p{5.1cm}lll'
    return f"""\\documentclass[10pt,a4paper]{{article}}
\\usepackage[margin=2cm]{{geometry}}
\\usepackage[T1]{{fontenc}}
\\usepackage{{booktabs}}
\\usepackage{{float}}
\\title{{Supplementary Tables S1 and S2}}
\\author{{Igor Eduardo}}
\\date{{}}
\\begin{{document}}
\\maketitle
\\noindent Supplement to \\emph{{Real-Time On-Device Posture Attention Mapping for Triage Assistance under Zero Network Egress: Detection Limits for People on the Floor and Cross-Dataset Evaluation}}.

\\section*{{Provenance}}
Tables~S1 and S2 repeat the design of Section~5.1 of the main text: the POLAR test split, {report['people']:,} people in as many images ({people['standing']} standing, {people['sitting']:,} sitting, {people['lying']} lying), person and pose boxes collected at confidence 0.25 and re-thresholded offline, matching at IoU 0.5 with unmatched people counted as errors, five-fold stratified cross-validation over matched people for the learned methods (seed {report['cross_validation_seed']}), and 95\\% percentile bootstrap intervals from {report['resamples']:,} resamples of images.

The per-class outputs of the original run were not available when these tables were prepared. Every value below comes from one new run, made on 9 November 2026. These are not the values behind Tables~2 to 4 of the main text and should not be combined with them cell by cell. The new run differs from the original in three ways:
\\begin{{enumerate}}
\\item Labels and boxes come from POLAR's official annotations, not the YOLO-format mirror. The number of people and the class counts are the same.
\\item Person and pose boxes come from YOLO26n and YOLO26n-pose (Ultralytics assets release v8.4.0) under Ultralytics 8.4.153 and PyTorch 2.14.0, not 8.4.178 and 2.14.1.
\\item In the keypoint rule, low-confidence knees are used as given, because the original treatment was not recorded.
\\end{{enumerate}}

\\section*{{Agreement with the main text}}
Tables~A and B compare the new run with the point estimates the main text gives for the original run. The deployed heuristic, which is the baseline of the paired comparisons, agrees closely with the original. At $\\tau$ = 0.40, YOLO26n left {rows[BASELINE]['unmatched'][1]} people unmatched against {rows[BASELINE]['unmatched'][0]}, macro-F1 is {rows[BASELINE]['macro_f1'][1]:.3f} against {rows[BASELINE]['macro_f1'][0]:.3f}, and lying recall is {rows[BASELINE]['lying'][1]:.3f} against {rows[BASELINE]['lying'][0]:.3f}. Two differences matter when reading the tables:
\\begin{{itemize}}
\\item \\textbf{{Keypoint rule.}} Its macro-F1 is above the original interval ({rows['rule']['macro_f1'][1]:.3f} against {rows['rule']['macro_f1'][0]:.3f} at $\\tau$ = 0.40), with higher sitting recall and lower standing recall. Its paired difference from the heuristic is therefore larger here than in Table~4 (+{agree['paired_at_0.40']['rule']['re_run'][0]:.3f} against +{agree['paired_at_0.40']['rule']['main_text'][0]:.3f}).
\\item \\textbf{{Keypoint MLP.}} Its macro-F1 is {rows['mlp']['macro_f1'][1]:.3f} here on {report['people']:,} people, against 0.851 in Section~6.8 on the 2,643 people left after duplicates were removed. Both are inside the original interval.
\\end{{itemize}}

{table('A', 'Original run and new run at $\\tau$ = 0.40, shown as original / new. The three class columns are recall. $\\Delta$F1 is the macro-F1 difference against the deployed heuristic.', 'llllllll', 'Method & Macro-F1 & Accuracy & Unmatched & Standing & Sitting & Lying & $\\Delta$F1', agreement_body(report))}
{table('B', 'Other values of the original run reported in the main text. The last column says whether the new value is inside the original 95\\% interval.', 'p{7.4cm}lll', 'Value & Original & New & Original interval', other_body(report))}
{table('S1', f"Per-class precision, recall and F1 (95\\% CI), $\\tau$ = 0.40, n = {report['people']:,}. New run; see Provenance.", class_spec, class_header, per_class_body(at40))}
{table('S2a', f"Accuracy and macro-F1 (95\\% CI), $\\tau$ = 0.25, n = {report['people']:,}. New run; see Provenance.", 'p{5.6cm}lll', 'Method & Accuracy & Macro-F1 & Unmatched', overall)}
{table('S2b', f"Per-class precision, recall and F1 (95\\% CI), $\\tau$ = 0.25, n = {report['people']:,}. New run; see Provenance.", class_spec, class_header, per_class_body(at25['methods']))}
{table('S2c', 'Paired comparison with the deployed heuristic, $\\tau$ = 0.25. New run; see Provenance.', 'p{4.9cm}lll', 'Method & $\\Delta$Macro-F1 (95\\% CI) & Only method / only heuristic correct & McNemar exact p', pairs)}
\\end{{document}}
"""


def main():
    p = argparse.ArgumentParser(); p.add_argument('--cache', type=Path, required=True); p.add_argument('--out', type=Path, required=True); p.add_argument('--tex', type=Path, required=True); p.add_argument('--mlx-cache', type=Path)
    a = p.parse_args()
    warnings.simplefilter('error', ConvergenceWarning)
    data = dict(np.load(a.cache))
    target = data['target']
    weights = bootstrap_weights(len(target))
    results = {}
    for name, threshold in THRESHOLDS.items():
        predicted, unmatched = predictions(data, threshold)
        results[name] = {'methods': {m: {**summary(target, v, weights), 'unmatched': unmatched[m]} for m, v in predicted.items()},
                         'paired': {m: paired(target, predicted[BASELINE], v, weights) for m, v in predicted.items() if m != BASELINE}}
    report = {'people': len(target), 'per_class_people': {n: int((target == v).sum()) for n, v in CLASSES.items()}, 'resamples': RESAMPLES, 'cross_validation_seed': CV_SEED, 'thresholds': results,
              'agreement_with_main_text': agreement(results), 'pose_run_on_images_not_in_the_cache': [str(n) for n in data['pose_added']]}
    if a.mlx_cache:
        report['runtime_comparison'] = runtime_comparison(data, dict(np.load(a.mlx_cache)), weights)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))
    a.tex.write_text(render(report))
    print(json.dumps(report['agreement_with_main_text'], indent=1))


if __name__ == '__main__': main()
