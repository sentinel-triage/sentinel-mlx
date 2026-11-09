"""The manuscript's keypoint features, hand-set rule and classifiers, on YOLO26n-pose detections."""
import json
from pathlib import Path
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'posture'), str(ROOT/'training'/'posture_head'), str(ROOT/'training'/'external_validation')]
from evaluate_c2a import greedy_match
from model import aspect_prediction
from prepare import MAP, validate_person

LYING, SITTING, STANDING = 0, 1, 2
THRESHOLDS = {'0.25': .25, '0.40': .40}
FIRST_STUDY_ACTIONS = {'lying': LYING, 'sit': SITTING, 'stand': STANDING}
KEYPOINTS, COLUMNS = 17, 5+17*3   # x1 y1 x2 y2 score, then x y confidence per keypoint
SHOULDERS, HIPS, KNEES = [5, 6], [11, 12], [13, 14]
MIN_CONFIDENCE, TORSO_LYING, THIGH_SITTING = .3, 60, 50


def boxes_and_points(rows):
    return rows[:, :4], rows[:, 5:].reshape(-1, KEYPOINTS, 3)


def features(rows):
    """Detection rows (N, 56) -> the 52 features per person."""
    boxes, points = boxes_and_points(rows)
    width, height = np.maximum(boxes[:, 2]-boxes[:, 0], 1), np.maximum(boxes[:, 3]-boxes[:, 1], 1)
    centre = np.stack([(boxes[:, 0]+boxes[:, 2])/2, (boxes[:, 1]+boxes[:, 3])/2], axis=1)
    offsets = (points[:, :, :2]-centre[:, None])/np.maximum(width, height)[:, None, None]
    return np.concatenate([offsets.reshape(len(rows), -1), points[:, :, 2], np.log(height/width)[:, None]], axis=1)


def from_vertical(vector):
    """Degrees between a (dx, dy) vector and the vertical, whichever way it points."""
    return float(np.degrees(np.arctan2(abs(vector[0]), abs(vector[1]))))


def keypoint_rule(box, points):
    if points[SHOULDERS+HIPS, 2].min() < MIN_CONFIDENCE:
        return aspect_prediction(box[2]-box[0], box[3]-box[1])
    if from_vertical(points[HIPS, :2].mean(0)-points[SHOULDERS, :2].mean(0)) > TORSO_LYING:
        return LYING
    thighs = np.mean([from_vertical(points[knee, :2]-points[hip, :2]) for hip, knee in zip(HIPS, KNEES)])
    return SITTING if thighs > THIGH_SITTING else STANDING


def rule_predictions(rows):
    return np.array([keypoint_rule(box, points) for box, points in zip(*boxes_and_points(rows))], dtype=int)


def aspect_predictions(rows):
    return np.array([aspect_prediction(b[2]-b[0], b[3]-b[1]) for b in rows[:, :4]], dtype=int)


def fit_mlp(x, y, seed):
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', alpha=1e-3,
                                                         early_stopping=True, random_state=seed)).fit(x, y)


def fit_lr(x, y):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=5000)).fit(x, y)


def group_rows(detections, count):
    """Cached (image index, row...) -> one array of rows per image."""
    order = detections[:, 0].astype(int)
    cuts = np.searchsorted(order, np.arange(1, count))
    return np.split(detections[:, 1:], cuts)


def matched_rows(boxes, rows_per_person, threshold):
    """One truth box per entry. Returns the found mask and each found person's detection row."""
    found, chosen = np.zeros(len(boxes), dtype=bool), np.zeros((len(boxes), COLUMNS), dtype=np.float32)
    for index, (box, rows) in enumerate(zip(boxes, rows_per_person)):
        kept = rows[rows[:, 4] >= threshold]
        hit = greedy_match(np.asarray(box, dtype=np.float32)[None], kept[:, :4])[0]
        if hit >= 0:
            found[index], chosen[index] = True, kept[hit]
    return found, chosen


def class_scores(target, predicted, classes):
    """predicted -1 is a person the detector missed: an error for that person's class only."""
    scores = {}
    for name, value in classes.items():
        hits = int(((target == value) & (predicted == value)).sum())
        precision, recall = hits/max(int((predicted == value).sum()), 1), hits/max(int((target == value).sum()), 1)
        scores[name] = {'precision': precision, 'recall': recall, 'f1': 2*precision*recall/max(precision+recall, 1e-12)}
    return {'macro_f1': float(np.mean([s['f1'] for s in scores.values()])), 'accuracy': float((target == predicted).mean()), 'per_class': scores}


def person_boxes(model, image, confidence, size):
    """Boxes and scores of COCO class 0 from one Ultralytics pass on CPU, as rows of x1, y1, x2, y2, score."""
    boxes = model.predict(image, conf=confidence, imgsz=size, device='cpu', classes=[0], verbose=False)[0].boxes
    if boxes is None or len(boxes) == 0:
        return np.empty((0, 5), dtype=np.float32)
    return np.column_stack([boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()]).astype(np.float32)


def first_study_people(archive):
    """The manuscript's first POLAR study: test images with one person labelled lying, sitting or standing.

    That study came before the duplicate filter and the minimum box size, so neither applies."""
    people = []
    for name in sorted(n for n in archive.namelist() if n.startswith('Annotations/test/') and n.endswith('.json')):
        record = json.loads(archive.read(name))
        if len(record['persons']) != 1:
            continue
        person = record['persons'][0]
        active = [action for action, on in person['actions'].items() if on]
        if len(active) == 1 and active[0] in FIRST_STUDY_ACTIONS:
            b = person['bndbox']
            people.append({'source_image': f'images/test/{record["filename"]}', 'box': [float(b[k]) for k in ('xmin', 'ymin', 'xmax', 'ymax')],
                           'class_id': FIRST_STUDY_ACTIONS[active[0]]})
    return people


def polar_test_people(archive, data):
    """Every one-person POLAR test image, filtered as the lying-detection study filtered them."""
    removed = set(json.loads((Path(data)/'removed_duplicates.json').read_text()))
    people = []
    for name in sorted(n for n in archive.namelist() if n.startswith('Annotations/test/') and n.endswith('.json')):
        record = json.loads(archive.read(name))
        source = f'images/test/{record["filename"]}'
        if source in removed or len(record['persons']) != 1:
            continue
        valid = validate_person(record['persons'][0], record['width'], record['height'])
        if valid is not None:
            people.append({'source_image': source, 'box': valid[1], 'class_id': MAP[valid[0]], 'action': valid[0]})
    return people
