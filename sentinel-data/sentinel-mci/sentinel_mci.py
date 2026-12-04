"""SENTINEL-MCI collection tools: validate, split, measure agreement and package a release.

Standard library only. Enumerations and required fields come from schema.json next to this file.

A collection root holds:
    sessions/S001.json          one file per session (location, scenario, conditions, cameras)
    consent/registry.jsonl      one line per participant: consent version, date, scopes, withdrawal
    labels/S001.jsonl           final (adjudicated) labels, one line per annotated frame
    double/A01/S001.jsonl       optional: independent labels of a calibration subset, one folder per annotator
    reference/start.jsonl       START category per casualty per session, by a certified assessor
    frames/S001/C01/000123.jpg  extracted frames

    python sentinel_mci.py validate ROOT [--hash]
    python sentinel_mci.py split ROOT --out splits.json
    python sentinel_mci.py agreement ROOT --first A01 --second A02
    python sentinel_mci.py package ROOT --splits splits.json --out RELEASE
"""
import argparse
from collections import Counter, defaultdict
from datetime import date
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import sys

HERE = Path(__file__).resolve().parent
SCHEMA = json.loads((HERE/'schema.json').read_text())
DEFS = SCHEMA['$defs']
POSTURES = DEFS['posture']['enum']
DOWN = set(DEFS['down']['const'])
TO_POLAR = DEFS['posture_to_polar']['const']
SPLITS = ('train', 'validation', 'test')
RELEASE_SCOPE = 'controlled_release'
TYPES = {'string': str, 'number': (int, float), 'integer': int, 'boolean': bool, 'array': list, 'object': dict, 'null': type(None)}


# A small validator for the subset of JSON Schema that schema.json uses.

def check(value, spec, where, errors):
    if '$ref' in spec:
        spec = DEFS[spec['$ref'].split('/')[-1]]
    if 'const' in spec and value != spec['const']:
        errors.append(f'{where}: must be {spec["const"]!r}')
        return
    if 'enum' in spec and value not in spec['enum']:
        errors.append(f'{where}: {value!r} not in {spec["enum"]}')
        return
    kinds = spec.get('type')
    if kinds:
        kinds = [kinds] if isinstance(kinds, str) else kinds
        if isinstance(value, bool) and 'boolean' not in kinds:
            errors.append(f'{where}: expected {"/".join(kinds)}')
            return
        if not any(isinstance(value, TYPES[k]) for k in kinds):
            errors.append(f'{where}: expected {"/".join(kinds)}')
            return
    if isinstance(value, str):
        if 'pattern' in spec and not re.match(spec['pattern'], value):
            errors.append(f'{where}: {value!r} does not match {spec["pattern"]}')
        if spec.get('format') == 'date':
            try:
                date.fromisoformat(value)
            except ValueError:
                errors.append(f'{where}: {value!r} is not a date')
        if len(value) < spec.get('minLength', 0):
            errors.append(f'{where}: too short')
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if 'minimum' in spec and value < spec['minimum']:
            errors.append(f'{where}: below {spec["minimum"]}')
        if 'maximum' in spec and value > spec['maximum']:
            errors.append(f'{where}: above {spec["maximum"]}')
    if isinstance(value, list):
        if len(value) < spec.get('minItems', 0) or len(value) > spec.get('maxItems', len(value)):
            errors.append(f'{where}: wrong number of items')
        for i, item in enumerate(value):
            if 'items' in spec:
                check(item, spec['items'], f'{where}[{i}]', errors)
    if isinstance(value, dict):
        for key in spec.get('required', []):
            if key not in value:
                errors.append(f'{where}: missing {key}')
        for key, sub in spec.get('properties', {}).items():
            if key in value:
                check(value[key], sub, f'{where}.{key}', errors)


# Reading a collection.

def read_jsonl(path):
    with open(path, encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load(root):
    root = Path(root)
    sessions = {p.stem: json.loads(p.read_text()) for p in sorted((root/'sessions').glob('*.json'))}
    consent = read_jsonl(root/'consent'/'registry.jsonl')
    labels = {p.stem: read_jsonl(p) for p in sorted((root/'labels').glob('*.jsonl'))}
    reference_path = root/'reference'/'start.jsonl'
    reference = read_jsonl(reference_path) if reference_path.exists() else []
    return sessions, consent, labels, reference


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def participants_in(record):
    return {p['participant_id'] for p in record['persons']}


def validate(root, hash_frames=False):
    """Return (errors, warnings). Errors block a release; warnings need a look."""
    root = Path(root)
    errors, warnings = [], []
    sessions, consent, labels, reference = load(root)
    cameras = {}
    for name, session in sessions.items():
        check(session, DEFS['session'], f'sessions/{name}.json', errors)
        if session.get('session_id') != name:
            errors.append(f'sessions/{name}.json: session_id must match the file name')
        ids = [c.get('camera_id') for c in session.get('cameras', [])]
        if len(ids) != len(set(ids)):
            errors.append(f'sessions/{name}.json: camera ids repeat')
        cameras |= {(name, c.get('camera_id')): c for c in session.get('cameras', [])}
    registry = {}
    for i, row in enumerate(consent):
        check(row, DEFS['consent'], f'consent line {i+1}', errors)
        pid = row.get('participant_id')
        if pid in registry:
            errors.append(f'consent line {i+1}: {pid} listed twice')
        registry[pid] = row
    seen_frames, tracks = set(), {}
    for name, records in labels.items():
        if name not in sessions:
            errors.append(f'labels/{name}.jsonl: no session file')
        for i, record in enumerate(records):
            where = f'labels/{name}.jsonl line {i+1}'
            check(record, DEFS['frame'], where, errors)
            frame = record.get('frame', '')
            if record.get('session_id') != name or not frame.startswith(f'{name}/{record.get("camera_id")}/'):
                errors.append(f'{where}: frame path, session and camera disagree')
            if frame in seen_frames:
                errors.append(f'{where}: {frame} labelled twice')
            seen_frames.add(frame)
            camera = cameras.get((name, record.get('camera_id')))
            if camera is None:
                errors.append(f'{where}: camera {record.get("camera_id")} not in the session')
            elif (camera.get('width'), camera.get('height')) != (record.get('width'), record.get('height')):
                errors.append(f'{where}: frame size differs from the camera')
            for j, person in enumerate(record.get('persons', [])):
                box = person.get('box_xyxy', [])
                if len(box) == 4 and not (0 <= box[0] < box[2] <= record.get('width', 0) and 0 <= box[1] < box[3] <= record.get('height', 0)):
                    errors.append(f'{where} person {j}: box outside the frame or empty')
                pid = person.get('participant_id')
                if pid != 'unknown' and pid not in registry:
                    errors.append(f'{where} person {j}: {pid} has no consent record')
                key = (name, record.get('camera_id'), person.get('track_id'))
                if tracks.setdefault(key, pid) != pid:
                    errors.append(f'{where} person {j}: track {person.get("track_id")} changes participant')
            if hash_frames:
                path = root/'frames'/frame
                if not path.exists():
                    errors.append(f'{where}: {frame} missing')
                elif sha256(path) != record.get('sha256'):
                    errors.append(f'{where}: {frame} checksum differs')
    casualties = defaultdict(set)
    for name, records in labels.items():
        for record in records:
            casualties[name] |= {p['participant_id'] for p in record.get('persons', []) if p.get('role') == 'casualty'}
    pairs = set()
    for i, row in enumerate(reference):
        where = f'reference line {i+1}'
        check(row, DEFS['reference'], where, errors)
        pair = (row.get('session_id'), row.get('participant_id'))
        if pair in pairs:
            errors.append(f'{where}: two START calls for {pair}')
        pairs.add(pair)
        if row.get('session_id') not in sessions:
            errors.append(f'{where}: unknown session')
        if row.get('participant_id') not in registry:
            errors.append(f'{where}: {row.get("participant_id")} has no consent record')
        elif row.get('participant_id') not in casualties.get(row.get('session_id'), set()):
            warnings.append(f'{where}: {row.get("participant_id")} never labelled as a casualty in {row.get("session_id")}')
    for session, people in casualties.items():
        for pid in sorted(people-{p for s, p in pairs if s == session}):
            warnings.append(f'{session}: casualty {pid} has no START reference')
    return errors, warnings


# Splits that keep places and people apart.

class Groups:
    def __init__(self, items):
        self.parent = {i: i for i in items}

    def root(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def join(self, a, b):
        self.parent[self.root(a)] = self.root(b)


def split(root, fractions=(.7, .1, .2), seed=2026):
    """Assign whole connected groups of sessions to splits. Sessions are connected when they share
    a location or a participant, so no place and no person appears in two splits."""
    sessions, _, labels, _ = load(root)
    groups = Groups(sessions)
    by_location, by_person = defaultdict(list), defaultdict(list)
    for name, session in sessions.items():
        by_location[session['location_id']].append(name)
    for name, records in labels.items():
        for pid in set().union(*(participants_in(r) for r in records)) - {'unknown'}:
            by_person[pid].append(name)
    for linked in [*by_location.values(), *by_person.values()]:
        for other in linked[1:]:
            groups.join(linked[0], other)
    components = defaultdict(list)
    for name in sessions:
        components[groups.root(name)].append(name)
    components = sorted(sorted(c) for c in components.values())
    if len(components) < len(SPLITS):
        raise ValueError(f'only {len(components)} independent group(s) of sessions: every split needs its own '
                         'locations and participants. Film the test sessions at another place with other people.')
    size = {tuple(c): sum(len(labels.get(s, [])) for s in c) for c in components}
    random.Random(seed).shuffle(components)
    components.sort(key=lambda c: -size[tuple(c)])
    total, members = sum(size.values()), {s: [] for s in SPLITS}
    share = dict(zip(SPLITS, fractions))
    for component in components:
        # Largest groups first, each to the split furthest below its share of frames.
        target = max(SPLITS, key=lambda s: share[s]*total-sum(size[tuple(c)] for c in members[s]))
        members[target].append(component)
    for target in SPLITS:
        if not members[target]:
            donor = max(SPLITS, key=lambda s: len(members[s]))
            smallest = min(members[donor], key=lambda c: size[tuple(c)])
            members[donor].remove(smallest)
            members[target].append(smallest)
    assigned = {name: s for s in SPLITS for c in members[s] for name in c}
    frames = {s: sum(size[tuple(c)] for c in members[s]) for s in SPLITS}
    return {'sessions': dict(sorted(assigned.items())), 'frames': frames, 'groups': len(components), 'seed': seed,
            'rule': 'sessions that share a location or a participant are in the same split'}


# Agreement between two annotators on a calibration subset.

def iou(a, b):
    w = max(min(a[2], b[2])-max(a[0], b[0]), 0)
    h = max(min(a[3], b[3])-max(a[1], b[1]), 0)
    overlap = w*h
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-overlap
    return overlap/union if union > 0 else 0.0


def cohen_kappa(first, second, classes):
    n = len(first)
    if n == 0:
        return None
    observed = sum(a == b for a, b in zip(first, second))/n
    expected = sum((first.count(c)/n)*(second.count(c)/n) for c in classes)
    return 1.0 if expected == 1 else (observed-expected)/(1-expected)


def agreement(root, first, second):
    """Posture agreement (Cohen's kappa, seven classes and lying versus not) and box IoU, on people
    both annotators labelled, matched by frame and track."""
    root = Path(root)

    def people(annotator):
        out = {}
        for path in sorted((root/'double'/annotator).glob('*.jsonl')):
            for record in read_jsonl(path):
                for person in record['persons']:
                    out[(record['frame'], person['track_id'])] = person
        return out
    a, b = people(first), people(second)
    shared = sorted(a.keys() & b.keys())
    postures = [a[k]['posture'] for k in shared], [b[k]['posture'] for k in shared]
    down = [[p in DOWN for p in side] for side in postures]
    ious = [iou(a[k]['box_xyxy'], b[k]['box_xyxy']) for k in shared]
    return {'people_both': len(shared), 'only_first': len(a.keys()-b.keys()), 'only_second': len(b.keys()-a.keys()),
            'posture_kappa': cohen_kappa(*postures, POSTURES), 'posture_agreement': sum(x == y for x, y in zip(*postures))/max(len(shared), 1),
            'down_kappa': cohen_kappa(*down, [True, False]),
            'mean_box_iou': sum(ious)/len(ious) if ious else None, 'boxes_below_iou_0.5': sum(v < .5 for v in ious)}


# Packaging a controlled-access release.

def release_decision(record, registry):
    """Why a frame cannot be released, or None. Every visible person must have consented to release;
    an unblurred face needs its own consent."""
    people = participants_in(record)
    if 'unknown' in people:
        return 'unidentified person in frame'
    for pid in people:
        row = registry[pid]
        if row.get('withdrawn'):
            return 'participant withdrew'
        if RELEASE_SCOPE not in row['scopes']:
            return 'no consent to release'
        if not record['faces_blurred'] and 'unblurred_release' not in row['scopes']:
            return 'face not blurred'
    return None


def package(root, splits, out):
    root, out = Path(root), Path(out)
    if out.exists():
        raise FileExistsError(out)
    errors, _ = validate(root, hash_frames=True)
    if errors:
        raise ValueError(f'{len(errors)} validation errors; run validate first')
    sessions, consent, labels, reference = load(root)
    registry = {row['participant_id']: row for row in consent}
    assignment = splits['sessions']
    rows, dropped, released = defaultdict(list), Counter(), set()
    counts = {s: Counter() for s in SPLITS}
    for name, records in labels.items():
        session = sessions[name]
        cameras = {c['camera_id']: c for c in session['cameras']}
        target = assignment[name]
        for record in records:
            reason = release_decision(record, registry)
            if reason:
                dropped[reason] += 1
                continue
            destination = out/'data'/target/record['frame']
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root/'frames'/record['frame'], destination)
            camera = cameras[record['camera_id']]
            persons = [{'track_id': p['track_id'], 'participant_id': p['participant_id'], 'role': p['role'], 'box_xyxy': p['box_xyxy'],
                        'posture': p['posture'], 'posture_polar': TO_POLAR[p['posture']], 'down': p['posture'] in DOWN,
                        'posture_uncertain': p['posture_uncertain'], 'occlusion': p['occlusion'], 'truncated': p['truncated']}
                       for p in record['persons']]
            rows[target].append({'file_name': record['frame'], 'sha256': record['sha256'], 'session_id': name, 'location_id': session['location_id'],
                                 'scenario_id': session['scenario_id'], 'camera_id': record['camera_id'], 'camera_mount': camera['mount'],
                                 'camera_height_m': camera['height_m'], 'environment': session['environment'], 'lighting': session['lighting'],
                                 'obscurant': session['obscurant'], 'debris_props': session['debris_props'], 'time_s': record['time_s'],
                                 'width': record['width'], 'height': record['height'], 'faces_blurred': record['faces_blurred'], 'persons': persons})
            released |= {(name, pid) for pid in participants_in(record)}
            counts[target].update(p['posture'] for p in record['persons'])
    for target, lines in rows.items():
        with open(out/'data'/target/'metadata.jsonl', 'w', encoding='utf-8') as handle:
            handle.writelines(json.dumps(r, separators=(',', ':'))+'\n' for r in lines)
    starts = [r | {'split': assignment[r['session_id']]} for r in reference if (r['session_id'], r['participant_id']) in released]
    with open(out/'reference.jsonl', 'w', encoding='utf-8') as handle:
        handle.writelines(json.dumps(r, separators=(',', ':'))+'\n' for r in starts)
    for name in ('README.md', 'schema.json', 'sentinel_mci.py'):
        shutil.copy2(HERE/name, out/name)
    shutil.copy2(HERE.parent/'LICENSE-DATA.md', out/'LICENSE.md')
    summary = {'frames': {s: len(rows[s]) for s in SPLITS}, 'postures': {s: dict(counts[s]) for s in SPLITS},
               'dropped_frames': dict(dropped), 'start_references': len(starts), 'split_rule': splits['rule']}
    (out/'manifest.json').write_text(json.dumps(summary, indent=2))
    files = sorted(p for p in out.rglob('*') if p.is_file())
    (out/'checksums.sha256').write_text(''.join(f'{sha256(f)}  {f.relative_to(out)}\n' for f in files))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    v = sub.add_parser('validate'); v.add_argument('root', type=Path); v.add_argument('--hash', action='store_true', help='also check frame files')
    s = sub.add_parser('split'); s.add_argument('root', type=Path); s.add_argument('--out', type=Path, required=True); s.add_argument('--seed', type=int, default=2026)
    g = sub.add_parser('agreement'); g.add_argument('root', type=Path); g.add_argument('--first', required=True); g.add_argument('--second', required=True)
    k = sub.add_parser('package'); k.add_argument('root', type=Path); k.add_argument('--splits', type=Path, required=True); k.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.command == 'validate':
        errors, warnings = validate(a.root, a.hash)
        for e in errors:
            print('error:', e)
        for w in warnings:
            print('warning:', w)
        print(f'{len(errors)} errors, {len(warnings)} warnings')
        sys.exit(1 if errors else 0)
    if a.command == 'split':
        result = split(a.root, seed=a.seed)
        a.out.write_text(json.dumps(result, indent=2))
        print(json.dumps(result['frames']), f'{result["groups"]} groups')
    elif a.command == 'agreement':
        print(json.dumps(agreement(a.root, a.first, a.second), indent=2))
    else:
        print(json.dumps(package(a.root, json.loads(a.splits.read_text()), a.out), indent=2))


if __name__ == '__main__':
    main()
