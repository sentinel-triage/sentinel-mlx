"""Cache the first POLAR study's people with YOLO26n person boxes, under Ultralytics or MLX, and YOLO26n-pose detections."""
import argparse
import io
from pathlib import Path
import sys
import time
import zipfile
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'training'/'keypoints')]
from collect_pose import CONFIDENCE, IMAGE_SIZE, detect as pose_detect
from pose_features import COLUMNS, first_study_people, group_rows, person_boxes
from ultralytics import YOLO


def ultralytics_detector(weights):
    model = YOLO(str(weights))
    return lambda image: person_boxes(model, image, CONFIDENCE, IMAGE_SIZE)


def mlx_detector(weights):
    from posture_head import SinglePassPosture
    from yolo26mlx import YOLO as MlxYOLO
    runner = SinglePassPosture(MlxYOLO(str(weights), verbose=False), compiled=False)

    def run(image):
        prepared, original, info = runner.preprocess(image)
        output, _ = runner.forward(prepared)
        return runner.persons(output, original, info, CONFIDENCE)[:, :5]
    return run


RUNTIMES = {'ultralytics': ultralytics_detector, 'mlx': mlx_detector}


def main():
    p = argparse.ArgumentParser(); p.add_argument('--polar-zip', type=Path, required=True); p.add_argument('--detector', type=Path, required=True)
    p.add_argument('--runtime', choices=RUNTIMES, default='ultralytics')
    p.add_argument('--pose-weights', type=Path, required=True); p.add_argument('--pose-cache', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    archive = zipfile.ZipFile(a.polar_zip)
    people = first_study_people(archive)
    cache = np.load(a.pose_cache)
    known_pose = dict(zip((str(n) for n in cache['names']), group_rows(cache['detections'], len(cache['names']))))
    find_people = RUNTIMES[a.runtime](a.detector)
    pose_model, detector, pose, added, started = None, [], [], [], time.monotonic()
    for index, person in enumerate(people):
        source = person['source_image']
        with Image.open(io.BytesIO(archive.read(source))) as opened:
            image = opened.convert('RGB')
        found = find_people(image)
        detector.append(np.column_stack((np.full(len(found), index), found)))
        if source in known_pose:
            rows = known_pose[source]
        else:
            pose_model = pose_model or YOLO(str(a.pose_weights))
            rows = pose_detect(pose_model, image)
            added.append(source)
        pose.append(np.column_stack((np.full(len(rows), index), rows)))
        if (index+1) % 500 == 0:
            print(index+1, f'{time.monotonic()-started:.0f}s', flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, names=np.array([q['source_image'] for q in people]), boxes=np.array([q['box'] for q in people], dtype=np.float32),
                        target=np.array([q['class_id'] for q in people]), detector=np.concatenate(detector).astype(np.float32),
                        pose=np.concatenate(pose).reshape(-1, COLUMNS+1).astype(np.float32), pose_added=np.array(added), confidence=CONFIDENCE)
    print(f'{len(people)} people, pose run on {len(added)} images not in the cache, {time.monotonic()-started:.0f}s', flush=True)


if __name__ == '__main__': main()
