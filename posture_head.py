"""Single-pass posture head on YOLO26n neck features. Research proxy, not clinical triage."""
import json
import mlx.core as mx
from mlx.utils import tree_flatten
import mlx.nn as nn
import numpy as np
from PIL import Image

CLASSES = ['lying', 'sitting', 'standing', 'other']
LABELS = ['LYING', 'SITTING', 'STANDING', 'OTHER']
VARIANTS = ['blueprint', 'multiscale', 'multiscale_geometry']
STRIDES = (8, 16, 32)
ROI_SIZE = 7
ROI_CHANNELS = 448
P5_CHANNELS = 256
PERSON_CLASS = 0
ROTATIONS = (90, 270)


def roi_align(feature, boxes, stride, size=ROI_SIZE, oversample=2):
    """Bilinear RoIAlign. feature (H, W, C), boxes (N, 4) in input pixels -> (N, size, size, C)."""
    height, width = feature.shape[:2]
    grid = size*oversample
    steps = (mx.arange(grid)+.5)/grid
    x1, y1, x2, y2 = [boxes[:, i:i+1]/stride for i in range(4)]
    # Feature cell i has its center at input coordinate (i+.5)*stride.
    xs = mx.clip(x1+(x2-x1)*steps-.5, 0, width-1)
    ys = mx.clip(y1+(y2-y1)*steps-.5, 0, height-1)
    x0, y0 = mx.floor(xs), mx.floor(ys)
    wx, wy = (xs-x0)[:, None, :, None], (ys-y0)[:, :, None, None]
    x0, y0 = x0.astype(mx.int32), y0.astype(mx.int32)
    x1, y1 = mx.minimum(x0+1, width-1), mx.minimum(y0+1, height-1)

    def at(y, x):
        return feature[y[:, :, None], x[:, None, :]]
    sampled = (at(y0, x0)*(1-wx)+at(y0, x1)*wx)*(1-wy)+(at(y1, x0)*(1-wx)+at(y1, x1)*wx)*wy
    shape = (sampled.shape[0], size, oversample, size, oversample, sampled.shape[-1])
    return sampled.reshape(shape).mean(axis=(2, 4))


def box_geometry(boxes, width, height):
    """Log aspect ratio and log relative area; RoIAlign warps boxes to squares and loses both."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    w, h = np.maximum(boxes[:, 2]-boxes[:, 0], 1), np.maximum(boxes[:, 3]-boxes[:, 1], 1)
    return np.stack([np.log(h/w), np.log(w*h/(width*height))], axis=1).astype(np.float32)


def rotate_view(source, degrees):
    """Rotate a PIL image or numpy frame counterclockwise; a lying person then looks upright."""
    if isinstance(source, Image.Image):
        return source.transpose(Image.Transpose.ROTATE_90 if degrees == 90 else Image.Transpose.ROTATE_270)
    return np.rot90(source, 1 if degrees == 90 else 3).copy()


def unrotate_boxes(boxes, degrees, width, height):
    """Map xyxy boxes from a rotated view back to the upright width x height image."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    x1, y1, x2, y2 = boxes.T
    if degrees == 0:
        return boxes
    if degrees == 90:
        return np.stack([width-y2, x1, width-y1, x2], axis=1)
    if degrees == 270:
        return np.stack([y1, height-x2, y2, height-x1], axis=1)
    raise ValueError(f'Unsupported rotation: {degrees}')


def box_iou(box, boxes):
    x1, y1 = np.maximum(box[0], boxes[:, 0]), np.maximum(box[1], boxes[:, 1])
    x2, y2 = np.minimum(box[2], boxes[:, 2]), np.minimum(box[3], boxes[:, 3])
    overlap = np.maximum(x2-x1, 0)*np.maximum(y2-y1, 0)
    area = (box[2]-box[0])*(box[3]-box[1])+(boxes[:, 2]-boxes[:, 0])*(boxes[:, 3]-boxes[:, 1])
    return overlap/np.maximum(area-overlap, 1e-6)


def nms(rows, threshold=.5):
    """rows (N, 5+) with xyxy then confidence; keeps the most confident of overlapping boxes."""
    order, keep = rows[:, 4].argsort()[::-1], []
    while len(order):
        keep.append(order[0])
        order = order[1:][box_iou(rows[order[0], :4], rows[order[1:], :4]) < threshold]
    return rows[keep]


class PostureHead(nn.Module):
    def __init__(self, variant, mean=None, std=None):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f'Unknown variant: {variant}')
        self.variant = variant
        self.mean = mx.zeros((ROI_CHANNELS,)) if mean is None else mx.array(mean)
        self.std = mx.ones((ROI_CHANNELS,)) if std is None else mx.array(std)
        self.dropout = nn.Dropout(.3)
        if variant == 'blueprint':
            self.fc0 = nn.Linear(P5_CHANNELS, 256)
            inputs = 256
        else:
            self.reduce = nn.Conv2d(ROI_CHANNELS, 32, 1)
            inputs = 32*ROI_SIZE*ROI_SIZE+(2 if variant == 'multiscale_geometry' else 0)
        self.fc1 = nn.Linear(inputs, 128)
        self.fc2 = nn.Linear(128, len(CLASSES))
        self.freeze(keys=['mean', 'std'], recurse=False)

    def __call__(self, roi, geometry):
        x = (roi-self.mean)/self.std
        if self.variant == 'blueprint':
            x = nn.relu(self.fc0(x[..., -P5_CHANNELS:].mean(axis=(1, 2))))
        else:
            x = nn.relu(self.reduce(x)).reshape(x.shape[0], -1)
            if self.variant == 'multiscale_geometry':
                x = mx.concatenate([x, geometry], axis=1)
        return self.fc2(nn.relu(self.fc1(self.dropout(x))))


def save_head(head, path, **metadata):
    arrays = dict(tree_flatten(head.parameters()))
    mx.save_safetensors(str(path), arrays, metadata={'variant': head.variant, 'classes': json.dumps(CLASSES),
                                                     **{k: str(v) for k, v in metadata.items()}})


def load_head(path):
    arrays, metadata = mx.load(str(path), return_metadata=True)
    if json.loads(metadata['classes']) != CLASSES:
        raise ValueError(f'Unexpected classes in {path}')
    head = PostureHead(metadata['variant'])
    head.load_weights(list(arrays.items()))
    head.eval()
    return head


def forward_with_features(net, x):
    """DetectionModel._forward_once, also returning the neck features given to Detect."""
    outputs, features, detect = [], None, net.model[-1]
    for layer in net.model:
        if layer.f != -1:
            x = outputs[layer.f] if isinstance(layer.f, int) else [outputs[j] if j != -1 else x for j in layer.f]
        if layer is detect:
            features = x
        x = layer(x)
        outputs.append(x if layer.i in net.save else None)
    return x, features


class SinglePassPosture:
    """One YOLO26n forward pass yields person boxes and, given a head, each box's posture."""
    def __init__(self, yolo, head=None, compiled=True):
        from yolo26mlx.engine.predictor import Predictor
        # Reuses the detector's own pre- and post-processing so boxes match YOLO.predict.
        self.predictor = Predictor(model=yolo.model, task='detect', names=yolo.names, stride=yolo.stride)
        self.head = head

        def forward(x):
            output, features = forward_with_features(yolo.model, x)
            return output, *features
        self._forward = mx.compile(forward) if compiled else forward

    def preprocess(self, source, imgsz=640):
        image, _, original, info = self.predictor._preprocess_single(source, imgsz, True)
        return image[None], original, info

    def forward(self, image):
        output, *features = self._forward(image)
        mx.eval(output, *features)
        return output, features

    def detections(self, output, original, info, conf):
        """All detections as (N, 6) xyxy, confidence, class in original image pixels."""
        boxes = self.predictor._postprocess(output, 0, original, '', info, conf).boxes
        return np.column_stack((np.array(boxes.xyxy).reshape(-1, 4), np.array(boxes.conf).reshape(-1),
                                np.array(boxes.cls).reshape(-1))).astype(np.float32)

    def persons(self, output, original, info, conf):
        rows = self.detections(output, original, info, conf)
        return rows[rows[:, 5] == PERSON_CLASS]

    def rotated_views(self, source, conf, imgsz=640):
        """Person boxes from the 90 and 270 degree views, in upright pixels. Two more detection passes."""
        height, width = (source.height, source.width) if isinstance(source, Image.Image) else source.shape[:2]
        views = {}
        for degrees in ROTATIONS:
            image, original, info = self.preprocess(rotate_view(source, degrees), imgsz)
            output, _ = self.forward(image)
            found = self.persons(output, original, info, conf)
            views[degrees] = np.column_stack((unrotate_boxes(found[:, :4], degrees, width, height), found[:, 4:]))
        return views

    def with_rotated(self, source, detections, conf, imgsz=640):
        """Adds person boxes from 90 and 270 degree views. Two more detection passes; features stay upright."""
        merged = np.concatenate([detections, *self.rotated_views(source, conf, imgsz).values()])
        return nms(merged) if len(merged) else merged

    @staticmethod
    def roi(features, boxes, info):
        """RoI features for boxes in original image pixels -> (N, 7, 7, 448)."""
        shift = np.array([info['dw'], info['dh'], info['dw'], info['dh']], dtype=np.float32)
        scaled = mx.array(np.asarray(boxes, dtype=np.float32).reshape(-1, 4)*info['ratio']+shift)
        return mx.concatenate([roi_align(f[0], scaled, s) for f, s in zip(features, STRIDES)], axis=-1)

    def classify(self, features, boxes, original, info):
        height, width = original.shape[:2]
        logits = self.head(self.roi(features, boxes, info), mx.array(box_geometry(boxes, width, height)))
        return np.array(mx.softmax(logits, axis=1))

    def predict(self, source, conf=.25, imgsz=640, rotated=False):
        """Returns person detections (N, 6) and posture probabilities (N, 4)."""
        image, original, info = self.preprocess(source, imgsz)
        output, features = self.forward(image)
        detections = self.persons(output, original, info, conf)
        if rotated:
            detections = self.with_rotated(source, detections, conf, imgsz)
        if len(detections) == 0:
            return detections, np.empty((0, len(CLASSES)), dtype=np.float32)
        return detections, self.classify(features, detections[:, :4], original, info)
