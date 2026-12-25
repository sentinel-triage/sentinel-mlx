"""Compact crop classifier; not a detector or a clinical severity estimator."""
import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

CLASSES = ['lying', 'sitting', 'standing', 'other']
IMAGE_SIZE = 160


def letterbox(image, size=IMAGE_SIZE):
    image = image.convert('RGB')
    scale = size / max(image.size)
    width, height = [max(1, round(v * scale)) for v in image.size]
    image = image.resize((width, height), Image.Resampling.BILINEAR)
    canvas = Image.new('RGB', (size, size), (114, 114, 114))
    canvas.paste(image, ((size-width)//2, (size-height)//2))
    return canvas


def tensor_image(image):
    return torch.from_numpy(np.asarray(letterbox(image)).copy()).permute(2, 0, 1).float()/255


class PostureNet(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        base = mobilenet_v3_small(weights=weights)
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Linear(576, 128), nn.Hardswish(), nn.Dropout(0.2), nn.Linear(128, 4))
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1))

    def encode(self, image):
        return self.pool(self.features((image-self.mean)/self.std)).flatten(1)

    def forward(self, image):
        return self.head(self.encode(image))


def classification_metrics(target, predicted):
    matrix = np.zeros((4, 4), dtype=np.int64)
    for y, p in zip(target, predicted):
        matrix[int(y), int(p)] += 1
    diagonal = np.diag(matrix)
    precision = diagonal / np.maximum(matrix.sum(0), 1)
    recall = diagonal / np.maximum(matrix.sum(1), 1)
    f1 = 2*precision*recall/np.maximum(precision+recall, 1e-12)
    return {'count': int(matrix.sum()), 'accuracy': float(diagonal.sum()/max(matrix.sum(), 1)),
            'macro_f1': float(f1.mean()), 'confusion_matrix': matrix.tolist(),
            'per_class': {name: {'precision': float(precision[i]), 'recall': float(recall[i]),
                'f1': float(f1[i]), 'support': int(matrix[i].sum())} for i, name in enumerate(CLASSES)}}


def aspect_prediction(width, height):
    ratio = height/max(width, 1)
    return 2 if ratio > 1.6 else 1 if ratio >= 1 else 0
