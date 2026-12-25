"""Train on audited crops; choose on validation only. Test is a separate command."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch.utils.data import Dataset, DataLoader
from model import PostureNet, tensor_image, classification_metrics, CLASSES, IMAGE_SIZE


class Crops(Dataset):
    def __init__(self, root, rows, augment=False):
        self.root, self.rows, self.augment = root, rows, augment
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root/row['crop']) as source:
            image = source.convert('RGB')
        if self.augment:
            if random.random() < .5:
                image = ImageOps.mirror(image)
            image = ImageEnhance.Brightness(image).enhance(random.uniform(.8, 1.2))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(.8, 1.2))
        return tensor_image(image), row['class_id']


def evaluate(model, loader, device):
    target, predicted = [], []
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            prediction = model(images.to(device)).argmax(1).cpu().tolist()
            target.extend(labels.tolist()); predicted.extend(prediction)
    return classification_metrics(target, predicted)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--head-epochs', type=int, default=15)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    manifest_path = args.data/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    splits = {name: [r for r in manifest['samples'] if r['split'] == name] for name in ['train', 'val']}
    loaders = {name: DataLoader(Crops(args.data, rows), batch_size=64, shuffle=False, num_workers=0)
               for name, rows in splits.items()}
    model = PostureNet(pretrained=True).to(args.device)
    started = time.monotonic()
    features = {}
    model.eval()
    with torch.inference_mode():
        for name, loader in loaders.items():
            xs, ys = [], []
            for images, labels in loader:
                xs.append(model.encode(images.to(args.device)).cpu()); ys.append(labels)
            features[name] = (torch.cat(xs), torch.cat(ys))
            print('Encoded', name, len(features[name][1]), flush=True)
    features = {name: (x.clone(), y.clone()) for name, (x, y) in features.items()}
    best = -1.0
    history = []
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=.002, weight_decay=.01)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=.05)
    for epoch in range(args.head_epochs):
        model.head.train()
        order = torch.randperm(len(features['train'][1]))
        loss_sum = 0
        for indices in order.split(128):
            images, labels = (x[indices].to(args.device) for x in features['train'])
            optimizer.zero_grad(); loss = criterion(model.head(images), labels)
            loss.backward(); optimizer.step(); loss_sum += float(loss.detach())*len(indices)
        model.eval()
        with torch.inference_mode():
            logits = model.head(features['val'][0].to(args.device)).cpu()
        metrics = classification_metrics(features['val'][1].numpy(), logits.argmax(1).numpy())
        row = {'stage': 'head', 'epoch': epoch+1, 'loss': loss_sum/len(order), 'val': metrics}
        history.append(row)
        print(json.dumps({'stage': 'head', 'epoch': epoch+1, 'val_macro_f1': metrics['macro_f1']}), flush=True)
        if metrics['macro_f1'] > best:
            best = metrics['macro_f1']; torch.save({'state_dict': model.cpu().state_dict(), 'classes': CLASSES,
                'image_size': IMAGE_SIZE, 'seed': args.seed, 'stage': 'head', 'epoch': epoch+1}, args.out/'best.pt')
            model.to(args.device)
    checkpoint = torch.load(args.out/'best.pt', map_location=args.device, weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    # Fine-tune final feature blocks, keeping early features and all BN statistics fixed.
    for p in model.features.parameters(): p.requires_grad = False
    for block in list(model.features.children())[-4:]:
        for p in block.parameters(): p.requires_grad = True
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=.01)
    augmented = DataLoader(Crops(args.data, splits['train'], augment=True), batch_size=32, shuffle=True, num_workers=0)
    for epoch in range(args.epochs):
        model.eval(); model.head.train()
        loss_sum = 0
        for images, labels in augmented:
            optimizer.zero_grad(); loss = criterion(model(images.to(args.device)), labels.to(args.device))
            loss.backward(); optimizer.step(); loss_sum += float(loss.detach())*len(labels)
        metrics = evaluate(model, loaders['val'], args.device)
        row = {'stage': 'finetune', 'epoch': epoch+1, 'loss': loss_sum/len(splits['train']), 'val': metrics}
        history.append(row)
        print(json.dumps({'stage': 'finetune', 'epoch': epoch+1, 'val_macro_f1': metrics['macro_f1']}), flush=True)
        if metrics['macro_f1'] > best:
            best = metrics['macro_f1']; torch.save({'state_dict': model.cpu().state_dict(), 'classes': CLASSES,
                'image_size': IMAGE_SIZE, 'seed': args.seed, 'stage': 'finetune', 'epoch': epoch+1}, args.out/'best.pt')
            model.to(args.device)
        (args.out/'history.json').write_text(json.dumps(history, indent=2))
    config = {**vars(args), 'data': args.data.name, 'out': args.out.name, 'classes': CLASSES,
              'image_size': IMAGE_SIZE, 'parameters': sum(p.numel() for p in model.parameters()),
              'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              'seconds': time.monotonic()-started, 'torch': torch.__version__,
              'selection': 'maximum validation macro F1 across head and fine-tune stages; test unopened'}
    (args.out/'config.json').write_text(json.dumps(config, indent=2))
    (args.out/'history.json').write_text(json.dumps(history, indent=2))
    print(json.dumps(config), flush=True)


if __name__ == '__main__': main()
