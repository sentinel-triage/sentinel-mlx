"""Small frozen-feature FUSeg localization baseline, not trauma or scar inference."""
import argparse, hashlib, json, random, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

class WoundNet(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        # Early ImageNet features retain spatial detail at 1/8 input resolution.
        self.features = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None).features[:4]
        self.head = nn.Sequential(nn.Conv2d(24,16,3,padding=1), nn.ReLU(), nn.Conv2d(16,1,1))
        self.register_buffer('mean',torch.tensor([.485,.456,.406]).reshape(1,3,1,1))
        self.register_buffer('std',torch.tensor([.229,.224,.225]).reshape(1,3,1,1))
    def encode(self,x): return self.features((x-self.mean)/self.std)
    def decode(self,x): return nn.functional.interpolate(self.head(x),size=(256,256),mode='bilinear',align_corners=False)
    def forward(self,x): return self.decode(self.encode(x))

def tensor(path, mask=False):
    with Image.open(path) as im:
        im=im.convert('L' if mask else 'RGB').resize((256,256), Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR)
        a=np.array(im,copy=True)
    return torch.from_numpy((a>0).astype(np.float32))[None] if mask else torch.from_numpy(a).permute(2,0,1).float()/255

def audit(root):
    provenance=json.loads((root/'provenance.json').read_text())
    samples=[]; seen=set(); excluded=[]
    for split in ['validation','train']:
        for path in sorted((root/split/'images').glob('*.png')):
            label=root/split/'labels'/path.name
            if not label.exists(): raise ValueError('Missing mask: '+str(label))
            raw=path.read_bytes(); digest=hashlib.sha256(raw).hexdigest()
            with Image.open(path) as im:
                pixels=hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()
                with Image.open(label) as mask:
                    if im.size != mask.size: raise ValueError('Mask dimensions mismatch')
            if digest in seen or pixels in seen:
                excluded.append({'image':str(path.relative_to(root)),'reason':'exact_or_pixel_duplicate'}); continue
            seen.update([digest,pixels])
            samples.append({'image':str(path.relative_to(root)),'label':str(label.relative_to(root)),
                            'split':split,'sha256':digest,'mask_sha256':hashlib.sha256(label.read_bytes()).hexdigest()})
    return {'source_revision':provenance['revision'],'samples':samples,'excluded':excluded,
            'limitations':['Original train/validation split retained; no test labels obtained.',
                          'Patient identifiers not available; patient independence not established.',
                          'Chronic foot ulcers are not acute trauma or healed cutaneous scars.',
                          'Public research challenge; commercial redistribution permission not established.']}

def metrics(logits, masks):
    pred=logits.sigmoid()>=.5; gt=masks>=.5
    inter=(pred&gt).sum((1,2,3)).float()
    pa=pred.sum((1,2,3)).float(); ga=gt.sum((1,2,3)).float()
    dice=torch.where(pa+ga>0,2*inter/(pa+ga).clamp_min(1),torch.ones_like(inter))
    union=pa+ga-inter
    iou=torch.where(union>0,inter/union.clamp_min(1),torch.ones_like(inter))
    return {'images':len(masks),'mean_dice':float(dice.mean()),'mean_iou':float(iou.mean()),
            'pixel_precision':float(inter.sum()/pa.sum().clamp_min(1)),
            'pixel_recall':float(inter.sum()/ga.sum().clamp_min(1)),
            'threshold':.5,'empty_mask_convention':'Both empty => Dice/IoU=1'}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=12);p.add_argument('--threads',type=int,default=1); a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(a.threads);torch.manual_seed(42);np.random.seed(42);random.seed(42)
    started=time.time(); report=audit(a.data)
    (a.out/'manifest.json').write_text(json.dumps(report,indent=2))
    model=WoundNet(pretrained=True).eval()
    for param in model.features.parameters(): param.requires_grad_(False)
    cache={}
    for split in ['train','validation']:
        rows=[r for r in report['samples'] if r['split']==split]
        xs=[];ys=[]
        with torch.no_grad():
            for i in range(0,len(rows),8):
                group=rows[i:i+8]
                images=torch.stack([tensor(a.data/r['image']) for r in group])
                xs.append(model.encode(images));ys.append(torch.stack([tensor(a.data/r['label'],True) for r in group]))
        cache[split]=(torch.cat(xs),torch.cat(ys))
        print('ENCODED',split,len(rows),flush=True)
    optimizer=torch.optim.AdamW(model.head.parameters(),lr=.001,weight_decay=.01)
    best=-1; history=[]
    for epoch in range(a.epochs):
        model.head.train();total=0
        for ids in torch.randperm(len(cache['train'][0])).split(16):
            x,y=(v[ids] for v in cache['train'])
            # Flip features and masks together; never mix validation into training.
            if random.random()<.5: x=x.flip(-1); y=y.flip(-1)
            logits=model.decode(x);prob=logits.sigmoid()
            bce=nn.functional.binary_cross_entropy_with_logits(logits,y)
            dice=1-(2*(prob*y).sum((1,2,3))+1)/(prob.sum((1,2,3))+y.sum((1,2,3))+1)
            loss=bce+dice.mean(); optimizer.zero_grad();loss.backward();optimizer.step();total+=float(loss.detach())*len(ids)
        model.eval()
        with torch.no_grad():
            predicted=torch.cat([model.decode(v) for v in cache['validation'][0].split(16)])
            result=metrics(predicted,cache['validation'][1])
        row={'epoch':epoch+1,'loss':total/len(cache['train'][0]),'validation':result}
        history.append(row); print(json.dumps(row),flush=True)
        if result['mean_dice']>best:
            best=result['mean_dice'];torch.save({'state_dict':model.state_dict(),'epoch':epoch+1,
                'validation':result,'purpose':'FUSeg chronic wound localization research only'},a.out/'best.pt')
        (a.out/'history.json').write_text(json.dumps(history,indent=2))
    result={'best_validation_dice':best,'parameters':sum(p.numel() for p in model.parameters()),
        'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
        'elapsed_seconds':time.time()-started,'arguments':{k:str(v) for k,v in vars(a).items()},
        'test_status':'No independent test evaluated; validation used for model selection.',
        'checkpoint_sha256':hashlib.sha256((a.out/'best.pt').read_bytes()).hexdigest(),
        'limitations':report['limitations']}
    (a.out/'result.json').write_text(json.dumps(result,indent=2));print('COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__': main()
