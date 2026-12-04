"""Paired image-corruption check on validation data; not field/disaster validation."""
import os
from pathlib import Path
ROOT=Path(os.environ.get('SENTINEL_WORK_DIR',Path(__file__).resolve().parents[2])).resolve()
os.environ['YOLO_CONFIG_DIR']=str(ROOT/'ml-config');os.environ['MPLCONFIGDIR']=str(ROOT/'matplotlib')
import argparse,io,json,hashlib,time
import numpy as np
from PIL import Image,ImageEnhance,ImageFilter
from ultralytics import YOLO,settings
from evaluate_public_blood import iou

def transform(image,name):
    if name=='low_light': return ImageEnhance.Brightness(image).enhance(.3)
    if name=='blur': return image.filter(ImageFilter.GaussianBlur(radius=2))
    if name=='jpeg35':
        stream=io.BytesIO();image.save(stream,format='JPEG',quality=35);stream.seek(0)
        with Image.open(stream) as compressed:return compressed.convert('RGB')
    return image

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int,default=100);a=p.parse_args()
    settings.update({'sync':False}); model=YOLO(a.model,task='detect')
    paths=sorted((a.data/'images/val').glob('*.jpg'))[:a.limit]
    report={'scope':'Paired synthetic image-corruption stress test on validation subset. Not military, disaster, night-camera or clinical validation.',
        'model':a.model,'images':len(paths),'selection':'First sorted validation filenames; fixed before transformation; no test tuning.',
        'confidence':.25,'nms_iou':.7,'match_iou':.5,'size':640,'variants':{},
        'manifest':[{'image':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]}
    for variant in ['original','low_light','blur','jpeg35']:
        counts={'TP':0,'FP':0,'FN':0,'negative_images':0,'false_alarm_images':0};start=time.time()
        for path in paths:
            with Image.open(path) as im:original=im.convert('RGB')
            w,h=original.size;gt=[]
            for line in sorted(set((a.data/'labels/val'/(path.stem+'.txt')).read_text().splitlines())):
                _,cx,cy,bw,bh=map(float,line.split());gt.append(np.array([(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h]))
            result=model.predict(transform(original,variant),imgsz=640,conf=.25,iou=.7,rect=False,device='cpu',verbose=False,save=False)[0]
            used=set();boxes=result.boxes.xyxy.cpu().numpy();scores=result.boxes.conf.cpu().numpy()
            for box in boxes[np.argsort(-scores)]:
                choices=[(iou(box,g),j) for j,g in enumerate(gt) if j not in used]
                if choices and max(choices)[0]>=.5: used.add(max(choices)[1]);counts['TP']+=1
                else: counts['FP']+=1
            counts['FN']+=len(gt)-len(used)
            if not gt:counts['negative_images']+=1;counts['false_alarm_images']+=bool(len(boxes))
        counts.update({'precision':counts['TP']/max(counts['TP']+counts['FP'],1),
            'recall':counts['TP']/max(counts['TP']+counts['FN'],1),'elapsed_seconds':time.time()-start})
        report['variants'][variant]=counts;a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2))
        print(variant,json.dumps(counts),flush=True)
if __name__=='__main__':main()
