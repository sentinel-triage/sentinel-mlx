"""Evaluate detection at a fixed threshold; no tuning on held-out test."""
import os
from pathlib import Path
ROOT=Path(os.environ.get('SENTINEL_WORK_DIR', Path(__file__).resolve().parents[2])).resolve()
os.environ['YOLO_CONFIG_DIR']=str(ROOT/'ml-config')
os.environ['MPLCONFIGDIR']=str(ROOT/'matplotlib')
import argparse, json, time
import numpy as np
from PIL import Image
from ultralytics import YOLO, settings


def iou(a,b):
    lo=np.maximum(a[:2],b[:2]); hi=np.minimum(a[2:],b[2:])
    intersection=np.maximum(hi-lo,0).prod()
    return float(intersection/max((a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-intersection,1e-12))


def fixed_evaluation(model, dataset, split, size, device):
    tp=fp=fn=negative_images=false_alarm_images=0
    paths=sorted((dataset/'images'/split).glob('*.jpg'))
    start=time.time()
    results=model.predict(source=str(dataset/'images'/split),imgsz=size,device=device,
                          conf=0.25,iou=0.7,rect=False,batch=1,stream=True,verbose=False,save=False)
    for path,result in zip(paths,results):
        with Image.open(path) as im: w,h=im.size
        gt=[]
        for line in sorted(set((dataset/'labels'/split/(path.stem+'.txt')).read_text().splitlines())):
            _,cx,cy,bw,bh=map(float,line.split())
            gt.append(np.array([(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h]))
        pred=result.boxes.xyxy.cpu().numpy(); conf=result.boxes.conf.cpu().numpy()
        used=set()
        for box in pred[np.argsort(-conf)]:
            choices=[(iou(box,g),j) for j,g in enumerate(gt) if j not in used]
            if choices and max(choices)[0]>=0.5:
                used.add(max(choices)[1]); tp+=1
            else: fp+=1
        fn+=len(gt)-len(used)
        if not gt:
            negative_images+=1
            false_alarm_images+=bool(len(pred))
    return {'images':len(paths),'TP':tp,'FP':fp,'FN':fn,
        'precision':tp/max(tp+fp,1),'recall':tp/max(tp+fn,1),
        'negative_images':negative_images,'false_alarm_images':false_alarm_images,
        'negative_image_false_alarm_rate':false_alarm_images/max(negative_images,1),
        'confidence_threshold':0.25,'match_iou':0.5,'elapsed_seconds':time.time()-start,
        'note':'Mac evaluation; not iPhone latency or clinical validation'}


def main():
    p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('--size',type=int,default=480)
    p.add_argument('--split',choices=['val','test'],default='val');p.add_argument('--out',required=True)
    p.add_argument('--device',default='mps');a=p.parse_args()
    settings.update({'sync':False})
    dataset=ROOT/'public-data/blood-pilot-v2'
    m=YOLO(a.model,task='detect')
    standard=m.val(data=str(dataset/'data.yaml'),split=a.split,imgsz=a.size,device=a.device,
        batch=4,workers=0,rect=False,plots=False,verbose=False,project=str(ROOT/'evaluations'),
        name=Path(a.out).stem,exist_ok=False)
    report={'model':a.model,'size':a.size,'split':a.split,'rect':False,
        'mAP50':float(standard.box.map50),'mAP50_95':float(standard.box.map),
        'fixed_threshold':fixed_evaluation(m,dataset,a.split,a.size,a.device)}
    Path(a.out).write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
