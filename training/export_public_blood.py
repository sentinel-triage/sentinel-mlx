"""Export one chosen checkpoint into isolated Core ML FP16/INT8 candidates."""
import os
from pathlib import Path
ROOT=Path(os.environ.get('SENTINEL_WORK_DIR', Path(__file__).resolve().parents[2])).resolve()
os.environ['YOLO_CONFIG_DIR']=str(ROOT/'ml-config')
os.environ['MPLCONFIGDIR']=str(ROOT/'matplotlib')
import argparse, hashlib, json, shutil
import torch
from ultralytics import YOLO, settings


def main():
    p=argparse.ArgumentParser();p.add_argument('checkpoint');p.add_argument('--size',type=int,default=640)
    p.add_argument('--out',required=True);a=p.parse_args()
    torch.set_num_threads(2);settings.update({'sync':False})
    source=Path(a.checkpoint).resolve();root=Path(a.out).resolve();root.mkdir(parents=True,exist_ok=False)
    records=[]
    for bits in (16,8):
        folder=root/f'fp{bits}' if bits==16 else root/'int8'
        folder.mkdir();checkpoint=folder/'sentinel-blood.pt';shutil.copy2(source,checkpoint)
        model=YOLO(str(checkpoint))
        artifact=Path(model.export(format='coreml',imgsz=a.size,quantize=bits,nms=None,device='cpu'))
        record={'bits':bits,'artifact':str(artifact),'bytes':sum(p.stat().st_size for p in artifact.rglob('*') if p.is_file()),
                'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'size':a.size,
                'needs_device_validation':True}
        records.append(record);print(json.dumps(record),flush=True)
    (root/'exports.json').write_text(json.dumps(records,indent=2))

if __name__=='__main__': main()
