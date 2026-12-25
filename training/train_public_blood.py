"""Run the public-data research pilot; keep provenance and a real checkpoint."""
import os
from pathlib import Path
ROOT=Path(os.environ.get('SENTINEL_WORK_DIR', Path(__file__).resolve().parents[2])).resolve()
os.environ['YOLO_CONFIG_DIR']=str(ROOT/'ml-config')
os.environ['MPLCONFIGDIR']=str(ROOT/'matplotlib')
import argparse, json, time, hashlib, subprocess, sys
import torch
from ultralytics import YOLO, settings


def main():
    p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=15)
    p.add_argument('--imgsz',type=int,default=480); p.add_argument('--name',default='blood-nano480-v2')
    p.add_argument('--model',default=str(ROOT/'public-data/yolo26n.pt'))
    p.add_argument('--lr',type=float,default=0.001)
    p.add_argument('--freeze',type=int,default=10)
    p.add_argument('--warmup',type=float,default=3.0)
    p.add_argument('--data',default=str(ROOT/'public-data/blood-pilot-v2/data.yaml'))
    args=p.parse_args()
    settings.update({'sync':False})
    if not torch.backends.mps.is_available(): raise RuntimeError('MPS GPU unavailable; do not silently train on CPU')
    torch.set_num_threads(4)
    model=YOLO(args.model)
    start=time.time()
    def progress(trainer):
        print('SENTINEL_PROGRESS '+json.dumps({'epoch':trainer.epoch+1,'total':trainer.epochs,
            'elapsed_seconds':round(time.time()-start),'metrics':trainer.metrics}),flush=True)
    model.add_callback('on_fit_epoch_end',progress)
    model.train(data=args.data,imgsz=args.imgsz,epochs=args.epochs,batch=8,device='mps',
                workers=0,cache=False,warmup_epochs=args.warmup,warmup_bias_lr=0.0,seed=42,deterministic=True,optimizer='AdamW',lr0=args.lr,
                freeze=args.freeze,patience=6,amp=False,project=str(ROOT/'runs'),name=args.name,
                exist_ok=False,plots=False,save=True,save_period=5,
                hsv_h=0.0,hsv_s=0.0,hsv_v=0.2,flipud=0.0,degrees=0.0,
                mosaic=0.2,close_mosaic=3,mixup=0.0,cutmix=0.0)
    run=Path(model.trainer.save_dir)
    (run/'runtime.json').write_text(json.dumps({'elapsed_seconds':time.time()-start,
        'training_arguments':vars(args),'torch':torch.__version__,
        'checkpoint_sha256':hashlib.sha256((run/'weights/best.pt').read_bytes()).hexdigest(),
        'source_checkpoint_sha256':hashlib.sha256(Path(args.model).read_bytes()).hexdigest(),
        'scope':'visible blood research pilot; not wound-type or severity classification'},indent=2))
    with (run/'environment.txt').open('w') as out:
        subprocess.run([sys.executable,'-m','pip','freeze'],stdout=out,check=True)
    print('SENTINEL_COMPLETE '+str(run),flush=True)

if __name__=='__main__': main()
