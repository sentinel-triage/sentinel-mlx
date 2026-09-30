"""Export/evaluate chronic-wound research candidates; do not install them in the app."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
import coremltools as ct
from pilot import WoundNet, tensor, metrics

p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
model=WoundNet().eval(); model.load_state_dict(torch.load(a.run/'best.pt',map_location='cpu',weights_only=True)['state_dict'])
wrapped=nn.Sequential(model,nn.Sigmoid()).eval(); traced=torch.jit.trace(wrapped,torch.zeros(1,3,256,256))
rows=[r for r in json.loads((a.run/'manifest.json').read_text())['samples'] if r['split']=='validation']
y=torch.stack([tensor(a.data/r['label'],True) for r in rows]);reference=[]
with torch.no_grad():
    for row in rows: reference.append(wrapped(tensor(a.data/row['image'])[None]))
reference=torch.cat(reference); reports={}
for name,precision in [('fp32',ct.precision.FLOAT32),('fp16',ct.precision.FLOAT16)]:
    converted=ct.convert(traced,convert_to='mlprogram',minimum_deployment_target=ct.target.iOS16,
        inputs=[ct.ImageType(name='image',shape=(1,3,256,256),scale=1/255,color_layout=ct.colorlayout.RGB)],
        outputs=[ct.TensorType(name='wound_probability')],compute_precision=precision,compute_units=ct.ComputeUnit.CPU_ONLY)
    converted.short_description='FUSeg chronic foot-ulcer localization pilot; not acute trauma or scar detection.'
    converted.user_defined_metadata['preprocessing']='RGB resized directly to 256x256 bilinear; normalization embedded; threshold 0.5'
    converted.user_defined_metadata['scope']='Research only. Validation-selected model; no independent test or iPhone measurements.'
    path=a.out/f'wound-{name}.mlpackage';converted.save(str(path))
    predictions=[];times=[]
    for row in rows:
        with Image.open(a.data/row['image']) as im: image=im.convert('RGB').resize((256,256),Image.Resampling.BILINEAR)
        start=time.perf_counter();prediction=converted.predict({'image':image})['wound_probability'];times.append(time.perf_counter()-start)
        predictions.append(torch.from_numpy(prediction.copy()))
    probabilities=torch.cat(predictions)
    # metrics accepts logits; clamp before logit to handle rounded 0/1 outputs.
    result=metrics(torch.logit(probabilities.clamp(1e-6,1-1e-6)),y)
    result.update({'bytes':sum(p.stat().st_size for p in path.rglob('*') if p.is_file()),
        'max_probability_difference':float((probabilities-reference).abs().max()),
        'binary_pixel_agreement':float(((probabilities>=.5)==(reference>=.5)).float().mean()),
        'mac_coreml_prediction_ms_p50':float(np.percentile(times,50)*1000),
        'mac_coreml_prediction_ms_p99':float(np.percentile(times,99)*1000),
        'timing_scope':'Mac CPU predict only; no preprocessing, camera or iPhone timing'})
    reports[name]=result;print(name,json.dumps(result),flush=True)
(a.out/'validation.json').write_text(json.dumps(reports,indent=2))
