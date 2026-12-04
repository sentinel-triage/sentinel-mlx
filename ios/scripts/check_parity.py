"""Compare native Swift outputs with Python Core ML using identical source images."""
import argparse,json,sys
from pathlib import Path
import coremltools as ct
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'training/posture'))
from model import letterbox
p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--images',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--scope',default='20 deterministic blood-validation images');a=p.parse_args()
model=ct.models.MLModel(str(Path(__file__).resolve().parents[1]/'Models/Posture.mlpackage'),compute_units=ct.ComputeUnit.CPU_ONLY)
rows=[]
for row in json.loads(a.native.read_text()):
    with Image.open(a.images/row['image']) as im: source=im.convert('RGB')
    reference=model.predict({'image':letterbox(source)})['probabilities'].reshape(-1)
    native=np.array(row['posture'])
    rows.append({'image':row['image'],'max_probability_delta':float(np.abs(reference-native).max()),
                 'argmax_matches':bool(reference.argmax()==native.argmax()),'native_blood_boxes':len(row['blood'])})
report={'images':len(rows),'posture_argmax_agreement':sum(r['argmax_matches'] for r in rows)/len(rows),
    'max_probability_delta':max(r['max_probability_delta'] for r in rows),
    'scope':a.scope+' used as image-conversion smoke checks, not posture classification accuracy. Native triangle-filter resize approximates Pillow; decoder/quantization drift remains. Blood model executed but Python box parity not assessed by this script.',
    'rows':rows}
a.out.write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))
