"""Build the September training-data index from existing local research assets.

No source photographs, patient images, masks or model weights are copied.
Every selected local image is checked against the original manifest.
"""
import argparse, collections, gzip, hashlib, json
from pathlib import Path

SOURCES = {
 'blood-pilot': ('public-data/blood-pilot-v2', 'manifest.json'),
 'blood-expanded': ('public-data/blood-expanded-v3', 'manifest.json'),
 'posture-pilot': ('posture/polar-v1', 'manifest.json'),
 'wound-pilot': ('wounds/finetune-v1', 'manifest.json'),
}

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def build(work, out):
    out.mkdir(parents=True,exist_ok=False)
    summaries={}
    for name,(folder,filename) in SOURCES.items():
        root=work/folder; source=root/filename
        data=json.loads(source.read_text()); rows=data if isinstance(data,list) else data['samples']
        records=[]; hashes={}; count=collections.Counter()
        for row in rows:
            split=row['split']; count[split]+=1
            if name.startswith('blood'):
                image=root/row['source_image']; label=root/row['source_label']; expected=row['sha256']
                record=dict(row)
                record['yolo_boxes']=label.read_text().splitlines()
                record['label_sha256']=digest(label)
            elif name=='posture-pilot':
                image=root/row['crop']; expected=row['crop_sha256'];record=dict(row)
            else:
                image=work/'public-data/fuseg'/row['image']; expected=row['sha256'];record=dict(row)
                mask=work/'public-data/fuseg'/row['label']
                if digest(mask)!=row['mask_sha256']:raise ValueError(f'Mask mismatch: {mask}')
            if digest(image)!=expected:raise ValueError(f'Image mismatch: {image}')
            if expected in hashes and hashes[expected]!=split:raise ValueError(f'Cross-split duplicate: {name}')
            hashes[expected]=split; records.append(record)
        payload={'name':name,'source_manifest_sha256':digest(source),'records':records,
                 'contents':'Identifiers, splits, checksums and available box annotations; no image or mask pixels.'}
        raw=json.dumps(payload,ensure_ascii=False,sort_keys=True).encode()
        (out/(name+'.json.gz')).write_bytes(gzip.compress(raw,mtime=0))
        summaries[name]={'samples':len(rows),'splits':dict(count),'image_hashes_verified':True,
                         'cross_split_exact_image_overlap':False,'metadata':name+'.json.gz'}
    # Preserve the already-used holdouts across the blood expansion.
    old=json.loads((work/'public-data/blood-pilot-v2/manifest.json').read_text())
    new=json.loads((work/'public-data/blood-expanded-v3/manifest.json').read_text())
    for split in ['val','test']:
        if [r for r in old if r['split']==split] != [r for r in new if r['split']==split]:
            raise ValueError('Blood holdout changed: '+split)
    (out/'inventory.json').write_text(json.dumps({'datasets':summaries,'blood_holdouts_identical':True,
      'scope':'September 2026 research subsets, not the later SENTINEL-Bench dataset.',
      'limitations':'No patient/scene independence claim. Exact-hash checks do not exclude all near duplicates. No original images or masks included.'},indent=2))
    (out/'SHA256.json').write_text(json.dumps({p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file()},indent=2))
    print(json.dumps(summaries,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();build(a.work.resolve(),a.out.resolve())
