"""Prepare a reproducible research subset; source scene/patient IDs are unavailable."""
import argparse, collections, hashlib, io, json, math, random, zipfile
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np

SOURCE = 'https://huggingface.co/datasets/petre-bit/BloodshotNet-Dataset'
REVISION = '509fc2c32e3d36dd4c2d66c0719dfc28a1b9b819'
SHA256 = 'ca31b4c9eba745d6b319326a822a6e3ef876e12ca443351ce2d1a7a46987f279'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('archive'); p.add_argument('out')
    p.add_argument('--train',type=int,default=2048)
    p.add_argument('--val',type=int,default=400)
    p.add_argument('--test',type=int,default=400)
    a=p.parse_args(); out=Path(a.out).resolve(); out.mkdir(parents=True,exist_ok=False)
    archive=Path(a.archive)
    with archive.open('rb') as f:
        sha=hashlib.file_digest(f,'sha256').hexdigest()
    if sha != SHA256: raise ValueError('Archive SHA256 mismatch')
    seen_sha=set(); seen_visual=set(); removed=collections.Counter(); valid={s:[] for s in ('test','val','train')}
    all_counts=collections.Counter(); conversions=collections.Counter()
    with zipfile.ZipFile(archive) as z:
        names=set(z.namelist())
        for split in valid: # Hold-out takes precedence; exclude training duplicates.
            for name in sorted(n for n in names if n.startswith(f'images/{split}/') and n.lower().endswith(('.jpg','.jpeg','.png'))):
                all_counts[split]+=1
                label='labels/'+split+'/'+Path(name).stem+'.txt'
                if label not in names: removed['missing_label']+=1; continue
                raw=z.read(name); digest=hashlib.sha256(raw).hexdigest()
                try:
                    with Image.open(io.BytesIO(raw)) as im:
                        im.load()
                        if im.width < 16 or im.height < 16: raise ValueError('tiny')
                        # 256-bit average hash: catches some resized/reencoded duplicates,
                        # not a proof of scene/patient disjointness.
                        pixels=np.asarray(ImageOps.grayscale(im).resize((16,16)),dtype=np.float32)
                        visual=np.packbits(pixels>pixels.mean()).tobytes().hex()
                    lines=[]
                    for line in z.read(label).decode().splitlines():
                        values=line.split()
                        if not values or values[0]!='0': raise ValueError('invalid class')
                        if len(values)==5:
                            cx,cy,w,h=map(float,values[1:])
                        elif len(values)>=7 and len(values)%2==1:
                            points=list(map(float,values[1:]))
                            if not all(math.isfinite(v) and 0<=v<=1 for v in points): raise ValueError('invalid polygon')
                            xs,ys=points[::2],points[1::2]
                            x1,y1,x2,y2=min(xs),min(ys),max(xs),max(ys)
                            cx,cy,w,h=(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1
                            conversions['polygon_to_box']+=1
                        else: raise ValueError('invalid format')
                        if not all(math.isfinite(v) for v in (cx,cy,w,h)) or min(w,h)<=0: raise ValueError('invalid box')
                        x1,y1,x2,y2=cx-w/2,cy-h/2,cx+w/2,cy+h/2
                        if min(x1,y1)<-0.0001 or max(x2,y2)>1.0001: raise ValueError('out of bounds')
                        # Only clip decimal rounding at the image boundary.
                        x1,y1,x2,y2=max(0,x1),max(0,y1),min(1,x2),min(1,y2)
                        lines.append(f'0 {(x1+x2)/2:.8f} {(y1+y2)/2:.8f} {x2-x1:.8f} {y2-y1:.8f}')
                except Exception as e:
                    removed['invalid_image_or_label:'+str(e)[:80]]+=1; continue
                if digest in seen_sha or visual in seen_visual:
                    removed['duplicate_exact_or_average_hash']+=1; continue
                seen_sha.add(digest); seen_visual.add(visual)
                valid[split].append({'source_image':name,'source_label':label,'sha256':digest,
                                     'visual_hash':visual,'label_text':'\n'.join(lines),'positive':bool(lines)})
            print(split,'source',all_counts[split],'retained',len(valid[split]),flush=True)
        manifest=[]; stats={}
        for split,rows in valid.items():
            positives=[r for r in rows if r['positive']]; negatives=[r for r in rows if not r['positive']]
            rng=random.Random(42); rng.shuffle(positives); rng.shuffle(negatives)
            limit=min(getattr(a,split),len(rows)); npos=round(limit*len(positives)/len(rows))
            selected=positives[:npos]+negatives[:limit-npos]; rng.shuffle(selected)
            for folder in ('images','labels'): (out/folder/split).mkdir(parents=True,exist_ok=True)
            for row in selected:
                stem=Path(row['source_image']).stem
                (out/'images'/split/(stem+'.jpg')).write_bytes(z.read(row['source_image']))
                (out/'labels'/split/(stem+'.txt')).write_text(row['label_text']+'\n' if row['label_text'] else '')
                manifest.append({k:v for k,v in row.items() if k!='label_text'}|{'split':split})
            stats[split]={'images':len(selected),'positive':sum(r['positive'] for r in selected),
                          'negative':sum(not r['positive'] for r in selected),
                          'boxes':sum(len(r['label_text'].splitlines()) for r in selected)}
    (out/'data.yaml').write_text(json.dumps({'path':str(out),'train':'images/train','val':'images/val','test':'images/test','names':['blood']}))
    report={'source':SOURCE,'revision':REVISION,'declared_license':'CC BY 4.0','archive_sha256':sha,
            'source_counts':dict(all_counts),'conversions':dict(conversions),'excluded':dict(removed),'subset':stats,'seed':42,
            'limitations':['Source scene/patient IDs unavailable; scene independence NOT established.',
                          'Average-hash equality does not detect all near duplicates.',
                          'Research subset; not a military/clinical validation set.']}
    (out/'audit.json').write_text(json.dumps(report,indent=2))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__': main()
