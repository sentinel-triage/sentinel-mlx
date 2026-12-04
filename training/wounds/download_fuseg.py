"""Fetch pinned FUSeg research training/validation files; preserve original splits."""
import argparse, concurrent.futures, hashlib, json, urllib.request, urllib.parse
from pathlib import Path
REVISION = '42a272dfe0679f20675e826385925cb7562934b6'
PREFIX = 'data/Foot Ulcer Segmentation Challenge/'

def main():
    p=argparse.ArgumentParser(); p.add_argument('--tree',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    tree=json.loads(a.tree.read_text()); assert tree['sha']==REVISION
    selected=[r for r in tree['tree'] if r['type']=='blob' and r['path'].startswith(PREFIX) and
              (r['path'][len(PREFIX):].startswith(('train/', 'validation/')) or r['path'].endswith('README.MD'))]
    a.out.mkdir(parents=True,exist_ok=True)
    def fetch(row):
        relative=row['path'][len(PREFIX):]; path=a.out/relative
        path.parent.mkdir(parents=True,exist_ok=True)
        url='https://raw.githubusercontent.com/uwm-bigdata/wound-segmentation/'+REVISION+'/'+urllib.parse.quote(row['path'])
        data=path.read_bytes() if path.exists() else urllib.request.urlopen(url,timeout=60).read()
        digest=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        if digest!=row['sha']: raise ValueError('Git blob checksum mismatch: '+relative)
        if not path.exists(): path.write_bytes(data)
        return {'path':relative,'sha256':hashlib.sha256(data).hexdigest(),'git_blob':digest}
    rows=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for i,row in enumerate(pool.map(fetch, selected)):
            rows.append(row)
            if i%100==0: print('verified',i+1,'/',len(selected),flush=True)
    (a.out/'provenance.json').write_text(json.dumps({'revision':REVISION,'source':'https://github.com/uwm-bigdata/wound-segmentation','purpose':'local open-challenge research pilot only','reuse_terms':'Public research challenge invitation in source README. No explicit commercial redistribution license established. No images redistributed by SENTINEL.','files':rows},indent=2))
    print('COMPLETE',len(rows),flush=True)
if __name__=='__main__': main()
