"""Verify committed training-data index integrity and internal split claims."""
import collections, gzip, hashlib, json, sys
from pathlib import Path

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def verify(root):
    recorded=json.loads((root/'SHA256.json').read_text())
    for name,expected in recorded.items():
        path=root/name
        if not path.is_file() or sha(path)!=expected:raise ValueError('Index hash mismatch: '+name)
    inventory=json.loads((root/'inventory.json').read_text())
    rows={}
    for name,summary in inventory['datasets'].items():
        with gzip.open(root/summary['metadata'],'rt') as stream:payload=json.load(stream)
        records=payload['records'];rows[name]=records
        counts=dict(collections.Counter(r['split'] for r in records))
        if len(records)!=summary['samples'] or counts!=summary['splits']:
            raise ValueError('Count mismatch: '+name)
        seen={}
        for row in records:
            key=row.get('crop_sha256',row['sha256'])
            if key in seen and seen[key]!=row['split']:raise ValueError('Split overlap: '+name)
            seen[key]=row['split']
    for split in ['val','test']:
        a=[r for r in rows['blood-pilot'] if r['split']==split]
        b=[r for r in rows['blood-expanded'] if r['split']==split]
        if a!=b:raise ValueError('Blood holdout changed: '+split)
    print('PASS: index checksums, counts, exact split overlap, unchanged blood holdouts')
if __name__=='__main__':verify(Path(sys.argv[1]))
