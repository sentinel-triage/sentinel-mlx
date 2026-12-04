"""Synthetic association overhead only; not camera/inference or field accuracy."""
import argparse,json,platform,sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from temporal_tracking import TemporalTracker

p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
report={'platform':platform.platform(),'python':platform.python_version(),
 'scope':'Synthetic ByteTrack + observed-duration update; excludes detection, camera, render, startup. Not field accuracy.',
 'frames_per_case':500,'warmup_frames':30,'cases':[]}
for count in [1,10,50]:
 tracker=TemporalTracker();timings=[];ids=None
 for frame in range(530):
  values=[]
  for i in range(count):
   x=(i%10)*100+np.sin(frame/20)*3;y=(i//10)*180
   values.append([x,y,x+40,y+100,.9,0])
  start=time.perf_counter();observations=tracker.update(values,frame/30);elapsed=(time.perf_counter()-start)*1000
  current=tuple(o.track_id for o in observations)
  if ids is None:ids=current
  assert current==ids and len(current)==count
  if frame>=30:timings.append(elapsed)
 report['cases'].append({'people':count,'p50_ms':float(np.percentile(timings,50)),
  'p99_ms':float(np.percentile(timings,99)),'max_ms':max(timings)})
Path(a.out).write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
