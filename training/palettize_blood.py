"""Compare more aggressive weight-only compression; activation precision is unchanged."""
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
import argparse,json
from pathlib import Path
import coremltools as ct
from coremltools.optimize.coreml import OptimizationConfig, OpPalettizerConfig, palettize_weights

def main():
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('out');p.add_argument('--bits',type=int,choices=[4,6],required=True)
    a=p.parse_args();out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise ValueError('Destination exists')
    model=ct.models.MLModel(a.source,skip_model_load=True)
    config=OptimizationConfig(global_config=OpPalettizerConfig(mode='kmeans',nbits=a.bits,weight_threshold=512,num_kmeans_workers=2))
    compact=palettize_weights(model,config=config)
    compact.user_defined_metadata['sentinel_weight_palette_bits']=str(a.bits)
    compact.save(str(out))
    print(json.dumps({'path':str(out),'bits':a.bits,'bytes':sum(p.stat().st_size for p in out.rglob('*') if p.is_file()),'status':'unvalidated candidate'}))

if __name__=='__main__':
    main()
