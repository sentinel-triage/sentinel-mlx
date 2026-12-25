"""Export FP16 and palette8 candidates; validation comparison is mandatory."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
import argparse
import json
from pathlib import Path
import torch
import coremltools as ct
from coremltools.optimize.coreml import OptimizationConfig, OpPalettizerConfig, palettize_weights, OpLinearQuantizerConfig, linear_quantize_weights
from coremltools.optimize.coreml import _quantization_passes
from model import PostureNet, CLASSES, IMAGE_SIZE


def main():
    p = argparse.ArgumentParser(); p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True); a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    net = PostureNet().eval()
    net.load_state_dict(torch.load(a.checkpoint, map_location='cpu', weights_only=True)['state_dict'])
    model = torch.nn.Sequential(net, torch.nn.Softmax(dim=1)).eval()
    example = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    traced = torch.jit.trace(model, example)
    exported = ct.convert(traced, convert_to='mlprogram',
        minimum_deployment_target=ct.target.iOS16,
        inputs=[ct.ImageType(name='image', shape=example.shape, scale=1/255, color_layout=ct.colorlayout.RGB)],
        outputs=[ct.TensorType(name='probabilities')], compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_ONLY)
    exported.short_description = 'Experimental POLAR crop posture classifier; not clinical triage.'
    exported.user_defined_metadata['classes'] = json.dumps(CLASSES)
    exported.user_defined_metadata['preprocessing'] = 'RGB person crop, aspect-preserving letterbox 160x160, pad 114; 1/255 and ImageNet normalization embedded.'
    exported.user_defined_metadata['limitations'] = 'Ground-truth crop pilot. No disaster, injury severity or iPhone performance validation.'
    exported.save(str(a.out/'posture-fp16.mlpackage'))
    for bits in [8, 4]:
        # coremltools 9.0 closes its shared k-means pool when a pass is collected but keeps the
        # closed handle, so the next palettization fails with "Pool not running".
        _quantization_passes.palettize_weights._compress_pool = None
        config = OptimizationConfig(global_config=OpPalettizerConfig(mode='kmeans', nbits=bits, weight_threshold=512, num_kmeans_workers=2))
        compact = palettize_weights(exported, config=config)
        compact.user_defined_metadata['weight_palette_bits'] = f'{bits}; float computation, not full integer arithmetic'
        compact.save(str(a.out/f'posture-w{bits}.mlpackage'))
    # FP16 arithmetic changed validation predictions: preserve an FP32 reference.
    fp32 = ct.convert(traced, convert_to='mlprogram', minimum_deployment_target=ct.target.iOS16,
        inputs=[ct.ImageType(name='image', shape=example.shape, scale=1/255, color_layout=ct.colorlayout.RGB)],
        outputs=[ct.TensorType(name='probabilities')], compute_precision=ct.precision.FLOAT32,
        compute_units=ct.ComputeUnit.CPU_ONLY)
    for key, value in exported.user_defined_metadata.items(): fp32.user_defined_metadata[key] = value
    fp32.save(str(a.out/'posture-fp32.mlpackage'))
    linear8 = linear_quantize_weights(fp32, config=OptimizationConfig(global_config=OpLinearQuantizerConfig(
        mode='linear_symmetric', dtype='int8', granularity='per_channel', weight_threshold=512)))
    linear8.user_defined_metadata['compression'] = 'per-channel symmetric int8 weights, FP32 computation'
    linear8.save(str(a.out/'posture-linear8-fp32.mlpackage'))
    print(json.dumps({p.name: sum(f.stat().st_size for f in p.rglob('*') if f.is_file()) for p in a.out.glob('*.mlpackage')}, indent=2))


if __name__ == '__main__': main()
