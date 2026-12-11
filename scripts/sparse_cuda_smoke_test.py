#!/usr/bin/env python3
"""Exercise the Phase 1 spconv bridge on hydro1 with an explicit CUDA device."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", help="explicit CUDA device, for example cuda:0")
    args = parser.parse_args()
    if args.device is None:
        print("SKIP: CUDA was not requested")
        return 0

    try:
        import torch
    except ImportError:
        print("SKIP: PyTorch is unavailable")
        return 0
    try:
        device = torch.device(args.device)
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    if device.type != "cuda":
        parser.error("--device must specify a CUDA device")
    if not torch.cuda.is_available():
        print("SKIP: CUDA is unavailable")
        return 0

    import spconv.pytorch as spconv

    from yolo_pro3d.manifest import read_manifest
    from yolo_pro3d.pipeline import prepare_sample, read_dataset_config
    from yolo_pro3d.voxelization import collate_sparse, to_sparse_tensor

    root = Path(__file__).resolve().parents[1]
    samples = list(read_manifest(root / "tests/fixtures/construction/manifest.json"))
    config = read_dataset_config(root / "configs/dataset.yaml")
    prepared = [prepare_sample(sample, config) for sample in samples]
    batch = collate_sparse([sample.voxels for sample in prepared])
    tensor = to_sparse_tensor(batch, device=device)
    if tensor.indices.device != tensor.features.device or tensor.features.device.type != "cuda":
        raise RuntimeError("sparse indices and features must share the requested CUDA device")
    if tensor.indices.dtype != torch.int32 or not tensor.features.is_floating_point():
        raise RuntimeError("unexpected sparse tensor dtypes")
    tensor.features.requires_grad_(True)
    layer = spconv.SubMConv3d(len(batch.feature_names), 8, kernel_size=3, padding=1).to(device)
    output = layer(tensor)
    if not torch.isfinite(output.features).all():
        raise RuntimeError("sparse convolution produced nonfinite output")
    output.features.square().mean().backward()
    if tensor.features.grad is None or not torch.isfinite(tensor.features.grad).all():
        raise RuntimeError("nonfinite or missing sparse input gradients")
    if layer.weight.grad is None or not torch.isfinite(layer.weight.grad).all():
        raise RuntimeError("nonfinite or missing convolution gradients")
    torch.cuda.synchronize(device)
    if tuple(output.features.shape) != (len(batch.coordinates), 8):
        raise RuntimeError(f"unexpected sparse output shape: {tuple(output.features.shape)}")
    print(f"PASS: {batch.batch_size} samples, output {tuple(output.features.shape)} on "
          f"{tensor.features.device}, finite forward and backward gradients")
    return 0


if __name__ == "__main__":
    sys.exit(main())
