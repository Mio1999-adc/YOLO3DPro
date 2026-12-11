#!/usr/bin/env python3
"""Profile a synthetic uniformly distributed observation on an explicit CUDA device."""
import argparse
import json
import statistics
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def stats(values):
    import numpy as np
    return {"mean_ms": statistics.mean(values), "median_ms": statistics.median(values),
            "std_ms": statistics.pstdev(values), "p95_ms": float(np.percentile(values, 95)),
            "min_ms": min(values), "max_ms": max(values), "iterations": len(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/backbone.yaml"))
    parser.add_argument("--device", required=True)
    parser.add_argument("--point-count", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--voxel-size", type=float, default=0.1)
    parser.add_argument("--neck-mode", choices=("none", "fpn", "fpn_pan"), default="fpn_pan")
    parser.add_argument("--block-type", choices=("residual", "csp"), default="residual")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output directory already exists; choose a new path")
    args.output_dir.mkdir(parents=True)
    report = {"status": "failed", "config": vars(args).copy(), "errors": []}
    report["config"]["config"] = str(args.config)
    report["config"]["output_dir"] = str(args.output_dir)
    try:
        import numpy as np
        import torch
        import yaml
        from yolo_pro3d.voxelization import VoxelConfig, collate_sparse, voxelize
        from yolo_pro3d.models.sparse_backbone import YOLOPro3DFeatureExtractor
        if min(args.point_count, args.batch_size, args.iterations) < 1 or args.warmup < 0:
            raise ValueError("point count, batch size and iterations must be positive; warmup nonnegative")
        device = torch.device(args.device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("an available explicit CUDA device is required")
        torch.cuda.set_device(device)
        rng = np.random.default_rng(args.seed)
        start = time.perf_counter()
        samples = [voxelize(rng.uniform(0, 4, (args.point_count, 3)), VoxelConfig(size=args.voxel_size))
                   for _ in range(args.batch_size)]
        batch = collate_sparse(samples)
        prepare_ms = (time.perf_counter() - start) * 1000
        config = yaml.safe_load(args.config.read_text())
        config.update(neck_mode=args.neck_mode, block_type=args.block_type)
        model = YOLOPro3DFeatureExtractor(batch.feature_names, **config).to(device)
        model.eval()
        for _ in range(args.warmup):
            with torch.inference_mode():
                model(batch)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        times = []
        for _ in range(args.iterations):
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            with torch.inference_mode():
                output = model(batch)
            end_event.record()
            end_event.synchronize()
            times.append(start_event.elapsed_time(end_event))
        model.train()
        model.zero_grad(set_to_none=True)
        result = model(batch)
        loss = sum(x.tensor.features.square().mean() for x in (*result.backbone_features.values(), *result.neck_features.values()))
        torch.cuda.synchronize(device)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        loss.backward()
        end_event.record()
        end_event.synchronize()
        levels = {**output.backbone_features, **output.neck_features}
        report.update(status="passed", device=torch.cuda.get_device_name(device),
                      torch_version=torch.__version__, cuda_runtime=torch.version.cuda,
                      spatial_distribution="uniform XYZ in [0, 4) metres",
                      actual_points=args.point_count * args.batch_size,
                      input_voxels=len(batch.features), cpu_preparation_ms=prepare_ms,
                      forward=stats(times), backward_ms=start_event.elapsed_time(end_event),
                      samples_per_second=args.batch_size * 1000 / statistics.mean(times),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                      parameter_count=sum(p.numel() for p in model.parameters()),
                      trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                      parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
                      input_bytes=batch.coordinates.nbytes + batch.features.nbytes,
                      levels={name: {"active": len(level.tensor.features), "channels": level.channels,
                                     "shape": level.spatial_shape,
                                     "estimated_feature_bytes": level.tensor.features.numel() * level.tensor.features.element_size()}
                              for name, level in levels.items()},
                      warnings=["Model timing includes CPU-to-GPU input transfer and sparse input validation.",
                                "Per-module timing, optimizer and end-to-end iteration timing are not measured."])
        print(json.dumps(report, indent=2))
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        print(f"Profiling failed: {exc}", file=sys.stderr)
        traceback.print_exc()
    (args.output_dir / "profile_results.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
