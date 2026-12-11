# Phase 8A baseline implementation status

Phase 8A remains incomplete. The three baselines do not yet satisfy the requested acceptance gates, and the existing procedural data does not establish real scan-to-BIM performance.

## B1 OBB, ICP and voxel coverage

`scripts/infer_b1_scene.py` runs a preliminary conventional registration and reference-frame voxel-coverage proxy on the existing aligned-scene interchange. It reports unknown components and retains the planned-volume denominator. Coverage is a surface proxy and has not been calibrated to material-volume completion. The controlled mode accepts the authorized stored pose. Autonomous mode estimates its own pose and suppresses the proxy when ICP does not converge. Geometric nearest-component assignment rejects ambiguous points. The input records its provenance because existing component observation clouds are oracle-assisted. Concatenating them does not establish an annotation-free acquisition protocol.

The preserved Phase 6 sample `sample_00006` ran on hydro1 in both modes. Its autonomous ICP did not converge within the default iteration limit, so it is not a valid autonomous result. B1 still needs the complete requested stress suite, a common manifest and evaluation interface, held-out accuracy and profiling, and interactive visualization. It is therefore preliminary.

## B2 GeoTransformer

The official source was cloned at commit `e7a135af4c318ff3b8d7f6c963df094d7e4ea540` into an isolated remote vendor directory. The source is MIT licensed. Building its native extension against the existing PyTorch 2.3.1 and CUDA setup initially failed because the server GCC 4.8.5 rejects `-std=c++17`. An isolated GCC 11 environment allowed the extension to build and import. The build log is `results/phase8a/geotransformer-build-gcc11.log`. After installing `einops`, IPython, and ipdb in the isolated baseline environment, the official geometric transformer module executed a small GPU forward pass. This tests one module, not the full registration pipeline. Official end-to-end model inference, checkpoint loading, workload adaptation, training, and evaluation remain unverified. B2 is not operational.

## B3 Point Transformer V3

The official repository was cloned at commit `4e277e6802eb3a6299fd71f707394d918b96f5fc` into an isolated remote vendor directory. The latest package specifies PyTorch 2.10 or later. Its top-level import succeeds on PyTorch 2.3.1, but importing its actual model fails because `torch.amp.autocast_mode.is_autocast_available` is unavailable. An earlier official revision, `13dfa65`, executes with the server's PyTorch, spconv, and isolated `addict`, `timm` and `torch-scatter` dependencies, using its supported non-FlashAttention mode. `yolo_pro3d/baselines/ptv3_pair.py` adds a preliminary shared-encoder component-pair regressor. `scripts/smoke_ptv3_pair.py` executed one optimizer step using an authorized training component and saved `results/phase8a/ptv3-smoke-20261126182121.pt`. The checkpoint loaded and produced a finite prediction for a held-out controlled component. This single-step scratch pilot is not a trained baseline. Full training and resume, separate evaluation, scene-level inputs, autonomous alignment, profiling and visualization remain incomplete. B3 is not operational.

## Environment and evidence

The new baseline virtual environments use the existing environment's packages without changing that environment. Remote source synchronization uses `scripts/remote_sync.sh`, which excludes the isolated environments, datasets, and results. Pilot outputs are under `results/phase8a/b1-pilot-20261126181818/` on hydro1. Those first pilot files predate the stricter convergence gate described above and must not be interpreted as successful autonomous predictions. The corrected gated output is under `results/phase8a/b1-gated-20261126181933/`. The local suite passed 113 tests with 8 CUDA skips, and the remote CUDA suite passed 113 tests. No publication-scale training was performed.
