# YOLO-Pro3D testing guide

Run commands from `~/YOLO-3DPro` on hydro1 after environment activation as described in the training guide. Output paths must be new for scripts that protect previous results.

```bash
python scripts/evaluate_perception.py --checkpoint results/core_recovery/run-fhEuSg/perception/checkpoint.pt --manifest tests/fixtures/perception_scenes/heldout.json --device cuda:0 --confidence-threshold .25 --output-report results/core_example_perception_test.json
python scripts/validate_alignment.py --output results/core_example_alignment_validation.json
python scripts/infer_progress.py --aligned-scene datasets/synthetic_buildings/core_recovery_fhEuSg/sample_00020 --checkpoint results/core_recovery/run-fhEuSg/progress-v2/best.pt --output results/core_example_progress_test.json
python scripts/evaluate_building_pilot.py --dataset datasets/synthetic_buildings/core_recovery_fhEuSg --split test --output results/core_example_sddpm.json
python scripts/compare_progress_branches.py --dataset datasets/synthetic_buildings/core_recovery_fhEuSg --checkpoint results/core_recovery/run-fhEuSg/progress-v2/best.pt --split test --output results/core_example_branches.json
python scripts/run_progress_pipeline.py --aligned-scene datasets/synthetic_buildings/core_recovery_fhEuSg/sample_00020 --checkpoint results/core_recovery/run-fhEuSg/progress-v2/best.pt --mode CONTROLLED_ORACLE --method confidence --allow-single-branch --output results/core_example_fusion.json
```

The alignment validation command deliberately exits nonzero because its broader mandatory gate is incomplete. The SD-DPM pilot explicitly assumes a visible growth frontier. Its bounds and conditional estimates do not establish physical material completion under arbitrary occlusion. `compare_progress_branches.py` reports common-input branch comparison rather than a trained fusion gate.

Run the staged inference entry point with controlled geometry and supplied correspondences.

```bash
python scripts/run_full_pipeline.py --manifest tests/fixtures/perception_scenes/heldout.json --perception-checkpoint results/core_recovery/run-fhEuSg/perception/checkpoint.pt --progress-checkpoint results/core_recovery/run-fhEuSg/progress-v2/best.pt --alignment-mode controlled --controlled-transform tests/fixtures/perception_scenes/controlled_transform.json --controlled-correspondences tests/fixtures/perception_scenes/controlled_correspondences.json --device cuda:0 --allow-single-branch --output-dir results/core_example_controlled
```

For autonomous inference replace the alignment and output arguments with `--alignment-mode autonomous --device cuda:0 --allow-single-branch --output-dir results/core_example_autonomous` and omit both controlled inputs. Controlled mode runs perception but uses separately exported oracle component geometry for alignment and progress. Autonomous mode consumes predicted objects, and unreliable poses remain unavailable downstream. Both modes preserve intermediate files under their output directories.

The registered Jupyter kernel is `yolo-pro3d`. See `jupyter_setup.md` for the authenticated SSH tunnel and login procedure. Templates include `00_environment.ipynb`, `04_sddpm_completion.ipynb`, `08_training_pilot.ipynb`, `09_branch_comparison.ipynb` and `10_core_recovery.ipynb`. The last displays an actual controlled building point cloud and recorded training history. The full requested notebook suite remains incomplete.
