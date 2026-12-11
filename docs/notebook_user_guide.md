# Available notebooks

Templates are in `notebooks/templates` and run with the `yolo-pro3d` kernel. `00_environment.ipynb` checks the environment and executes a CUDA tensor operation. `04_sddpm_completion.ipynb` reads the preserved building dataset and writes an interactive Plotly HTML file into a unique remote output directory. `08_training_pilot.ipynb` runs a bounded two-step GPU training job using the preserved synthetic data and a new output directory. `09_branch_comparison.ipynb` compares the saved Phase 5 checkpoint and SD-DPM on the preserved controlled workload.

The templates do not overwrite the original checkpoint, dataset or visualization. Remote working notebooks and outputs are excluded from routine rsync. Executed outputs and their paths are listed in `phase6_5_completion_report.md`. Automated execution succeeded. Manual browser inspection remains unverified. The in-app browser rejected the local HTML file URL under its URL policy.
