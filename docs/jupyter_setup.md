# hydro1 JupyterLab

The base Conda installation hosts JupyterLab. A separate virtual environment at `~/.local/share/yolo-pro3d-kernel` uses the existing `yolo-pro3d` packages through `--system-site-packages` and contains notebook-specific packages. The existing Conda environment was not modified. The isolated user kernel is `yolo-pro3d` and its display name is `Python (YOLO-Pro3D isolated kernel)`.

Start on hydro1 with `cd ~/YOLO-3DPro && scripts/jupyter/start_jupyter.sh`. On the local machine run `ssh -N -T -o ExitOnForwardFailure=yes -o ServerAliveInterval=60 -L 127.0.0.1:8888:127.0.0.1:8888 lan@203.249.90.3`. Open `http://127.0.0.1:8888/lab` locally. Authentication is enabled. Obtain the current login URL or token from the private server log at `~/.local/state/yolo-pro3d-jupyter/server.log` on hydro1. Do not paste it into shared files.

Use `scripts/jupyter/status_jupyter.sh` for status. `scripts/jupyter/stop_jupyter.sh` verifies the managed process identity before signaling it. Templates are under `notebooks/templates`. The first template is `00_environment.ipynb`, and `04_sddpm_completion.ipynb` is the primary available SD-DPM debugging template. The original remote HTML export is `~/YOLO-3DPro/notebooks/outputs/sddpm_debug.html`. New notebook runs write to unique subdirectories and preserve it. Routine rsync excludes remote `notebooks/working` and `notebooks/outputs`.

The environment, SD-DPM visualization, bounded training and branch-comparison templates were executed through the registered kernel. A CUDA tensor operation and Plotly HTML generation succeeded. An SSH tunnel reached the authenticated login page and the listener was verified on 127.0.0.1. Manual browser rendering and the remaining requested notebooks have not been verified.
