# Troubleshooting

- Run `python3 scripts/download_dependencies.py` before `uv sync` because MJLab is a local editable source.
- Run `uv run python scripts/prepare_assets.py` before environment commands because generated MJCF and meshes live under ignored `outputs/`.
- In ROS-equipped shells, `pytest` can auto-load incompatible ROS plugins; use `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q`.
- For headless rendering use `MUJOCO_GL=egl`. EGL requires a working driver; use OSMesa if EGL is unavailable.
- The local NVIDIA driver reports CUDA 12.2, below the installed Warp CUDA requirement. CPU physical tests still run. GPU/MJLab validation requires a compatible cloud or local driver.
- Use `--config smoke` first. Large configs are unvalidated and may be slow on CPU.
