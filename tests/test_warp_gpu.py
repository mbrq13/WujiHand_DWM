"""Explicit GPU integration gate; skipped when CUDA Warp is unavailable."""

import numpy as np
import pytest


@pytest.mark.gpu
def test_generated_scene_steps_in_cuda_warp():
    mujoco = pytest.importorskip("mujoco")
    mjwarp = pytest.importorskip("mujoco_warp")
    wp = pytest.importorskip("warp")
    wp.init()
    if not wp.get_cuda_devices():
        pytest.skip("compatible CUDA driver and device unavailable")
    wp.set_device("cuda")
    from wuji_dwm.env import MODEL

    model = mujoco.MjModel.from_xml_path(str(MODEL))
    data = mujoco.MjData(model)
    wm = mjwarp.put_model(model)
    wd = mjwarp.put_data(model, data, nworld=2, nconmax=256, njmax=1024)
    mjwarp.step(wm, wd)
    wp.synchronize_device()
    assert np.isfinite(wd.qpos.numpy()).all()
