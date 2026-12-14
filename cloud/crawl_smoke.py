"""One ephemeral GPU test without mounts or deployed training jobs."""

import modal

from cloud.modal_app import image

app = modal.App("wuji-crawl-smoke")


@app.function(image=image, gpu="L4", timeout=240, retries=0)
def smoke():
    import torch
    import yaml

    from wuji_dwm.crawl_dwm import PRESET, run

    torch.set_num_threads(1)
    settings = yaml.safe_load(PRESET.read_text())
    assert settings["controls"] == 64 and settings["audit_horizon"] == 8
    result = run(settings, "cuda")
    assert len(result["updates"]) == 2
    return dict(result, gpu=torch.cuda.get_device_name())


@app.local_entrypoint()
def main():
    import json

    print(json.dumps(smoke.remote(), allow_nan=False))
