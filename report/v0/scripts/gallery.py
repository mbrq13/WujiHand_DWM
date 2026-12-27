"""Render the public PPO or DMO trajectory, preview and stance with the paper camera."""

import argparse
import shutil
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from render import render_set
from probe import WujiEnv, EnvConfig, fixed_config, cfg, P, V, read

dest = V.parents[1] / "docs/assets/overview"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, help="Optional archived fixed.npz to export poses from")
parser.add_argument("--dmo", action="store_true", help="Render the separate nominal DMO replay")
parser.add_argument(
    "--export-dmo", action="store_true", help="Recreate the DMO CSV from local weights"
)
args = parser.parse_args()
if args.export_dmo:
    from probe import failure

    failure(dest / "dmo-nominal-poses.csv")
if args.dmo and args.source:
    parser.error("--source is for PPO")
pose_file = dest / "ppo-crawl-2099-poses.csv"
trace = np.genfromtxt(dest / "ppo-crawl-2099-fixed.csv", delimiter=",", names=True)
if args.source:
    with np.load(args.source) as archive:
        np.testing.assert_allclose(archive["forward_m"], trace["forward_m"], atol=1e-8)
        np.savetxt(
            pose_file,
            np.column_stack((archive["time_s"], archive["qpos"]))[1::2],
            delimiter=",",
            header="time_s," + ",".join(f"qpos_{i}" for i in range(27)),
            fmt="%.17g",
            comments="",
        )
if args.dmo:
    pose_file = dest / "dmo-nominal-poses.csv"
    bad = np.cumsum(np.array(read(P / "dmo.json")["substeps"]) > 0)[1::2]
poses = np.loadtxt(pose_file, delimiter=",", skiprows=1)
assert poses.shape == (500, 28)
np.testing.assert_allclose(poses[:, 0], trace["time_s"][1::2], atol=1e-7)
build = V / "build"
build.mkdir(exist_ok=True)
render_set(
    WujiEnv(EnvConfig(task="standing")),
    [("stance", read(P / "r10.json")["reset_qpos"], 115, -25, 0.325)],
)
shutil.copyfile(build / "stance.png", dest / "stance-302r10-render.png")

font = ImageFont.truetype("DejaVuSans.ttf", 25)
bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 25)
stem = "dmo-nominal" if args.dmo else "ppo-crawl"
video = build / (stem + ".mp4")
command = [
    "ffmpeg",
    "-loglevel",
    "error",
    "-y",
    "-f",
    "rawvideo",
    "-pix_fmt",
    "rgb24",
    "-s",
    "1050x784",
    "-r",
    "25",
    "-i",
    "-",
    "-an",
    "-c:v",
    "libx264",
    "-crf",
    "17",
    "-pix_fmt",
    "yuv420p",
    "-movflags",
    "+faststart",
    str(video),
]
preview = []
with subprocess.Popen(command, stdin=subprocess.PIPE) as process:

    def write_frame(i, frame):
        im = Image.new("RGB", (1050, 784), "#f6faf9")
        im.paste(frame)
        draw = ImageDraw.Draw(im)
        draw.text(
            (25, 752), "DMO" if args.dmo else "PPO 2099", font=bold, fill="#006e73", anchor="lm"
        )
        draw.text((526, 752), f"{poses[i, 0]:05.2f} s", font=font, fill="#193948", anchor="mm")
        cm = trace["forward_m"][2 * i + 1] * 100
        label = f"Forbidden controls   {bad[i]}" if args.dmo else f"Forward   {cm:.1f} cm"
        draw.text(
            (1024, 752), label, font=font, fill="#903909" if args.dmo else "#193948", anchor="rm"
        )
        process.stdin.write(im.tobytes())
        if i < 150 and i % 2 == 0:
            preview.append(im.resize((750, 560), Image.Resampling.LANCZOS))
        if i % 50 == 0:
            print(i, "of 500", flush=True)

    env = WujiEnv(EnvConfig(task="standing") if args.dmo else fixed_config(cfg))
    view = (80, -26, 0.348) if args.dmo else (108, -26, 0.327)
    render_set(env, ((i, row[1:], *view) for i, row in enumerate(poses)), write_frame)
if process.returncode:
    raise RuntimeError("Video encoding failed")
shutil.copyfile(video, dest / ("dmo-nominal.mp4" if args.dmo else "ppo-crawl-2099.mp4"))
preview[0].save(
    dest / (stem + "-preview.webp"),
    save_all=True,
    append_images=preview[1:],
    duration=80,
    loop=0,
    quality=83,
    method=4,
)
