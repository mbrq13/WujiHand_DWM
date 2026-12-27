"""MuJoCo offscreen rendering. Only the display attributes and lights change."""

from probe import *
from PIL import Image


def render_set(env, series, emit=None):
    m = env.model
    d = env.data
    tex = m.tex_data.reshape(-1, 3)
    tex[:] = np.where(tex[:, :1] < 130, [171, 186, 183], [200, 213, 208])
    m.mat_texrepeat[:] = [9, 9]
    m.vis.headlight.ambient[:] = 0.58
    m.vis.headlight.diffuse[:] = 0.36
    m.vis.headlight.specular[:] = 0.15
    m.vis.quality.shadowsize = 4096
    for i in range(m.ngeom):
        if m.geom_group[i] != 1:
            continue
        name = m.mesh(m.geom_dataid[i]).name
        rgb = (
            [0.95, 0.325, 0.065]
            if "tip" in name
            else [0.025, 0.337, 0.385]
            if name == "palm_link"
            else [0.15, 0.225, 0.28]
            if name.endswith(("link1", "link3"))
            else [0.93, 0.95, 0.97]
        )
        m.geom_rgba[i, :3] = rgb
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    opt.sitegroup[:] = 0
    with mj.Renderer(m, height=720, width=1050) as ren:
        for name, q, az, el, dist in series:
            d.qpos[:] = q
            mj.mj_forward(m, d)
            cam = mj.MjvCamera()
            cam.azimuth = az
            cam.elevation = el
            cam.distance = dist
            cam.lookat[:] = (d.xpos[env.palm_body] + d.site_xpos[env.tip_sites].mean(0)) / 2
            cam.lookat[2] = max(cam.lookat[2], 0.077)
            ren.update_scene(d, camera=cam, scene_option=opt)
            sc = ren.scene
            light = sc.lights[sc.nlight]
            light.type = mj.mjtLightType.mjLIGHT_DIRECTIONAL
            light.dir[:] = [-0.45, 0.32, -0.834]
            light.diffuse[:] = 0.28
            light.specular[:] = 0.08
            light.pos[:] = cam.lookat + [0.16, -0.11, 0.29]
            light.castshadow = True
            sc.nlight += 1
            sc.flags[mj.mjtRndFlag.mjRND_SHADOW] = 1
            frame = Image.fromarray(ren.render())
            if emit is None:
                frame.save(V / "build" / f"{name}.png")
            else:
                emit(name, frame)


if __name__ == "__main__":
    e = WujiEnv(fixed_config(cfg))
    x = np.load(base / "eval_cpu_best/fixed.npz")
    render_set(
        e,
        [(f"ppo{t}", x["qpos"][t - 1], 108, -26, 0.327) for t in [1, 250, 500, 750, 1000]]
        + [("top", x["qpos"][-1], 85, -63, 0.318)],
    )
    e = WujiEnv(EnvConfig(task="standing"))
    render_set(
        e,
        [("stance", read(P / "r10.json")["reset_qpos"], 115, -25, 0.325)]
        + [
            ("dmo" + i, q, 80, -26, 0.348)
            for i, q in read(P / "dmo.json")["poses"].items()
            if i != "1"
        ]
        + [("fall", read(P / "legacy.json")["q"][-1], 109, -25, 0.355)],
    )
