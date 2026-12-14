"""Local entrypoints for training, validation, evaluation, and rendering."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .env import EnvConfig, WujiEnv
from .models import Actor
from .runner import evaluate, train


def load_actor(run_dir, checkpoint="checkpoint.pt"):
    run_dir = Path(run_dir)
    ck = torch.load(run_dir / checkpoint, map_location="cpu", weights_only=False, mmap=True)
    cfg = ck["config"]
    env = WujiEnv(EnvConfig(**cfg["env"]))
    actor = Actor(
        env.obs_dim,
        tuple(cfg.get("actor_hidden", [512, 256, 128])),
        elu=bool(env.cfg.crawl_phase),
        clip_limit=env.cfg.action_limit
        if cfg.get("ppo_action_distribution") == "clipped_normal"
        else 1.0,
        squash_limit=env.cfg.action_limit
        if cfg.get("ppo_action_distribution") == "tanh_normal"
        else None,
    )
    actor.load_state_dict(ck["actor"])
    actor.eval()
    return actor, cfg


def load_exported(path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    obs_dim = int(payload["config"].get("history", 8)) * 49
    actor = Actor(
        obs_dim,
        tuple(payload["actor_hidden"]),
        squash_limit=payload.get("squash_limit"),
        clip_limit=payload.get("clip_limit", 1.0),
        elu=payload.get("elu", False),
    )
    actor.load_state_dict(payload["actor"])
    actor.eval()
    return actor, payload["config"]


def play(actor, cfg):
    import time
    import mujoco.viewer

    env = WujiEnv(EnvConfig(**cfg["env"]))
    obs, _ = env.reset()
    keys = {"reset": False, "forward": env.command[0], "lateral": env.command[1]}

    def key(code):
        if code in (ord("R"), ord("r")):
            keys["reset"] = True
        elif code in (ord("I"), ord("i")):
            keys["forward"] += 0.01
        elif code in (ord("K"), ord("k")):
            keys["forward"] -= 0.01
        elif code in (ord("J"), ord("j")):
            keys["lateral"] += 0.01
        elif code in (ord("L"), ord("l")):
            keys["lateral"] -= 0.01

    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=key) as viewer:
        while viewer.is_running():
            started = time.monotonic()
            if keys["reset"]:
                obs, _ = env.reset()
                keys["reset"] = False
            command = [keys["forward"], keys["lateral"], 0]
            if not np.array_equal(env.command, command):
                env.set_command(command)
                obs = env.observation()
            with torch.no_grad():
                action = actor(torch.as_tensor(obs)[None]).squeeze(0).numpy()
            obs, _, _, done, trunc, _ = env.step(action)
            if done or trunc:
                obs, _ = env.reset()
            viewer.sync()
            time.sleep(max(0, env.cfg.control_dt - (time.monotonic() - started)))


def render_video(actor, cfg, output, frames=1000, stride=2, seed=1000):
    import mujoco

    env = WujiEnv(EnvConfig(**cfg["env"]), seed=seed)
    obs, _ = env.reset()
    renderer = mujoco.Renderer(env.model, height=480, width=640)
    images = []
    for frame in range(frames):
        with torch.no_grad():
            action = actor(torch.as_tensor(obs)[None]).squeeze(0).numpy()
        obs, _, _, done, trunc, _ = env.step(action)
        if frame % stride == 0:
            renderer.update_scene(env.data)
            images.append(renderer.render().copy())
        if done or trunc:
            break
    import imageio.v2 as imageio

    Path(output).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(output, images, fps=round(1 / (env.cfg.control_dt * stride)))
    renderer.close()


def main():
    from .campaign_cli import add_commands, run_command

    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    add_commands(sub.add_parser("campaign", help="operate the existing Modal H100 deployment"))
    t = sub.add_parser("train")
    t.add_argument("--config", default="smoke")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--resume")
    t.add_argument("--result-root")
    s = sub.add_parser("smoke")
    s.add_argument("--steps", type=int, default=20)
    b = sub.add_parser("benchmark")
    b.add_argument("--steps", type=int, default=1000)
    e = sub.add_parser("evaluate")
    e.add_argument("run_dir")
    e.add_argument("--seeds", nargs="+", type=int, default=[1000, 1001])
    e.add_argument("--varied", action="store_true", help="vary valid start joints, velocities and forward command")
    e.add_argument("--detailed", action="store_true", help="include per-geometry forces and slip")
    e.add_argument("--best", action="store_true")
    v = sub.add_parser("video")
    v.add_argument("run_dir")
    v.add_argument("--output", required=True)
    v.add_argument("--frames", type=int, default=1000)
    v.add_argument("--stride", type=int, default=2)
    v.add_argument("--best", action="store_true")
    x = sub.add_parser("export")
    x.add_argument("run_dir")
    x.add_argument("--output", required=True)
    play_parser = sub.add_parser("play")
    play_parser.add_argument("run_dir")
    for command in (e, v, x, play_parser):
        command.add_argument("--checkpoint", help="checkpoint filename inside run_dir")
        command.add_argument("--forward", action="store_true",
                             help="use the fixed 0.05 m/s, 20 s comparison protocol")
    d = sub.add_parser("diagnose")
    d.add_argument("run_dir")
    d.add_argument("--horizon", type=int, default=8)
    d.add_argument("--replay", action="store_true", help="compare one-step model errors with simple predictors by replay contact event")
    bv = sub.add_parser("build-validation")
    bv.add_argument("run_dir")
    bv.add_argument("--output", required=True)
    bv.add_argument("--episodes", type=int, default=24)
    bv.add_argument("--steps", type=int, default=64)
    bv.add_argument("--seed-start", type=int, default=9000)
    bv.add_argument("--vary-command", action="store_true")
    be = sub.add_parser("build-experience")
    be.add_argument("run_dir")
    be.add_argument("--output", required=True)
    be.add_argument("--episodes", type=int, default=96)
    be.add_argument("--steps", type=int, default=64)
    be.add_argument("--seed-start", type=int, default=100)
    be.add_argument("--vary-command", action="store_true")
    be.add_argument("--diverse", action="store_true")
    vm = sub.add_parser("validate-model")
    vm.add_argument("run_dir")
    vm.add_argument("--dataset", required=True)
    vm.add_argument("--max-windows", type=int, default=128)
    motor = sub.add_parser("collect-motor", help="collect complete controller-consistent trajectories")
    motor.add_argument("config")
    motor.add_argument("--output", required=True)
    motor.add_argument("--seed", type=int, default=42)
    verify = sub.add_parser("verify-experience")
    verify.add_argument("dataset")
    gradient = sub.add_parser("audit-action-gradients")
    gradient.add_argument("checkpoint")
    gradient.add_argument("dataset")
    gradient.add_argument("--output", required=True)
    gradient.add_argument("--samples-per-group", type=int, default=4)
    gradient.add_argument("--critic-checkpoint")
    offline = sub.add_parser("finetune-experience")
    offline.add_argument("checkpoint")
    offline.add_argument("dataset")
    offline.add_argument("--output", required=True)
    offline.add_argument("--updates", type=int, default=300)
    offline.add_argument("--horizon", type=int, default=4)
    a = p.parse_args()
    if a.command == "campaign":
        run_command(a)
    elif a.command == "train":
        train(a.config, a.seed, a.resume, a.result_root)
    elif a.command == "collect-motor":
        from .research import collect_motor, coverage, verify_restoration
        from .runner import load_config
        print(json.dumps(collect_motor(load_config(a.config), a.output, a.seed), indent=2))
        print(json.dumps(verify_restoration(a.output), indent=2))
        coverage(a.output)
    elif a.command == "verify-experience":
        from .experience import verify_experience
        from .research import verify_restoration
        print(json.dumps(dict(integrity=verify_experience(a.dataset),
                              restoration=verify_restoration(a.dataset)), indent=2))
    elif a.command == "audit-action-gradients":
        from .gradient_audit import audit
        audit(a.checkpoint, a.dataset, a.output, samples_per_group=a.samples_per_group,
              critic_checkpoint=a.critic_checkpoint)
        print(a.output)
    elif a.command == "finetune-experience":
        from .offline import finetune
        finetune(a.checkpoint, a.dataset, a.output, updates=a.updates, horizon=a.horizon)
        print(a.output)
    elif a.command == "smoke":
        env = WujiEnv()
        obs, state = env.reset()
        for _ in range(a.steps):
            obs, state, reward, done, trunc, info = env.step(np.random.uniform(-0.1, 0.1, 20))
            if not (np.isfinite(obs).all() and np.isfinite(state).all() and np.isfinite(reward)):
                raise FloatingPointError("non-finite physical simulation")
            if done or trunc:
                env.reset()
        print(
            json.dumps(
                dict(
                    obs_dim=len(obs),
                    state_dim=len(state),
                    reward=reward,
                    contacts=info["contacts"].tolist(),
                )
            )
        )
    elif a.command == "benchmark":
        import time

        env = WujiEnv()
        env.reset()
        t0 = time.perf_counter()
        for _ in range(a.steps):
            env.step(np.zeros(20))
        print(
            json.dumps(dict(steps=a.steps, steps_per_second=a.steps / (time.perf_counter() - t0)))
        )
    elif a.command in {"evaluate", "video", "export", "play"}:
        actor, cfg = load_actor(
            a.run_dir, a.checkpoint or (
                "best_checkpoint.pt" if getattr(a, "best", False) else "checkpoint.pt"
            )
        )
        if a.forward:
            cfg["env"].update(task="forward", command=[0.05, 0., 0.], episode_seconds=20.,
                              domain_randomization=False)
        if a.command == "evaluate":
            print(json.dumps(evaluate(actor, cfg, a.seeds, varied=a.varied, detailed=a.detailed), indent=2))
        elif a.command == "video":
            render_video(actor, cfg, a.output, a.frames, a.stride)
        elif a.command == "play":
            play(actor, cfg)
        else:
            Path(a.output).parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                dict(
                    actor=actor.state_dict(),
                    config=cfg["env"],
                    actor_hidden=cfg.get("actor_hidden", [512, 256, 128]),
                    squash_limit=actor.squash_limit,
                    clip_limit=actor.clip_limit,
                    elu=actor.elu,
                ),
                a.output,
            )
            print(a.output)
    elif a.command == "diagnose":
        from .diagnostics import diagnose, diagnose_replay

        result = diagnose_replay(a.run_dir) if a.replay else diagnose(a.run_dir, horizon=a.horizon)
        print(json.dumps(result, indent=2))
    elif a.command in {"build-validation", "build-experience"}:
        from .validation import build_validation

        print(json.dumps(build_validation(
            a.run_dir, a.output, a.episodes, a.steps, seed_start=a.seed_start,
            vary_command=a.vary_command,
            kind=("training_correlated_actions" if a.command == "build-experience"
                  else "held_out_correlated_actions"),
            diverse=(a.command == "build-experience" and a.diverse),
        ), indent=2))
    elif a.command == "validate-model":
        from .validation import validate_model

        print(json.dumps(validate_model(a.run_dir, a.dataset, max_windows=a.max_windows), indent=2))


if __name__ == "__main__":
    main()
