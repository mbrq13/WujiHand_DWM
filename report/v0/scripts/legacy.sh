#!/bin/bash
set -eu
cd "$(dirname "$0")/../../.."
p=report/v0/build/legacy
mkdir -p "$p/outputs"
git archive e687e3a src scripts/prepare_assets.py configs | tar x -C "$p"
test -e "$p/outputs/repositories" || ln -s "$PWD/outputs/repositories" "$p/outputs/repositories"
.venv/bin/python "$p/scripts/prepare_assets.py"
OMP_NUM_THREADS=1 PYTHONPATH="$p/src" .venv/bin/python - <<'PY'
import json,torch,numpy as np
from wuji_dwm.env import WujiEnv, EnvConfig
from wuji_dwm.cli import load_actor
from wuji_dwm.runner import evaluate
a,c=load_actor('outputs/runs/20261204T234155Z_bbaeeab5')
r=evaluate(a,c,seeds=(1000,))
print(r)
e=WujiEnv(EnvConfig(**c["env"]),seed=1000)
o,_=e.reset()
trace=[]
for _ in range(1000):
 o,_,_,f,t,_=e.step(a(torch.tensor(o)).detach().numpy())
 trace.append(e.data.qpos.copy().tolist())
 if f or t:break
print(len(trace))
json.dump(dict(evaluation=r,q=trace),open('report/v0/provenance/legacy.json','w'),indent=1)
PY
