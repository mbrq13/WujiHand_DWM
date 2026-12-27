#!/bin/bash
set -eu
cd "$(dirname "$0")/../../.."
p=report/v0/build/r10
mkdir -p "$p/outputs/stance_search"
git archive 0e5ef1e src scripts configs | tar x -C "$p"
test -e "$p/outputs/repositories" || ln -s "$PWD/outputs/repositories" "$p/outputs/repositories"
.venv/bin/python "$p/scripts/prepare_assets.py"
export PYTHONPATH="$p/src" OMP_NUM_THREADS=1
.venv/bin/python "$p/scripts/validate_nominal_stance.py"
.venv/bin/python - <<'PY'
from wuji_dwm.env import *
out=Path('report/v0/provenance')
r=json.loads((ROOT/'outputs/stance_search/nominal_validation.json').read_text())
e=WujiEnv(EnvConfig(task='standing'))
r['reset_qpos']=e.data.qpos.tolist()
c=[]
for i in range(1000):
 e.step(np.zeros(20));c.append(e._contact()[0])
r['endpoint_counts']=np.sum(c,axis=0).astype(int).tolist()
print(r['standing_20s'],r['endpoint_counts'])
(out/'r10.json').write_text(json.dumps(r,indent=2)+'\n')
PY
