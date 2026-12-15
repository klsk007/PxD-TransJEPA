#!/bin/bash
set -eo pipefail
[[ $(hostname -s) == node* && -n ${JH_JOBID:-} ]] || exit 1
hostname
env | grep -E '^(J|LSB_|JOB_).*JOBID=|^JOB_ID=' || true
source "$HOME/running/UniversalModel_al_eden_20261120/activate.sh"
cd "${HYD81_ROOT:-/path/to/hpc_home/running/PxD_TransJEPA_v020}/PxD-TransJEPA"
NATIVE="$HOME/running/pxd_v1check.6bgbpd5y/native"
export PYTHONPATH="$PWD:$PWD/src:$PWD/../PxD-World/src:$HOME/running/Gemini_xbridge/release_v211check/wheel_test:$NATIVE:$HOME/running/eqv3_nep_v1/src_repo/src:$HOME/running/eqv3_nep_v1/src_repo:$HOME/running/eden50_eq_20261122/tmd_eqv3_bridge/eden50_fullval:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="$HOME/running/eqv3_nep_v1/venv/bin/python"
exec "$PY" -u -m benchmarks.hyd81_ood_vasp.run_hyd81_ood_gpu_bench "$@"
