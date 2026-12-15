#!/bin/bash
set -eo pipefail
[[ $(hostname -s) == node* && -n ${JH_JOBID:-} ]] || exit 1
R=/path/to/hpc_home/running
source "$R/UniversalModel_al_eden_20261120/activate.sh"
cd "$R/PxD_TransJEPA_v031"
export PYTHONPATH="$PWD:$PWD/src:$PWD/PxD-World/src:$R/Gemini_xbridge/release_v211check/wheel_test:$R/pxd_v1check.6bgbpd5y/native:$R/eqv3_nep_v1/src_repo/src:$R/eqv3_nep_v1/src_repo:$R/eden50_eq_20261122/tmd_eqv3_bridge/eden50_fullval:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "Job $JH_JOBID $(hostname) $(date -Is)"
if [[ "$1" == campaign ]]; then
    route=$2
    [[ "$route" == A || "$route" == B ]] || exit 2
    run_stage() {
        "$R/eqv3_nep_v1/venv/bin/python" -u -m "benchmarks.public_neb_zero_dft.$1" "${@:2}"
    }
    run_stage idpp_cache features --route "$route"
    run_stage train_public "$route" --parallel-denoise "${@:3}"
    run_stage pipeline campaign --route "$route"
    exit 0
fi
exec "$R/eqv3_nep_v1/venv/bin/python" -u -m "benchmarks.public_neb_zero_dft.$1" "${@:2}"
