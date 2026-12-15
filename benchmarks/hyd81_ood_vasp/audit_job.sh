#!/usr/bin/env bash
# Request 16 CPU slots on one host for independent VASP and GPU work.
# Example: audit_job.sh LaH10_195GPa -- staged H3S_175GPa_sc2x1x1
set -eo pipefail
[[ $(hostname -s) == node* && -n ${JH_JOBID:-} ]] || exit 1
cd "${HYD81_ROOT:-/path/to/hpc_home/running/PxD_TransJEPA_v020}/PxD-TransJEPA"
scripts=benchmarks/hyd81_ood_vasp
frames=(R_A R_linear_mid R_CINEB_saddle)
if [[ ${1:-} == --predicted ]]; then
    frames=(R_A R_linear_mid R_TransJEPA_saddle R_CINEB_saddle)
    shift
fi
cases=()
while [[ ${1:-} && $1 != -- ]]; do
    cases+=("$1")
    shift
done
[[ $1 == -- && $# -ge 2 && ${#cases[@]} -ge 1 ]] || exit 2
shift
bash "$scripts/gpu_job.sh" "$@" &
gpu=$!
rc=0
for case in "${cases[@]}"; do
    bash "$scripts/vasp_job.sh" vasp --cases "$case" --ranks 8 \
        --frames "${frames[@]}" || { rc=1; break; }
done
wait "$gpu" || rc=1
exit "$rc"
