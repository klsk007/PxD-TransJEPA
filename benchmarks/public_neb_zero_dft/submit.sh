#!/bin/bash
# Submit one unsharded worker, or a set of disjoint workers, as a single group.
set -eo pipefail
source /opt/jhinno/unischeduler/etc/profile.unischeduler
cd /path/to/hpc_home/running/PxD_TransJEPA_v031
mkdir -p logs
tag=$1
workers=$2
shift 2
[[ $tag =~ ^[[:alnum:]]{1,6}$ && $workers =~ ^[1-4]$ ]] || exit 2
case "$1" in
    campaign) [[ "$2" =~ ^[AB]$ && $workers == 1 ]] || exit 2 ;;
    idpp_cache) [[ "$2" == features && $workers -ge 2 ]] || exit 2 ;;
    train_public|report) [[ $workers == 1 ]] || exit 2 ;;
    pipeline|run_routeA_bulk_ion|run_routeB_oc20neb_slab)
        [[ "$2" =~ ^(train|validate|gate|eval|campaign)$ ]] || exit 2 ;;
    *) exit 2 ;;
esac
exec 9>logs/submit.lock
flock -x 9
jobs=$(jjobs -w)
# Include the still-running v0.3.0 NEB campaign and pending submissions.
busy=$(awk '$4 == "gpu" && tolower($7) ~ /^neb/ {n++} END {print n+0}' <<<"$jobs")
if ((busy + workers > 4)); then
    echo "NEB job cap: $busy existing, $workers requested" >&2
    exit 75
fi
for ((i=0;i<workers;i++)); do
    shard=()
    if ((workers > 1)); then shard=(--shard "$i" --shards "$workers"); fi
    name="neb31${tag}${i}"
    jsub -q gpu -gpgpu "1 gmem=45000" -n 4 -R "span[hosts=1]" \
        -J "$name" -o "logs/$name.%J.out" -e "logs/$name.%J.err" \
        bash benchmarks/public_neb_zero_dft/gpu_job.sh "$@" "${shard[@]}"
done
