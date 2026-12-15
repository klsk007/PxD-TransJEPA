#!/usr/bin/env bash
# Submit each phase via jsub -q gpu -R 'span[hosts=1]' -gpgpu '1 gmem=20000'.
# Request -n 16 for vasp (or -n 8 together with --ranks 8), -n 8 for density.
set -eo pipefail
[[ "$(hostname -s)" =~ ^node[0-9]+$ && -n "${JH_JOBID:-}" ]] || {
    echo "Run through jsub -q gpu on a compute node only." >&2
    exit 1
}
root=${HYD81_ROOT:-/path/to/hpc_home/running/PxD_TransJEPA_v020}
py="$HOME/running/eqv3_nep_v1/venv/bin/python"
case "$1" in
    vasp)
        source /etc/profile.d/modules.sh
        module load mkl mpi vasp.6.3.2_intel
        export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 I_MPI_PIN=0
        command -v mpirun
        command -v vasp_std
        ;;
    density)
        source "$HOME/running/UniversalModel_al_eden_20261120/activate.sh"
        native="$HOME/running/pxd_v1check.6bgbpd5y/native"
        eqv3="$HOME/running/eqv3_nep_v1/src_repo"
        bridge="$HOME/running/Gemini_xbridge/release_v211check/wheel_test"
        eden="$HOME/running/eden50_eq_20261122/tmd_eqv3_bridge/eden50_fullval"
        export PYTHONPATH="$root/PxD-TransJEPA/src:$root/PxD-World/src:$bridge:$native:$eqv3/src:$eqv3:$eden:${PYTHONPATH:-}"
        export OPENBLAS_NUM_THREADS=1
        ;;
    *) echo "Expected vasp or density" >&2; exit 2 ;;
esac
cd "$root/PxD-TransJEPA"
exec "$py" -u benchmarks/hyd81_ood_vasp/run_vasp_saddle_audit.py "$@"
