# PxD-TransJEPA v0.2.0 · Megabar Hydride Cross-Pressure & Supercell Zero-Shot OOD Benchmark + Hard-PAW VASP 6.3.2 Saddle & `CHGCAR` Verification

## 1. Objective

Upgrade `PxD-TransJEPA` to **`v0.2.0`** by proving **true Out-of-Distribution (OOD) Zero-Shot Search-Free Transition-Path Generalization** across unseen pressures, chemical compositions, and supercell defect environments on the **production frozen `PxD-World` (`PxD-SCF-Hyd81-SADL.pt`)** checkpoint on CUDA GPUs, followed by **ground-truth VASP 6.3.2 hard-PAW single-point DFT energy and full-grid 3D `CHGCAR` transition-state charge-redistribution ($\Delta\rho^\ddagger(\mathbf{r})$) verification**.

---

## 2. Verified `<HPC_HOST>` Cluster Coordinates & Strict Operational Rules

- **SSH Access**: `ssh <USER>@<HPC_HOST>` (or alias `ssh hpc-cluster`).
- **HARD RULE — NEVER RUN COMPUTE ON LOGIN NODES (`login01`/`login02`)**:
  - Only light file staging (`mkdir`, `scp`/`tar`), job submission (`jsub`), and short log/status checks (`jjobs`) may run on `login01`.
  - **ALL** GPU training/rollout/CI-NEB and **ALL** VASP `mpirun` single-point SCF runs **MUST** be submitted to compute nodes via `jsub` after sourcing:
    ```bash
    source /opt/jhinno/unischeduler/etc/profile.unischeduler
    ```
  - Note: Queue `gpu` currently has **`0 PEND`** (`jsub -q gpu -n 8 -gpgpu "1 gmem=20000" ...` or `-n 16`). Queue `normal` has thousands of pending jobs, so run both the GPU benchmark and the lightweight (8–16 MPI ranks, ~20–60s each) single-point VASP 6.3.2 DFT checks inside 1–2 `jsub -q gpu` compute-node batch scripts!
- **Remote Working Directory**:
  - Stage everything cleanly under `/path/to/hpc_home/running/PxD_TransJEPA_v020/` (sync both local `G:\antigravity\PxD Bridge\PxD-World\src` (`v0.3.0`) and local `g:\antigravity\NEB World Model` so the exact latest `pxd_world` and `pxd_trans_jepa` sources are used).
- **Verified GPU Python & Checkpoint Paths on `hpc-cluster`**:
  - Environment setup inside GPU batch script:
    ```bash
    source "$HOME/running/UniversalModel_al_eden_20261120/activate.sh"
    NATIVE="$HOME/running/pxd_v1check.6bgbpd5y/native"
    export PYTHONPATH="/path/to/hpc_home/running/PxD_TransJEPA_v020/PxD-TransJEPA/src:/path/to/hpc_home/running/PxD_TransJEPA_v020/PxD-World/src:/path/to/hpc_home/running/Gemini_xbridge/release_v211check/wheel_test:$NATIVE:$HOME/running/eqv3_nep_v1/src_repo/src:$HOME/running/eqv3_nep_v1/src_repo:/path/to/hpc_home/running/eden50_eq_20261122/tmd_eqv3_bridge/eden50_fullval:${PYTHONPATH:-}"
    PY="$HOME/running/eqv3_nep_v1/venv/bin/python"
    ```
  - Frozen `PxD-World` production checkpoint (`SHA-256 = a98074e952805be27508881b45f423751ecfef27e103699831dfddf9e0eb42f2`):
    `/path/to/hpc_home/running/PxD_EPC/runs/plan_b_scf_20261214/pxd_scf_sadl_fast/best_joint.pt`
  - Upstream EqV3 OMat-G backbone (`SHA-256 = 1c4b9139c1a14094ed724c3addd584ce07afaf0032e1ec77490d2c60ed8b8a2b`):
    `/path/to/hpc_home/running/eqv3_nep_v1/omat24_gradient.pt`
  - Eden readout YAML:
    `/path/to/hpc_home/running/PxD_EPC/repo_plan_b_scf_20261214/eden-readout.yaml`
  - Existing VASP 6.3.2 hard-PAW reference structures, `INCAR`, `KPOINTS`, and `POTCAR` (`H_h`, `S_h`, `Ca_sv`, `La`):
    `/path/to/hpc_home/running/PxD_EPC/hydride_vasp_v1/groups/{H3S_140GPa,H3S_175GPa,H3S_210GPa,CaH6_150GPa,CaH6_185GPa,CaH6_215GPa,LaH10_165GPa,LaH10_195GPa,LaH10_225GPa}/ref/`
  - VASP 6.3.2 environment inside compute-node job:
    ```bash
    source /etc/profile.d/modules.sh
    module load mkl mpi vasp.6.3.2_intel
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 I_MPI_PIN=0
    ```

---

## 3. Experimental Design: Strict Cross-Pressure & Cross-Supercell Zero-Shot OOD Split

### 3.1 Real Multi-Hundred-meV Megabar Proton-Vacancy Hopping Transitions
Construct a clean, reproducible suite of **single-H-vacancy nearest-neighbor proton hopping transitions** across the megabar hydride superconductors (using the exact lattice parameters from `hydride_vasp_v1/groups/*/ref/POSCAR`):
1. **$Im\bar{3}m\text{-}\mathrm{H_3S}$ H-Vacancy Proton Hop** (`140 GPa`, `175 GPa`, `210 GPa`; e.g., conventional 8-atom cell minus 1 H -> $\mathrm{S_2H_5}$ 7-atom cell or $2\times 1\times 1$ $\mathrm{S_4H_{11}}$ 15-atom cell, hopping an adjacent H atom across the $\mathrm{S-H-S}$ / cage bridge into the vacant H site; relax both reactant $\mathbf{R}_A$ and product $\mathbf{R}_B$ at fixed lattice on frozen `PxD-SCF-Hyd81-SADL.pt` to `fmax < 1e-3 eV/Å`).
2. **$Im\bar{3}m\text{-}\mathrm{CaH_6}$ Sodalite-Cage H-Vacancy Proton Hop** (`150 GPa`, `185 GPa`, `215 GPa`; 14-atom conventional cell minus 1 H -> $\mathrm{Ca_2H_{11}}$ 13-atom cell, hopping a nearest-neighbor cage-edge H atom into the H4-square/H6-hexagon vacancy; relax $\mathbf{R}_A, \mathbf{R}_B$ to `fmax < 1e-3 eV/Å`).
3. **$Fm\bar{3}m\text{-}\mathrm{LaH_{10}}$ Clathrate-Cage H-Vacancy Proton Hop** (`165 GPa`, `195 GPa`, `225 GPa`; 11-atom primitive cell minus 1 H -> $\mathrm{LaH_9}$ 10-atom cell, hopping an adjacent clathrate H atom into the vacancy; relax $\mathbf{R}_A, \mathbf{R}_B$ to `fmax < 1e-3 eV/Å`).

> **Preflight Check**: Verify via converged ASE `CI-NEB` on `PxD-SCF-Hyd81-SADL.pt` that every selected transition has two genuine local minima and a **nontrivial physical energy barrier (`>= 50 meV`, expected `100–1200 meV`)** where curved cage-bypass motion significantly lowers the barrier and/or perpendicular force residual relative to naive linear interpolation! (If a symmetric collinear bond hop has zero transverse curvature in a tiny cell, choose the non-collinear cage-edge / next-nearest-sublattice hop such as `H1 -> H2` in $\mathrm{CaH_6}$ sodalite cage, `H(4d)-H(16e)` clathrate hop in $\mathrm{LaH_{10}}$, and $2\times 1\times 1$ or non-collinear H-sublattice hop in $\mathrm{H_3S}$ where the MEP bends around the metal/sulfur core!).

### 3.2 Strict Train vs. Held-Out OOD Splits (ONE Single Shared `PxD-TransJEPA` Model!)
Train **ONE single universal `IsomorphicIntentOperator` checkpoint** (`PxD-TransJEPA-HydOOD-v0.2.0.pt`, FP32 matching `PxD-SCF-Hyd81-SADL.pt`) **exclusively** on the **6 Boundary-Pressure Unit-Cell Transitions**:
- **Training Split (`6` transitions — boundary pressures only)**:
  - `H3S_140GPa`, `H3S_210GPa`
  - `CaH6_150GPa`, `CaH6_215GPa`
  - `LaH10_165GPa`, `LaH10_225GPa`
  - Training uses Stage-1 `INTACT` asymmetric dual-call (on noisy/perturbed crossing trajectories generated without reference CI-NEB labels!) + Stage-2 zero-label `variational_mep_loss` (using only `(R_A, R_B)` endpoints of the 6 training transitions!).
  - *Model Architecture Note*: Ensure `IsomorphicIntentOperator` scales step proposals cleanly across heterogeneous hop chord lengths (`||R_B - R_A||`) and atom counts $N$ (e.g. relative/adaptive chord-aware step scaling if helpful, while preserving exact $O(3) \times S_N \times \mathbb{Z}^3$ equivariance and keeping all 20 existing `pytest` tests passing!).

- **Held-Out OOD Split 1 — Zero-Shot Unseen Intermediate Pressures (`3` transitions, 0 fine-tuning, 0 NEB steps)**:
  - **`H3S_175GPa`**
  - **`CaH6_185GPa`**
  - **`LaH10_195GPa`**

- **Held-Out OOD Split 2 — Zero-Shot Unseen Larger Supercells & Symmetry-Broken Strained/Defect Environments (`>= 3` transitions, 0 fine-tuning, 0 NEB steps)**:
  - Construct **`2x1x1` supercell** single-vacancy hops at the unseen intermediate pressures (**`H3S_175GPa_sc2x1x1`**, **`CaH6_185GPa_sc2x1x1`**, **`LaH10_195GPa_sc2x1x1`**) AND at least **one sheared/strained triclinic or divacancy environment** (e.g. `CaH6_185GPa_sheared` with 2% monoclinic/triclinic shear strain relaxed at endpoints), never seen during training!

### 3.3 Comprehensive Quantitative Baselines on All Held-Out OOD Transitions
For every held-out OOD transition (`Split 1` + `Split 2`), report in JSON & `README.md` (with 7 or 9 images, e.g. `steps=6` or `steps=8`):
1. **Linear Interpolation (`0` NEB steps)**
2. **IDPP Interpolation (`0` NEB steps)**
3. **Zero-Shot `PxD-TransJEPA` (`0` NEB steps)**
4. **Zero-Shot `PxD-TransJEPA` + 3-Step CI-NEB Polish**
5. **Converged Reference ASE `CI-NEB`** (`fmax = 5e-3 eV/Å` on FP32 GPU oracle)

Metrics per transition and split-averaged:
- Barrier height (`meV`), absolute barrier error vs converged `CI-NEB` (`meV`), predicted scalar-head barrier (`meV`),
- Saddle structure RMSD (`Å`),
- Max & RMS perpendicular MEP force (`eV/Å`),
- Total oracle force evaluations & CUDA wall-clock time (`ms`) + speedup factor (`×`),
- Committor $\hat{q}_+$ monotonicity and value at the energy-peak saddle $\hat{q}_+(\mathbf{R}^\ddagger)$,
- Polar effective rank `pol_erank` and multipole charge-transfer precursor norm $\|\Delta\mathbf{c}^*_t\|$.

---

## 4. Ground-Truth Hard-PAW VASP 6.3.2 Single-Point DFT & `CHGCAR` Saddle Verification

On the **3 Held-Out Intermediate-Pressure OOD Transitions** (`H3S_175GPa`, `CaH6_185GPa`, `LaH10_195GPa`):
1. Prepare single-point (`NSW = 0`, `IBRION = -1`, `ENCUT = 650`, `EDIFF = 1E-7`, `ISMEAR = 1`, `SIGMA = 0.20`, `PREC = Accurate`, `LCHARG = .TRUE.`, `LWAVE = .FALSE.`) VASP 6.3.2 directories using the exact hard-PAW `POTCAR` and `KPOINTS` from `hydride_vasp_v1/groups/<group>/ref/`.
2. Lock the FFT grid (`NGXF, NGYF, NGZF`) from $\mathbf{R}_A$ across all 4 frames of each material so real-space `CHGCAR` voxel grids match identically:
   - Frame 1: Reactant minimum $\mathbf{R}_A$
   - Frame 2: Naive Linear-Interpolation midpoint $\mathbf{R}^{\mathrm{mid}}_{\mathrm{linear}}$
   - Frame 3: **Zero-Shot `PxD-TransJEPA` predicted saddle $\mathbf{R}^\ddagger_{\mathrm{TransJEPA}}$** (0 NEB steps!)
   - Frame 4: Converged `PxD-SCF` `CI-NEB` saddle $\mathbf{R}^\ddagger_{\mathrm{CINEB}}$
   *(12 single-point small-cell VASP runs total — only ~5–10 minutes total on a 16-core compute node!)*
3. Extract from VASP `OUTCAR` (`free  energy   TOTEN` / `energy(sigma->0)`) and `CHGCAR` (using `pxd_epc.vasp_io` & `PxDWorldModel.predict_grid_density` + PAW SAD subtraction exactly as in `PxD-World`):
   - **True VASP DFT Barrier** $\Delta E_{\mathrm{VASP}}$ (`meV`) at $\mathbf{R}^{\mathrm{mid}}_{\mathrm{linear}}$ vs. $\mathbf{R}^\ddagger_{\mathrm{TransJEPA}}$ vs. $\mathbf{R}^\ddagger_{\mathrm{CINEB}}$ (showing how closely Zero-Shot `PxD-TransJEPA` matches the VASP DFT barrier without a single VASP-NEB calculation, and how much overestimated/unphysical linear interpolation is in real DFT!),
   - **VASP Forces at Predicted Saddle** (`||F_VASP(R‡)||` vs `||F_VASP(R_linear)||`),
   - **3D Transition-State Charge Redistribution Accuracy vs. VASP `CHGCAR`**:
     - Full-grid valence deformation density error $E_\rho(\mathbf{R}^\ddagger_{\mathrm{TransJEPA}})$ (`%` of $N_e$),
     - Paired saddle-minus-reactant 3D charge-redistribution error $E_{\Delta, N_e} = \frac{\int |\Delta\rho_{\mathrm{PxD}}^\ddagger(\mathbf{r}) - \Delta\rho_{\mathrm{VASP}}^\ddagger(\mathbf{r})|\,d\mathbf{r}}{N_e}$ (`%`) and $E_{\Delta, \mathrm{rel}}$ (`%`)!

---

## 5. Deliverables in Local Workspace (`g:\antigravity\NEB World Model`)

1. Download all verified benchmark JSONs, trained `PxD-TransJEPA` operator summary/provenance (keep `.pt` git-ignored or under a documented SHA-256 table if large, or commit small `< 1 MB` operator checkpoint under `checkpoints/` with `.gitignore` exception if `< 1 MB`), and VASP DFT audit summary back into `benchmarks/hyd81_ood_vasp/`:
   - `benchmarks/hyd81_ood_vasp/run_hyd81_ood_gpu_bench.py`
   - `benchmarks/hyd81_ood_vasp/run_vasp_saddle_audit.py`
   - `benchmarks/hyd81_ood_vasp/hyd81_ood_results.json`
   - `benchmarks/hyd81_ood_vasp/vasp_saddle_chgcar_audit.json`
2. Bump package version to `0.2.0` (`pyproject.toml`, `src/pxd_trans_jepa/__init__.py`), add local unit tests for any `v0.2.0` multi-system/adaptive-chord improvements, ensure `pytest -q` passes 100% locally (`0 skipped`), and update `README.md` with complete, transparent `v0.2.0` OOD & VASP Hard-PAW DFT tables and provenance notes.
3. Do NOT `git commit` or `git push` yet (leave git commit/push for supervisor audit).
