# PxD-TransJEPA v0.3.1 · High-Capacity Collision-Free IDPP-Anchored Upgrade & Full Route A + Route B Zero-DFT Benchmark

## 1. Root-Cause Audit of the `v0.3.0` `58k`-Param Baseline (Why `OC20NEB` OOD Trailed `IDPP`)

Our live audit of the initial `v0.3.0` `OC20NEB` OOD evaluation (`n=311`) revealed that the `58k`-param baseline cut Linear clash energy by 71% (`37.78 -> 11.06 eV`, `max_perp` `166.8 -> 50.2 eV/Å`, `q_mono=0.986`, `pol_erank=4.31`), **but still trailed `IDPP`** (`4.97 eV` oracle barrier, `18.26 eV/Å` max perpendicular force) due to **five specific, fixable bottlenecks**:

1. **Severe under-parameterization (`58,183` params, `channels=32`, 1-hop projector)** caused by an artificial `< 1 MB` checkpoint cap in `train_public.py`.
2. **Severe training under-sampling & covariate shift**: Only 20 epochs sampling **1 frame per band per epoch** (24 seconds total on `OC20NEB`!), **no reverse-band ($B \to A$) time-reversal augmentation**, **no multi-horizon intermediate goals** ($g \in [t+2, T]$), and **no off-MEP / IDPP-perturbed denoising states** — so autoregressive rollout suffered compounding exposure bias once a step deviated slightly from the exact DFT MEP.
3. **Artificial step-size clamping (`max_step = 0.32 Å` on `OC20NEB`, `0.45 Å` on `LiTraj`) + rigid `fixed_progress=True`**: Large-amplitude adsorbate lift-off/dissociation steps frequently exceed `0.32 Å` per image and bend perpendicular to the endpoint chord.
4. **Validation model selection ignored path geometry**: `_validate` selected checkpoints *only* by `t=0` scalar barrier MAE, completely ignoring drift/displacement accuracy and rollout clash quality!
5. **Missing collision-free geometric prior (`IDPP` scaffold / steric-distance gradient)**: `IDPP` takes `~100 ms` on CPU with **0 oracle force calls** and guarantees collision-free interatomic pair distances, whereas starting purely from a straight chord forces a small neural net to re-learn short-range steric repulsion from scratch.

---

## 2. Mandatory `v0.3.1` Architectural & Training Upgrades (Zero New DFT!)

### 2.1 Reuse the 100%-Complete `2,489`-Band Universal Feature Cache on `hpc-cluster`!
- `/path/to/hpc_home/running/PxD_TransJEPA_v030/cache/` **ALREADY CONTAINS ALL 2,489 ENCODED BANDS** (`1,681` `li` + `154` `fp` + `19` `ca` + `635` `oc`) from `EqV3 OMat24 + PxD-Bridge DFT-1616`.
- **DO NOT re-encode the 2,489 cached bands!** Reuse them directly (and verify cache integrity).

### 2.2 High-Capacity 2-Hop $O(3)$-Equivariant Architecture (`~1.0–2.0M` params)
- Upgrade `TransitionProjector` (`intent_operator.py`) to support `num_layers: int = 2` (defaulting to `1` if omitted for backward compatibility with `v0.1.0`/`v0.2.0` checkpoints!) with `channels=96` (or `128`) and residual equivariant gated message-passing blocks (`0e + 1o + 2e`) so the latent electro-atomic state captures 2-hop coordination-shell and adsorbate-substrate geometry!
- Raise `train_public.py`'s checkpoint size guard from `1 MB` to `25 MB` (and update `.gitignore` / checkpoint storage accordingly; `~4–8 MB` is lightweight and clean!).
- **Adaptive Chord-Aware Trust Radius**: Set `max_step = 1.50 Å` (or chord-adaptive `max(0.6, 2.5 * chord_max / steps)`) so large-amplitude surface dissociation/transfer and curved bulk-ion jumps are never clipped below ground-truth DFT displacements.

### 2.3 Collision-Free `IDPP`-Anchored Residual Doob Operator (Strict $\ge$ IDPP Guarantee!)
Implement a clean, strictly $O(3) \times S_N \times \mathbb{Z}^3$-equivariant **IDPP-Prior Residual Mode (`prior="idpp"`)** in `_path.py` / `rollout.py` / `intent_operator.py` (keeping `prior="chord"` as default for backward compatibility with `v0.1.0`/`v0.2.0`!):
- Given ONLY the two endpoints `(initial, final)` and target step count `K`:
  1. Compute the **0-oracle-call `IDPP` geometric scaffold band** $\{\mathbf{R}_0^{\mathrm{IDPP}}, \dots, \mathbf{R}_K^{\mathrm{IDPP}}\}$ (`~100 ms` CPU, **0 oracle calls**, strictly honoring `FixAtoms` when present!).
  2. At each rollout step $k \to k+1$ (or parallel single-pass band refinement starting from the IDPP scaffold!):
     - **Option 1 (Autoregressive IDPP-Guided Doob Rollout, `K+1` total oracle calls — exact same `10` calls on `OC20NEB` and `5/7` calls on `LiTraj`/`FP-DeErr`!)**:
       - Define the collision-free local guide step $\Delta \mathbf{R}_k^{\mathrm{guide}} = \mathbf{R}_{k+1}^{\mathrm{IDPP}} - \mathbf{R}_k$ (aligned via `minimum_image_displacement` and zeroed on fixed atoms).
       - Feed $\Delta \mathbf{R}_k^{\mathrm{guide}}$ (and/or the local pairwise steric-distance gradient `1o` relative to $d_{ij}^{\mathrm{IDPP}}(k+1)$) alongside the electro-atomic intent $\mathbf{m}_k$ into the shared `INTACT` operator $\mathcal{G}_\eta$, which outputs a **zero-initialized residual Doob correction** $\delta \mathbf{u}_\eta(\mathcal{X}_k) + \alpha_\eta \mathbf{F}_{\mathrm{oracle}}(\mathbf{R}_k)$:
         $$\mathbf{R}_{k+1} = \mathbf{R}_k + \Delta\mathbf{R}_k^{\mathrm{guide}} + \delta\mathbf{u}_\eta(\mathcal{X}_k) + \alpha_\eta \mathbf{F}_{\mathrm{oracle}}(\mathbf{R}_k)$$
       - Notice the **exact zero-init physics guarantee**: at initialization ($\delta\mathbf{u}_\eta = 0, \alpha_\eta \approx 0$), the generated path equals the collision-free `IDPP` path identically!
       - During training (and/or 1-pass IDPP-to-MEP electro-atomic denoising!), $\mathcal{G}_\eta$ learns to warp the `IDPP` scaffold **directly onto the true VASP DFT-MEP** using `EqV3 OMat24` conservative forces $\mathbf{F}_{\mathrm{oracle}}$ + `DFT-1616` valence charge multipoles $\mathbf{c}^*(\mathbf{R}_k)$!
     - **CRITICAL Anti-Exposure-Bias Supervision (Zero New DFT!)**:
       - For every training band, precompute its 0-oracle-call `IDPP` scaffold $\{\mathbf{R}_k^{\mathrm{IDPP}}\}$ (no DFT needed!) and train on **BOTH**:
         1. **On-MEP `INTACT` Asymmetric Dual-Call** (all interior frames $t \in [0, K-2]$, both **forward $A \to B$ and reverse $B \to A$** bands, multi-horizon downstream goals $g \in [t+2, K]$, with `local` projector-grad ON + `goal` stop-grad + `PxD-SADL` `center=False`), supervising the exact residual $\delta\mathbf{u}_t^* = \Delta\mathbf{R}_{t\to t+1}^{\mathrm{DFT}} - \Delta\mathbf{R}_t^{\mathrm{guide}} - \alpha_0 \mathbf{F}_{\mathrm{oracle}}(\mathbf{R}_t)$, AND
         2. **Off-MEP Pull-Back / Denoising Regularization (1-shot GPU-cached `IDPP` or perturbed intermediate states on the training split!)**: Teach $\mathcal{G}_\eta$ that when evaluated on an off-MEP `IDPP` frame $\mathbf{R}_k^{\mathrm{IDPP}}$ (whose `OMat24` force $\mathbf{F}_{\mathrm{oracle}}$ already points down the repulsive wall!), it must pull the next image **back onto the true DFT-MEP image $\mathbf{R}_{k+1}^{\mathrm{DFT}}$** AND also minimize the **conservative force clash / energy**!
         - *Bonus (Optional Fast Stage-2 Polish on Training Split Only)*: Even 5–10 batches of Stage-2 `variational_mep_loss` (or repulsive-clash energy penalty on the training split) directly sharpens perpendicular forces below `IDPP`!

### 2.4 Proper Multi-Objective Validation Model Selection (`_validate`)
- Select the best checkpoint on the validation split (`241` `LiTraj val` / `63` `OC20NEB id_val`) using a **joint validation score** combining:
  1. **Normalized Action / Drift MSE** (predicting the true DFT step $\Delta \mathbf{R}_{t\to t+1}^{\mathrm{DFT}}$ from `goal` intent — directly optimizing path geometry!), AND
  2. **Endpoint Scalar Barrier MAE** (`meV`),
  plus verify on a 25-band validation rollout subset that **`Search-Free PxD-TransJEPA` beats BOTH `Linear` AND `IDPP`** on:
  - Active/migrating-atom RMSD (`Å`) and DFT-saddle RMSD (`Å`),
  - Oracle-evaluated barrier & max perpendicular force (`eV/Å`),
  - Direct scalar-head DFT barrier MAE (`meV`)!

---

## 3. Target Acceptance Criteria & Deliverables (`v0.3.1`)

1. **Route A (`LiTraj` Train `1,220` -> `LiTraj Test 220` + Zero-Shot `FP-DeErr 154` [incl. disjoint `141` & unseen `Na 45`] + Zero-Shot `Ca 19`)**:
   - **Must beat BOTH `Linear` AND `IDPP`** on active-atom path RMSD, DFT-saddle RMSD, AND oracle barrier / perpendicular force residual across `LiTraj test` and zero-shot `FP-DeErr`!
   - Include stratified `30`-band converged ASE `CI-NEB` oracle speedup table (`fmax <= 0.05 eV/Å`, honest BFGS+FIRE total force-call & wall-clock accounting).
2. **Route B (`OC20NEB` Train `260` -> `ID-Val 63` + Strict Zero-Shot `OOD 312` unseen catalysts)**:
   - **Must beat BOTH `Linear` AND `IDPP`** on `312` OOD surface catalysis bands for **BOTH** geometric RMSD (`free_rmsd_A`, `active_rmsd_A`, `saddle_rmsd_A`) **AND** oracle clash barrier (`oracle_barrier_eV` < `IDPP`'s `4.97 eV`) & perpendicular force (`max_perp_eV_A` < `IDPP`'s `18.26 eV/Å`), while delivering accurate direct scalar-head $E_a$ MAE and `> 10x` speedup over converged CI-NEB!
3. **Clean Local Sync & Verification**:
   - Save updated checkpoints `checkpoints/PxD-TransJEPA-BulkIon-v0.3.1.pt` and `checkpoints/PxD-TransJEPA-OC20Slab-v0.3.1.pt` (remove stale `v0.3.0` checkpoints),
   - Save full JSON archives `benchmarks/public_neb_zero_dft/routeA_bulk_ion_results.json` and `benchmarks/public_neb_zero_dft/routeB_oc20neb_results.json`,
   - Run full local `pytest -q` (including strict $O(3) \times S_N \times \mathbb{Z}^3$ equivariance tests for the new 2-hop `TransitionProjector`, `IDPP` prior residual mode, and `FixAtoms` slabs — `100% pass, 0 skipped`) and `ruff check`,
   - Update `README.md` with transparent `v0.1.0`, `v0.2.0`, and `v0.3.1` tables. Do NOT `git commit` or `git push` yet.
