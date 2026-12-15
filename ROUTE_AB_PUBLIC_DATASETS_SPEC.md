# PxD-TransJEPA v0.3.0 · Zero-New-DFT Universal Periodic Bulk & Surface Transition-Path Benchmark (Route A: `LiTraj` + `FP-DeErr` + `Ca` Cathodes; Route B: `OC20NEB`)

## 1. Core Mandate (**ZERO New DFT Calculations!**)

Implement and run **both Route A and Route B** in `PxD-TransJEPA` (`v0.3.0`), using **100% precomputed, verified public VASP DFT-NEB datasets** already staged on `<HPC_HOST>` at `/path/to/hpc_home/running/PxD_TransJEPA_datasets/` and using the **frozen universal `PxD-World` (`EqV3 OMat24` + `PxD-Bridge DFT-1616`)** electro-atomic oracle on CUDA GPUs (`jsub -q gpu`).

- **STRICT ZERO-DFT RULE**: Do **NOT** launch `vasp_std` or any electronic-structure DFT executable anywhere! Every ground-truth trajectory geometry, DFT energy $E_{\mathrm{DFT}}$, and atomic DFT force $\mathbf{F}_{\mathrm{DFT}}$ comes exclusively from the pre-audited public archives via `/path/to/hpc_home/running/PxD_TransJEPA_datasets/read_bands.py`.
- **STRICT CLUSTER RULE**: Never run GPU inference/training on `login01`/`login02`; submit all GPU jobs via `jsub -q gpu` after `source /opt/jhinno/unischeduler/etc/profile.unischeduler`.

---

## 2. Pre-Staged Zero-DFT Assets on `<HPC_HOST>`

1. **Pre-Audited Datasets & Unified Reader (`/path/to/hpc_home/running/PxD_TransJEPA_datasets/`)**:
   - `nebDFT2k.zip` (`LiTraj`: **1,681** VASP PBE periodic bulk Li-ion CI-NEB bands, `9,261` frames, official `1,220 train / 241 val / 220 test` split across 867 MP host crystals, full `E, F, stress`).
   - `other/deposit.gz` (`FP-DeErr`: **154** VASP PBE/+U 7-image periodic bulk Li/Na migration bands across 106 ICSD crystals, `1,078` frames, 100% internal saddle peaks; `overlap.json` identifies the 13 formula-overlap candidates so both all-154 and disjoint-141 zero-shot external scores are reported!).
   - `ca_outcars_cache.tgz` (**19** strictly converged VASP PBE multivalent $\mathrm{Ca^{2+}}$ spinel/cathode 7-image NEB pathways from `sai-mat-group/high-throughput-ca-cathodes`, pre-downloaded `00..06` `OUTCAR.bz2` files + `audit_ca.py` / `audit_ca_forces.py`).
   - `oc20neb_dft_trajectories_04_23_24.tar.gz` + `oc_manifest.csv` (`OC20NEB / CatTSunami`: **932** VASP RPBE periodic catalytic slab pathways, cleaned via `oc_manifest.csv` into **635 `matched_ts` internal-barrier pathways** [323 ID + 312 OOD] + 291 barrierless pathways, quarantining the 1 corrupted zero-energy file `dissociation_ood_208_9669_23_111-0_neb1.0.traj`).
   - `read_bands.py` + `audit_bulk.py`: pre-verified streaming adapters yielding `(path_id, split, geometry, energy_eV, force_eVA, energy_mask, free_mask, force_mask)`.

2. **Frozen Universal Periodic-Table `PxD-World` Oracle on `hpc-cluster`**:
   - Base EquiformerV3 OMat24 checkpoint (`464 MB`, trained on >100M VASP PBE/+U frames across 89 elements):
     `/path/to/hpc_home/running/eqv3_nep_v1/omat24_gradient.pt`
   - Universal periodic-table `PxD-Bridge` (`DFT-1616` valence deformation density multipoles across 1,616 diverse crystals):
     `/path/to/hpc_home/running/Gemini_xbridge/runs/flow_gemini_dft1616_k2_heun/best.pt`
   - Eden readout YAML:
     `/path/to/hpc_home/running/PxD_EPC/repo_plan_b_scf_20261214/eden-readout.yaml`
   - Add a clean helper constructor `FrozenPxDOracle.universal_bridge(eqv3_checkpoint, pxd_bridge_checkpoint, eden_yaml_path, device=..., dtype=torch.float32)` in `src/pxd_trans_jepa/oracle.py` that instantiates `PxDEPCModel` with `backbone_type="eqv3", decoder_type="edengnn"`, calls `model.load_pxd_bridge_checkpoint(pxd_bridge_checkpoint)`, and wraps it in `FrozenPxDOracle`!
     - Because `PxDEPCModel` preserves exact step-0 warm-start identity, `out["energy"]` and `out["forces"]` match **universal `EqV3 OMat24`** across all 89 elements while `out["coeff"]`, `out["h_1"]`, `out["flow_info"]["s_1"]`, `out["charges"]`, `out["dipoles_cart"]`, `out["phi"]`, `out["field_cart"]` provide **universal `DFT-1616` electronic deformation multipoles** on every bulk ion conductor and catalytic slab!

---

## 3. Architectural Upgrades in `pxd_trans_jepa` (`v0.3.0`)

Keep 100% backward compatibility with all existing `v0.1.0` and `v0.2.0` APIs and tests while adding three clean capabilities:

1. **First-Class `FixAtoms` / `free_mask` Support for Slabs & Constrained Periodic Cells (`alignment.py`, `intent_operator.py`, `_path.py`, `rollout.py`, `trainer.py`)**:
   - In periodic slabs (`OC20NEB`), bottom substrate layers carry ASE `FixAtoms` constraints (`free_mask[I] == False`), which breaks global translational invariance (the frozen substrate *is* the reference frame!).
   - When `free_mask` has any fixed atoms (`not free_mask.all()`):
     - Fixed atoms remain neighbor-context nodes in `FrozenPxDOracle` and `TransitionProjector` $P_\phi$,
     - **Do NOT subtract global COM acoustic translation** across all atoms (instead enforce exact zero displacement/drift/noise `disp[~free_mask] = 0` on constrained atoms, while using standard mass-weighted `remove_acoustic_translation` whenever all atoms are free!).
     - `align_states` keeps fixed-substrate atoms mapped `I -> I` (verifying fixed coordinates match within tolerance) and runs Hungarian/Sinkhorn matching only across free atoms of each species!
     - `rollout_transition_path` and `compare_with_ase_neb` support ASE `FixAtoms` cleanly (preserving `FixAtoms` on output frames and computing perpendicular NEB forces on free atoms).

2. **Precomputed DFT Label Supervision & Fast Batched/Cached Feature Training (`datasets.py` + `trainer.py`)**:
   - Add `src/pxd_trans_jepa/datasets.py` packaging clean, dependency-light loaders for `LiTraj`, `FP-DeErr`, `CaCathodes`, and `OC20NEB` (wrapping the audited logic from `read_bands.py` / `audit_ca.py`), strictly stripping `atoms.calc = None` from geometry inputs so DFT energies/forces can **never** leak into `FrozenPxDOracle` or `IsomorphicIntentOperator` inputs!
   - Support optional `dft_energies: Tensor | None` (and `energy_mask: Tensor | None`) in `TransJEPATrainer.stage1_loss(...)`:
     - When true DFT energies along the band are available (`mask_E`), supervise `distant.barrier` directly against the **true forward DFT barrier-to-go** $\Delta E^\ddagger_{\mathrm{DFT}}(t \to g) = \max_{u \in [t, g]} E_{\mathrm{DFT}, u} - E_{\mathrm{DFT}, t}$ (fixing `LiTraj`'s `em_dft = max - min` pitfall by computing directional forward barrier `max(E) - E[0]`, backward barrier `max(E) - E[-1]`, and flagging endpoint-peak monotonic bands separately!).
   - **Pre-encode & Disk/Memory-Cache Frozen `ElectroAtomicState` Tensors** on GPU so training epochs over thousands of frames run in seconds/minutes on a single L40 GPU!

3. **Zero-New-DFT Evaluation Metrics (`metrics_public.py`)**:
   Since no new DFT is run on newly generated geometries, clearly separate and report **both** (1) **Zero-Oracle-Rollout / Direct Geometric & DFT-Label Metrics against Ground-Truth DFT-NEB Bands** and (2) **Frozen-Universal-Oracle Physics Metrics**:
   - **Against Ground-Truth DFT-NEB Band Geometries & DFT Barriers (0 DFT calls, comparing `Search-Free PxD-TransJEPA` vs. `MIC Linear Interpolation` vs. `IDPP Interpolation`)**:
     - All-free-atom path RMSD (`Å`), **Active/Migrating-Atom path RMSD (`Å`, mean & P90)**, and **DFT Saddle-Image (`k*`) Geometry RMSD (`Å`)** (comparing generated image `k` against true DFT-NEB image `k`!),
     - **Direct Scalar-Head Predicted Barrier MAE (`meV`)** vs. true DFT forward barrier $B_{\to}^{\mathrm{DFT}} = \max_k E_{\mathrm{DFT}, k} - E_{\mathrm{DFT}, 0}$ (on internal-peak pathways, plus overall),
     - Frozen-Oracle-Evaluated Barrier on Generated Path vs. Frozen-Oracle-Evaluated Barrier on True DFT Path (`meV`) + Max Perpendicular Oracle Force (`eV/Å`),
     - Inference wall-clock time (`ms/band`) and oracle force evaluations per band (comparing Search-Free 1-pass rollout vs. IDPP + ASE CI-NEB on the universal oracle).

---

## 4. Concrete Route A & Route B Experiments on `hpc-cluster` GPU Queue

### 4.1 Route A — Periodic Solid-State Ion Migration (`LiTraj` Train -> `LiTraj Test` + Zero-Shot `FP-DeErr` + Zero-Shot `Ca` Spinel/Cathodes)
1. **Dataset Scope**:
   - Full **1,681** `LiTraj nebDFT2k` bands (`1,220 train / 241 val / 220 test`, `9,261` frames; if full 9,261-frame EqV3+Eden encoding takes >15 min on 1 GPU, shard encoding across 2–3 `jsub -q gpu` workers in ~4 minutes, then train unified `PxD-TransJEPA-BulkIon-v0.3.0.pt` on **all 1,220 official train bands**, select best epoch on **241 val bands**, and evaluate once on **220 official test bands**!).
2. **External Zero-Shot Cross-Dataset & Cross-Ion Generalization (0 Fine-Tuning!)**:
   - **`FP-DeErr` (`154` VASP PBE/+U Li & Na 7-image bands, reporting all `154` AND formula-disjoint `141` separately, plus `Li` [109] vs. unseen `Na` [45] breakdown!)** — note: the model trained ONLY on `Li` migration in `LiTraj` is tested **zero-shot on `Na+` ion migration** in `FP-DeErr` and **zero-shot on divalent `Ca2+` ion migration** in the **19 converged VASP `Ca` cathode bands**!
   - Also run a stratified subset (`30` diverse test bands across `LiTraj test`, `FP-DeErr`, and `Ca` cathodes) with full converged ASE `CI-NEB` on the universal `OMat24 + DFT-1616` oracle to measure exact force-call & wall-clock speedup vs. full oracle CI-NEB!

### 4.2 Route B — Periodic Heterogeneous Surface Catalysis (`OC20NEB` `FixAtoms` Slab Benchmark)
1. **Dataset Scope**:
   - Use the **635 audited `matched_ts` internal-saddle VASP RPBE catalytic slab bands** (`323 ID + 312 OOD` across desorption, dissociation, and transfer; 10 images per band = `6,350` final-band frames, plus optional earlier optimization iterations from the train split as off-MEP pull-back augmentation!).
   - Follow strict **bulk-catalyst-disjoint research split** documented transparently in `README.md`:
     - Split the `323` `ID` bands by `bulk_id` (zero shared catalyst bulk between train and val, e.g. `260 train / 63 id_val`),
     - Hold out **ALL `312` official `OOD` catalytic bands** (`100%` unseen catalyst compositions/domains!) as the **strict Zero-Shot Out-of-Domain Surface Catalysis Test Set**!
2. **Evaluation on Held-Out `312` `OC20NEB-OOD` Bands (and `63` `ID-Val` Bands)**:
   - Compare **Search-Free `PxD-TransJEPA` (`PxD-TransJEPA-OC20Slab-v0.3.0.pt`, 0 NEB steps)** vs. **MIC Linear Interpolation** vs. **IDPP Interpolation** (plus a 30-band stratified converged `CI-NEB` speedup audit) across Desorption, Dissociation, and Transfer reactions:
     - Free-atom & active-adsorbate path RMSD (`Å`) and DFT-TS image geometry RMSD (`Å`),
     - Direct DFT Activation Energy $E_a$ MAE (`eV` / `meV`),
     - Wall-clock time per band & force-call speedup (`×`),
     - Committor monotonicity and `DFT-1616` surface-adsorbate charge-redistribution multipole precursor $\|\Delta\mathbf{c}^*_t\|$.

---

## 5. Deliverables in `g:\antigravity\NEB World Model`

1. Clean source upgrades (`v0.3.0` in `pyproject.toml` and `src/pxd_trans_jepa/__init__.py`), including `FixAtoms` support, `FrozenPxDOracle.universal_bridge(...)`, and `src/pxd_trans_jepa/datasets.py`.
2. Benchmark scripts & complete audited JSON archives:
   - `benchmarks/public_neb_zero_dft/run_routeA_bulk_ion.py`
   - `benchmarks/public_neb_zero_dft/run_routeB_oc20neb_slab.py`
   - `benchmarks/public_neb_zero_dft/routeA_bulk_ion_results.json`
   - `benchmarks/public_neb_zero_dft/routeB_oc20neb_results.json`
   - Trained lightweight operator checkpoints (`< 1 MB` each):
     - `checkpoints/PxD-TransJEPA-BulkIon-v0.3.0.pt`
     - `checkpoints/PxD-TransJEPA-OC20Slab-v0.3.0.pt`
3. Comprehensive local `pytest` unit tests (`tests/test_fixatoms_and_datasets.py`) testing `FixAtoms` slab equivariance ($C_{\infty v}$ / azimuth rotation + reflection around surface normal, zero fixed-atom leakage, zero COM drift on free-all vs anchored frame on slabs, strict `atoms.calc = None` label-leak prevention), with `pytest -q` passing 100% (`0 skipped`) and `ruff check` clean.
4. Thoroughly updated `README.md` presenting `v0.1.0` (exact Sternheimer Hessian validation), `v0.2.0` (Hyd81 megabar cross-pressure OOD), and `v0.3.0` (**Route A: 1,854 bulk Li/Na/Ca DFT-NEB bands** + **Route B: 635 OC20NEB catalytic slab DFT-NEB bands, ZERO new DFT**). Do NOT `git commit` or `git push` yet.
