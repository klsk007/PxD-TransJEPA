# PxD-TransJEPA · Search-Free Transition-Path JEPA & $O(3)$-Equivariant Isomorphic Intent Operator on Frozen `PxD-World`

## 1. Core Scientific Goal & Mathematical Foundation

`PxD-TransJEPA` builds a **Search-Free Transition-Path World Model** directly on top of a **frozen** `PxD-World` (`v0.3.0`, `PxDWorldModel` / `PxDSCFModel` or `PxDEPCModel` from `G:\antigravity\PxD Bridge\PxD-World`) without retraining `PxD-World`'s backbone, flow bridge, or variational multipole SCF parameters.

### 1.1 Physical Duality with `INTACT`
- **Electro-Atomic Platonic State $\mathbf{z}_t$**: Rather than pure nuclear geometry, `PxD-World` produces a converged variational electro-atomic state at every geometry $\mathbf{R}_t$ (with $\nabla_{\mathbf{c}}\mathcal{E}_{\mathrm{tot}}(\mathbf{R}_t, \mathbf{c}^*) = \mathbf{0}$):
  - Dual-parity electronic-geometric irreps `h_1` (`IRREPS = "64x0e+64x0o+20x1o+20x1e+..."`) and scalar state `flow_info["s_1"]` (`(N, 64)`),
  - Relaxed valence deformation density multipoles `coeff` ($\mathbf{c}^*_t \in \mathbb{R}^{N \times 3 \times 49}$, $\ell = 0 \dots 6$) and variational shift `delta_coeff_scf` ($\boldsymbol{\delta}^*_t \in \mathbb{R}^{N \times 3 \times 49}$),
  - Electrostatic monopoles `charges` ($q_I$), Cartesian dipoles `dipoles_cart` ($\mathbf{p}_I$), local electrostatic potential `phi` ($\Phi_I$), internal electric field `field_cart` ($\mathbf{E}_I$), and screening wavevector `k_tf`.
- **Scalar Landscape & Conservative Force Baseline**: `PxD-World` already yields exact Hellmann–Feynman conservative forces $\mathbf{F}_{\mathrm{SCF}}(\mathbf{R}_t) = -\nabla_{\mathbf{R}_t}\mathcal{E}_{\mathrm{tot}}(\mathbf{R}_t, \mathbf{c}^*_t)$ and virial stress $\boldsymbol{\sigma}_{\mathrm{SCF}}(\mathbf{R}_t)$. Alone, $-\nabla E$ is purely local/greedy and points back into the reactant basin minimum rather than over the transition-state saddle.
- **Isomorphic Intent Operator $\mathcal{G}_\eta$ (Doob $h$-Transform / Universal Committor Drift)**:
  In rare-event statistical mechanics and Schrödinger Bridge theory, conditioning a Langevin process on reaching a downstream metastable state $\mathbf{R}_B$ induces the Doob $h$-transform effective drift:
  $$\mathbf{F}_{\mathrm{intent}}(\mathbf{R}_t \to \mathbf{R}_B) = \underbrace{\mathbf{F}_{\mathrm{SCF}}(\mathbf{R}_t)}_{\text{Frozen PxD-World}} + \underbrace{\mathbf{u}_\eta\big(\mathcal{X}_t(\mathbf{m}_t)\big)}_{\approx\, 2 k_B T \nabla_{\mathbf{R}_t} \ln q_+(\mathbf{R}_t \mid \mathbf{R}_B)}$$
  where $q_+(\mathbf{R}_t \mid \mathbf{R}_B) \in [0, 1]$ is the **committor probability** ($q_+ = 0.5$ defines the transition-state isosurface / saddle point).
- **Conditional Action Quotient (`INTACT` Asymmetric Dual Invocation)**:
  A single shared operator $\mathcal{G}_\eta$ processes an $O(3)$-equivariant 4-slot representation $\mathcal{X}_t(\mathbf{m}_t)$ under two distinct intent scales:
  1. **Local Physical Intent ($\mathbf{m}_{\mathrm{local}}$)**: Single-step adjacent transition $\mathbf{R}_t \to \mathbf{R}_{t+1}$ (**projector gradient ON**, anchoring $\mathbf{z}_t$ to true local curvature, phonon stiffness, and charge-transfer causality $\Delta\mathbf{c}^*$).
  2. **Deployable Cross-Barrier Goal Intent ($\mathbf{m}_{\mathrm{goal}}$)**: Long-horizon target basin configuration $\mathbf{R}_{t+k}$ or endpoint $\mathbf{R}_B$ (**stop-gradient** on target state representation $\operatorname{sg}(\mathbf{z}_{\mathrm{goal}})$, querying the same shared operator $\mathcal{G}_\eta$ to emit the exact same immediate barrier-crossing drift $\mathbf{u}_t$).

---

## 2. Architecture & Module Layout (`src/pxd_trans_jepa/`)

Package name: `pxd_trans_jepa` (`pyproject.toml`, Python $\ge 3.10$, compatible with `pxd_world` / `pxd_epc` from `G:\antigravity\PxD Bridge\PxD-World\src`).

### 2.1 `oracle.py` — Frozen `PxD-World` Electro-Atomic Oracle & Differentiable Adapter
- `FrozenPxDOracle(nn.Module)`:
  - Wraps either a `PxDWorldModel` (`PxDSCFModel`) or `PxDEPCModel` instance (loaded from checkpoint such as `PxD-SCF-Hyd81-SADL.pt` or constructed with `StandaloneDualParityBackbone` + `NativeMultipoleDecoder` for standalone testing/distillation).
  - **Strictly freezes all `PxD-World` parameters** (`p.requires_grad_(False)` and overrides `.train()` so the wrapped oracle stays in deterministic `.eval()` mode and never mutates batch/running stats or pretrained weights).
  - Supports two clean execution modes:
    1. `extract_state(atoms_or_graph, compute_forces=True, compute_stress=False, create_graph=False, external_field=None)` -> `ElectroAtomicState`:
       - When `create_graph=False` (Stage-1 `INTACT` trajectory training & fast inference rollout): runs forces/SCF without building parameter graphs into `PxD-World`, returning detached oracle tensors (`pos`, `cell`, `z`, `masses`, `energy`, `forces`, `stress`, `s_1`, `h_1`, `coeff`, `delta_coeff_scf`, `charges`, `dipoles_cart`, `phi`, `field_cart`, `k_tf`).
       - When `create_graph=True` (Stage-2 Amortized Variational MEP / Neural CI-NEB fine-tuning): keeps `pos` (and optional cell `strain`) live in PyTorch autograd so $\partial \mathbf{F}_{\mathrm{SCF}}(\mathbf{R}_t) / \partial \mathbf{R}_t$ (exact implicit Sternheimer Hessian-vector product!) backpropagates cleanly into the trajectory generator $\mathcal{G}_\eta$ while keeping `PxD-World` weights frozen!

### 2.2 `alignment.py` — $S_N \ltimes \mathbb{Z}^3$ Periodic Gauge, Permutation Quotient & Strain Alignment
Crystals have three gauge redundancies absent in robotics: global translation, triclinic lattice periodicity $\mathbb{Z}^3$, and identical-species atom permutation $S_N$.
- Reuse `minimum_image_displacement` from `pxd_epc.graph` (LLL-reduced Voronoi Wigner–Seitz minimum image, avoiding skewed-cell fractional rounding errors) and make the final aligned displacement differentiable w.r.t. current coordinates $\mathbf{R}_t$:
  1. **Pairwise Same-Species LLL Minimum-Image Cost Matrix**:
     For each chemical species $Z$, compute all-pairs LLL-reduced minimum-image vectors $\mathbf{d}_{ij} = \operatorname{MID}(\mathbf{R}_{\mathrm{ref}, j}^{\mathrm{mapped}}, \mathbf{R}_{t, i}, \mathbf{C}_t)$ (mapping $\mathbf{R}_{\mathrm{ref}}$ fractional coordinates into current cell $\mathbf{C}_t$ when cells differ) combined with optional electro-atomic feature distance $\beta \|\mathbf{f}^{(0e)}_{\mathrm{ref}, j} - \mathbf{f}^{(0e)}_{t, i}\|^2$.
  2. **Exact Hungarian Assignment (`scipy.optimize.linear_sum_assignment`) + Differentiable Sinkhorn Mode**:
     Finds optimal same-species permutation $\pi^* \in S_N$ (with deterministic tie-breaking and $O(3)$ rotation invariance: rotating both $\mathbf{R}_t$ and $\mathbf{R}_{\mathrm{ref}}$ by $R \in O(3)$ yields the exact same $\pi^*$!).
  3. **Mass-Weighted Center-of-Mass (Acoustic Zero-Mode) Removal**:
     $$\Delta \mathbf{u}_I = \mathbf{d}_{I, \pi^*(I)} - \frac{\sum_J M_J \mathbf{d}_{J, \pi^*(J)}}{\sum_J M_J}$$
     Projecting any predicted atomic displacement / drift with `remove_acoustic_translation(disp, masses)` guarantees exact conservation of center of mass ($\sum_I M_I \Delta\mathbf{R}_{t,I} = \mathbf{0}$).
  4. **Symmetric Right-Stretch / Hencky Lattice Strain Intent**:
     For variable-cell phase transitions ($\mathbf{C}_t \to \mathbf{C}_{\mathrm{ref}}$), extract symmetric $O(3)$-equivariant strain tensor $\Delta\boldsymbol{\varepsilon}_{t\to\mathrm{ref}} = \frac{1}{2}(\mathbf{C}_t^{-1}\mathbf{C}_{\mathrm{ref}} + (\mathbf{C}_t^{-1}\mathbf{C}_{\mathrm{ref}})^\top) - \mathbf{I}_3$ (decomposed into trace `0e` volume change + traceless symmetric `2e` shear irrep!).

### 2.3 `intent_operator.py` — $O(3)$-Equivariant Transition Projector $P_\phi$ & 4-Slot Isomorphic Intent Operator $\mathcal{G}_\eta$
1. **Trainable $O(3)$-Equivariant Transition Projector $P_\phi(\text{ElectroAtomicState}) \mapsto \mathbf{z}_t$**:
   - Projects frozen `PxD-World` features onto compact irreps `C x 0e + C x 1o + C x 2e` (e.g. `C = 64`):
     - `0e` channel inputs: `s_1`, per-shell multipole $L_2$ norms $\|\mathbf{c}^*_{\ell}\|$, $\|\boldsymbol{\delta}^*_{\ell}\|$, `charges`, `phi`, `k_tf`, species embedding.
     - `1o` channel inputs: `coeff` ($\ell=1$), `delta_coeff_scf` ($\ell=1$), `dipoles_cart`, `field_cart`, `h_1` (`1o` slice), and scaled conservative force $\mathbf{F}_{\mathrm{SCF}}$. (Watch `PxD-World` cyclic vs Cartesian convention carefully! Verify in `variational_scf.py`: `x[:, :, 1:4]` uses `e3nn` spherical harmonic ordering `(y, z, x)` where `[:, [2, 0, 1]]` converts to Cartesian `(x, y, z)`! Enforce strict Cartesian-to-`e3nn` convention consistency and test full $O(3)$ rotation + inversion equivariance to $< 10^{-6}$!).
     - `2e` channel inputs: `coeff` ($\ell=2$), `delta_coeff_scf` ($\ell=2$), `h_1` (`2e` slice).
   - Includes 1–2 $O(3)$-equivariant message-passing / gated tensor-product interaction layers over the periodic crystal graph so $\mathbf{z}_t$ captures collective cage/bond reaction coordinates.
2. **Intent Representation $\mathbf{m}_t$ (Aligned via $\pi^*$ into Site $I$'s Frame)**:
   - Combines aligned target-minus-current latent differences $(\mathbf{z}_{\mathrm{ref}, \pi^*(I)} - \mathbf{z}_{t,I})$ with geometric minimum-image displacement irreps (radial distance Bessel/RBF `0e`, unit direction `1o`, quadrupole `2e` of $\Delta\mathbf{u}_I$) and cell strain irreps (`0e` trace + `2e` traceless shear of $\Delta\boldsymbol{\varepsilon}$), normalized across scales so small `local` steps ($\sim 0.03\ \text{\AA}$) and large `goal` steps ($\sim 1.5\ \text{\AA}$) map smoothly into the same Conditional Action Quotient!
   - **Critical Scale-Invariance Design**: Use unit-direction + log-distance / smooth RMS normalization (`soft_guard` / equivariant RMSNorm) in $\mathbf{m}_t$ so that a 1-step local intent $\mathbf{m}_{\mathrm{local}}$ and a 25-step goal intent $\mathbf{m}_{\mathrm{goal}}$ along the same reaction tube naturally align in direction and quotient representation!
3. **4-Slot Equivariant `INTACT` Algebra $\mathcal{X}_{t,I}(\mathbf{m}_t)$**:
   $$\mathcal{X}_{t,I}(\mathbf{m}_t) = \Big[\mathbf{z}_{t,I},\; \mathbf{m}_{t,I},\; \mathbf{z}_{t,I} \otimes_{\mathrm{CG}} \mathbf{m}_{t,I},\; \mathcal{A}(\Delta\mathbf{R}_{t-1, I})\Big]$$
   - $\mathbf{z}_{t,I} \otimes_{\mathrm{CG}} \mathbf{m}_{t,I}$: Full $O(3)$ Clebsch–Gordan bilinear tensor product (`0e x 0e -> 0e`, `1o x 1o -> 0e + 1e + 2e`, `0e x 1o -> 1o`, `1o x 2e -> 1o + 2o + 3o`, `2e x 2e -> 0e + 2e`, etc., keeping parities exact or projecting back onto `0e + 1o + 1e + 2e`).
   - $\mathcal{A}(\Delta\mathbf{R}_{t-1, I})$: Equivariant momentum/history embedding of previous step displacement (`1o` vector + `0e` step norm; zero tensor at $t=0$), breaking post-saddle time-reversal ambiguity.
4. **Dual Physical Readout Heads on Shared Trunk $\mathcal{H}_\eta(\mathcal{X}_t)$**:
   - **Equivariant Conditional Rectified-Flow / Deterministic Drift Head (`1o` atomic Doob drift $\mathbf{u}_\eta \in \mathbb{R}^{N\times 3}$ + optional `0e + 2e` symmetric cell strain rate $\dot{\boldsymbol{\varepsilon}}_\eta \in \mathbb{R}^{3\times 3}_{\mathrm{sym}}$)**:
     - Parameterizes conditional velocity field $\mathbf{v}_\eta(\mathbf{u}^{(\tau)}, \tau \mid \mathcal{H}_\eta(\mathcal{X}_t))$ for flow time $\tau \in [0, 1]$.
     - Supports **both**:
       - `mode="deterministic"` (1-step zero-noise evaluation $\tau=0 \to 1$ from zero/mean prior, ultra-fast deterministic MEP tangent readout), and
       - `mode="flow"` ($K_{\mathrm{flow}}=2\text{–}4$ Heun/RK2 steps from isotropic Gaussian noise $\mathbf{u}^{(0)} \sim \mathcal{N}(\mathbf{0}, \sigma_0^2 \mathbf{I})$ projected to zero COM), breaking discrete crystal symmetry degeneracies ($C_n$ symmetric saddle pathways) without averaging $+\mathbf{u}^\ddagger$ and $-\mathbf{u}^\ddagger$ to zero!
     - Always enforces mass-weighted zero acoustic translation (`remove_acoustic_translation`) on output atomic drift $\mathbf{u}_\eta$.
     - Total single-step displacement proposal:
       $$\Delta\mathbf{R}_t = \alpha_{\mathrm{force}}(\mathcal{H}_\eta^{(0e)}) \cdot \mathbf{F}_{\mathrm{SCF}}(\mathbf{R}_t) + \mathbf{u}_\eta$$
       with smooth per-atom / global step-size trust-region clipping $\Delta r_{\max}$.
   - **Committor & Barrier-to-Go Head (`0e` intensive/extensive readout)**:
     - $\hat{q}_+(\mathbf{R}_t \mid \mathbf{R}_{\mathrm{ref}}) = \sigma(\dots) \in (0, 1)$ with exact boundary structural consistency (e.g., approaches $1$ as $\|\Delta\mathbf{u}\| \to 0$).
     - $\Delta \hat{E}^\ddagger(\mathbf{R}_t \to \mathbf{R}_{\mathrm{ref}}) \ge 0$ (`softplus` barrier-to-go in eV).

### 2.4 `trainer.py` — `INTACT` Asymmetric Dual-Call + `PxD-SADL` + Stage-2 Amortized Variational MEP
1. **Stage 1: Asymmetric Dual-Call Trajectory Trainer (`TransJEPATrainer`)**:
   - Given transition trajectories $\{\mathbf{R}_0, \mathbf{R}_1, \dots, \mathbf{R}_T\}$ (from MD crossings, phonon-kicked barrier crossings, or existing pathways):
   - **Call A (`local` physical branch, `P_phi` gradient ON)**:
     - $\mathbf{z}_t = P_\phi(\text{state}_t)$, $\mathbf{z}_{t+1} = P_\phi(\text{state}_{t+1})$ (live gradients into $P_\phi$ and $\mathcal{G}_\eta$).
     - Construct $\mathbf{m}_{\mathrm{local}}(\mathbf{z}_t, \mathbf{z}_{t+1})$ and supervise target residual drift $\mathbf{u}_t^* = \Delta\mathbf{R}_{t\to t+1}^{\mathrm{aligned}} - \alpha_0 \mathbf{F}_{\mathrm{SCF}}(\mathbf{R}_t)$ via Conditional Rectified-Flow Matching loss $\mathcal{L}_{\mathrm{CFM}}(\mathbf{m}_{\mathrm{local}})$.
   - **Call B (`goal` deployable branch, `stop_grad` on encoder/projector)**:
     - Sample downstream post-barrier target $t+k$ ($k \ge 2$, up to endpoint $T$).
     - Compute $\mathbf{z}_t^{\mathrm{sg}} = \operatorname{sg}(\mathbf{z}_t)$ and $\mathbf{z}_{t+k}^{\mathrm{sg}} = \operatorname{sg}(P_\phi(\text{state}_{t+k}))$ (**strictly detached from $P_\phi$**, exactly matching `INTACT`'s asymmetric stop-gradient rule so long-horizon goal queries cannot corrupt $P_\phi$'s local physical causality!).
     - Feed $\mathbf{m}_{\mathrm{goal}}(\mathbf{z}_t^{\mathrm{sg}}, \mathbf{z}_{t+k}^{\mathrm{sg}})$ into the **same shared operator $\mathcal{G}_\eta$** (using the **same** flow noise $\mathbf{u}^{(0)}$ and flow time $\tau$ for paired quotient variance reduction!), supervising the **same** immediate physical impulse $\mathbf{u}_t^*$ + Quotient Action Consistency loss $\|\mathbf{v}_\eta(\cdot \mid \mathbf{m}_{\mathrm{local}}.{\mathrm{detach}}()) - \mathbf{v}_\eta(\cdot \mid \mathbf{m}_{\mathrm{goal}})\|^2$ + monotonic committor loss $\mathcal{L}_q$ ($\hat{q}_+ \approx t/T$ or energy-arc-length reaction coordinate) + barrier loss $\mathcal{L}_{\Delta E^\ddagger}$.
   - **`PxD-SADL` Supply–Demand Regularization (Directly reusing `pxd_epc.sadl`)**:
     - Apply `sadl_supply_loss` / `sadl_excitation` on scalar `0e` site states (`center=True`) and **uncentered polar `1o` intent/trunk features (`center=False`, flattened `(3N, C)` exactly as in `pxd_epc.sadl`)**, preventing rank-1 polar collapse across symmetric hopping channels!
2. **Stage 2: Zero-Label Physics-Informed Variational MEP / Amortized CI-NEB Fine-Tuning (`variational_mep_loss`)**:
   - Given *only* endpoint pairs $(\mathbf{R}_A, \mathbf{R}_B)$ (no ground-truth intermediate path needed!):
   - Roll out $K$ differentiable steps $\mathbf{R}_1, \dots, \mathbf{R}_{K-1}$ between $\mathbf{R}_0 = \mathbf{R}_A$ and $\mathbf{R}_K = \mathbf{R}_B$, evaluating `oracle.extract_state(..., create_graph=True)` to obtain live differentiable conservative forces $\mathbf{F}_{\mathrm{SCF}}(\mathbf{R}_k)$ and energies $E_k$:
     - **Nudged Normal-Force Residual**: $\mathcal{L}_{\perp} = \frac{1}{K-1}\sum_{k=1}^{K-1} \|\mathbf{F}_{\mathrm{SCF}}(\mathbf{R}_k) - (\mathbf{F}_{\mathrm{SCF}}(\mathbf{R}_k)\cdot \hat{\boldsymbol{\tau}}_k)\hat{\boldsymbol{\tau}}_k\|^2$ (where $\hat{\boldsymbol{\tau}}_k$ is Henkelman–Jónsson upwind energy-weighted unit tangent!).
     - **Equidistant Arc-Length Spacing Loss**: $\mathcal{L}_{\mathrm{spring}} = \operatorname{Var}_k(\|\Delta\mathbf{R}_{k\to k+1}\|)$ + endpoint arrival penalty $\|\Delta\mathbf{u}(\mathbf{R}_{K-1} \to \mathbf{R}_B)\|^2$.
     - **Climbing-Image Saddle Pinning at $\hat{q}_+ \approx 0.5$ / Highest-Energy Image $k^\ddagger$**: Penalizes tangential gradient $|(\mathbf{F}_{\mathrm{SCF}}(\mathbf{R}_{k^\ddagger})\cdot \hat{\boldsymbol{\tau}}_{k^\ddagger})|^2$ or climbing-image effective force residual so the peak image locks onto the exact first-order saddle point!

### 2.5 `rollout.py` & `cli.py` — Search-Free Transition-Path Rollout & ASE NEB Benchmark Suite
- `rollout_transition_path(model, oracle, atoms_initial, atoms_final, max_steps=16, ...) -> TransitionPathResult`:
  - Autoregressively generates the transition trajectory `images: list[Atoms]`, `energies_eV`, `committors`, `predicted_barrier_eV`, `evaluated_barrier_eV`, `saddle_atoms`, `max_perp_force_eV_A`, `wall_time_ms`, `n_oracle_calls`, and per-frame charge-redistribution multipole norms $\|\Delta\mathbf{c}^*_t\|$ (showing the electronic precursor along the reaction coordinate!).
  - Supports multi-sample symmetry branching (`n_branches=K` in `mode="flow"`) to discover multiple symmetry-inequivalent transition channels and select the minimum-barrier channel.
  - Optional 1–3 step warm-start CI-NEB polish utility (`compare_with_ase_neb`) comparing:
    1. Pure Search-Free `PxD-TransJEPA` (0 NEB iterations, $\sim O(K)$ single-chain forward oracle calls),
    2. `PxD-TransJEPA` + 3-step CI-NEB polish,
    3. Standard IDPP / Linear-Interpolation ASE CI-NEB from scratch (counting total force evaluations, wall-clock speedup, barrier error `meV`, and saddle RMSD `Å`).
- CLI entrypoints in `pyproject.toml`:
  - `pxd-trans-train`
  - `pxd-trans-rollout`
  - `pxd-trans-bench`

---

## 3. Mandatory Physics, Equivariance & End-to-End Verification Suite (`tests/`)

Every test below MUST be implemented and pass (`pytest -q`) using real PyTorch + `e3nn` + `pxd_world` (no mocks for physics/symmetry):
1. **`test_alignment_physics.py`**:
   - Skewed triclinic cell LLL minimum-image invariance under arbitrary integer lattice wraps $\mathbf{R}_B \mapsto \mathbf{R}_B + \mathbf{n}\mathbf{C}$;
   - Exact identical-species permutation invariance: permuting atom indices of $\mathbf{R}_B$ by any $\pi \in S_N$ yields the **exact same** aligned per-site displacement $\Delta\mathbf{u}_I$ and strain $\Delta\boldsymbol{\varepsilon}$ (`max_err < 1e-11` in FP64);
   - Exact $O(3)$ equivariance (arbitrary proper rotation $R \in SO(3)$ + spatial inversion $-I$) of $\Delta\mathbf{u}_I$ and symmetric strain $\Delta\boldsymbol{\varepsilon}$;
   - Mass-weighted COM projection $\sum_I M_I \Delta\mathbf{u}_I = \mathbf{0}$ (`< 1e-12`).
2. **`test_equivariance_and_quotient.py`**:
   - End-to-end $O(3)$ equivariance ($SO(3)$ rotation + spatial inversion + atom permutation) of `FrozenPxDOracle` (`StandaloneDualParityBackbone` + `VariationalMultipoleSCF`) -> `TransitionProjector` $P_\phi$ -> `IsomorphicIntentOperator` $\mathcal{G}_\eta$:
     - Atomic Doob drift $\mathbf{u}_\eta$ transforms as a true polar vector $\mathbf{u}_\eta(R\mathbf{R}) = \mathbf{u}_\eta(\mathbf{R}) R^\top$ under both rotations and inversion (`max_err < 1e-5` FP32 / `< 1e-10` FP64)!
     - Cell strain rate transforms as $R^\top \dot{\boldsymbol{\varepsilon}} R$ (or $R \dot{\boldsymbol{\varepsilon}} R^\top$ consistently with row-vector ASE cells)!
     - Committor $\hat{q}_+$ and barrier $\Delta\hat{E}^\ddagger$ are strictly $O(3) \times S_N \times \mathbb{Z}^3$ invariant!
   - Frozen-oracle guarantee: verify every parameter of `PxDWorldModel` has `grad is None` and bitwise-identical SHA/norm before and after both Stage-1 and Stage-2 training steps!
   - Asymmetric gradient audit: verify `local` branch populates gradients on both $P_\phi$ and $\mathcal{G}_\eta$, whereas `goal` branch alone populates **zero** gradient on $P_\phi$ (`grad == 0` / `None`) and non-zero gradient on $\mathcal{G}_\eta$!
3. **`test_symmetry_branching_and_sadl.py`**:
   - Construct a symmetric $C_2$ / double-saddle bifurcating transition setup (`+y` vs `-y` equivalent bypass saddles around a central barrier) and verify that `mode="flow"` Conditional Rectified-Flow cleanly samples the two distinct bypass branches without collapsing onto the high-energy $\mathbf{u}=\mathbf{0}$ ridge, while `PxD-SADL` (`center=False` on `1o`) maintains polar effective rank `erank > 2.0`.
4. **`test_end_to_end_transition_benchmark.py`**:
   - Train `PxD-TransJEPA` on a realistic 3D periodic crystal vacancy/interstitial proton-hopping transition problem powered by a frozen `PxDWorldModel` (`PxDSCFModel` variational multipole SCF potential with true energy barrier) — first with Stage-1 `INTACT` dual-call on noisy thermal/kicked crossing trajectories, then Stage-2 Variational MEP fine-tuning — and quantitatively verify:
     - Search-free rollout crosses the barrier smoothly with monotonic committor $\hat{q}_+ \in [0, 1]$,
     - Saddle barrier height and perpendicular MEP force residual beat linear interpolation decisively and match ASE CI-NEB reference barrier closely using **$>10\times$ fewer force/oracle evaluations**.
