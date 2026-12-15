# PxD-TransJEPA

**Version 0.2.0** learns periodic crystal transition paths on a frozen
[PxD-World](https://github.com/klsk007/PxD-World) potential. Given two ASE
structures, it generates a band of images, evaluates its energy barrier, and
tracks electronic redistribution. The same operator can sample several
symmetry-breaking paths or initialize an ASE climbing-image NEB refinement.

The [Hyd81 vacancy benchmark](#hyd81-vacancy-benchmark) tests one shared
operator across pressures and cell sizes. It reduced barrier error relative
to linear and IDPP interpolation in all seven held-out cases using eight
frozen force calls and zero NEB steps. Errors ranged from **11.34 to
274.66 meV**. The [VASP single points](#vasp-632-single-points) and
[full-grid density checks](#full-grid-chgcar-comparison) cover the three
held-out unit cells.

The older
[Ti₂H benchmark](#periodic-interstitial-benchmark) is a CPU regression test.
On the periodic Ti₂H problem the learned band took **5 force calls**
and had **0.029805 meV** barrier error against a converged **71-call** CI-NEB.
These are inference costs for a single transition used during training.
The [experiment](#periodic-interstitial-benchmark) includes all training costs
and the limitations of this comparison.

## Install

Use Python 3.10 or newer. The import name is `pxd_trans_jepa`. In the supplied
Windows environment the numerical dependencies are already installed.
Run these commands from the repository root to expose both source trees and
install the three entry points without changing dependency versions.

```powershell
$py = 'C:\Users\DELL\AppData\Local\Programs\Python\Python312\python.exe'
$world = 'G:\antigravity\PxD Bridge\PxD-World'
$env:PYTHONPATH = "$world\src;$PWD\src"
& $py -m pip install --no-deps -e .
& $py -m pytest -q
```

In a fresh environment install both projects with
`python -m pip install -e /path/to/PxD-World -e '.[dev]'`. Upstream declares
e3nn ≥0.5.1. The recorded environment already contained e3nn 0.4.4, which
passed the tests with both projects on `PYTHONPATH`. Different dependency
versions can change the seeded numerical benchmark.

ASE, PyTorch, e3nn, NumPy and SciPy are required. The **standalone** oracle
uses a reproducibly initialized `StandaloneDualParityBackbone`,
`NativeMultipoleDecoder` and `VariationalMultipoleSCF`. It is useful for
testing derivatives and learning against a known numerical potential.
Use a fitted, validated potential for material predictions.

## Quickstart

### Reproduce the comparison

The following CPU run trains the operator, solves a fresh ASE CI-NEB,
checks the stationary-point Hessians and saves the full report. The optional
export directory contains two noisy crossings, the endpoints, the trained
operator and the exact standalone SCF checkpoint for reuse.

```powershell
& $py benchmarks/run_hydride_proton_hop_bench.py --export outputs/hop
```

The default report is [benchmarks/proton_hop_benchmark.json](benchmarks/proton_hop_benchmark.json).
Use `--output outputs/new-run.json` to keep the recorded run intact.
The CLI accepts these exported files or your own periodic ASE structures.
ASE rounds coordinates in extended XYZ, so repeats from exported endpoints
can differ in the last digits from the in-memory FP64 benchmark.

```powershell
$d = 'outputs/hop'
$source = @('--oracle-checkpoint', "$d/scf.pt")
$pair = @('--initial', "$d/initial.extxyz", '--final', "$d/final.extxyz", '--steps', '4')

pxd-trans-rollout @source @pair --weights "$d/operator.pt" --output outputs/path.extxyz
pxd-trans-rollout @source @pair --weights "$d/operator.pt" --mode flow --flow-steps 3 --branches 4 --seed 7 --output outputs/branch.extxyz
pxd-trans-bench @source @pair --weights "$d/operator.pt" --fmax 1e-5 --neb-steps 150 --polish-steps 3 --output outputs/comparison.json
```

The rollout command prints JSON and writes the selected images with energies,
forces, committors and multipole changes. The benchmark command uses the same
number of images for all methods. Switch to `--interpolation idpp` for an
IDPP start, `--no-climb` for ordinary NEB, or `--polish-steps 0` to omit
refinement. A failed reference convergence raises an error.

### Fit another operator

Each `--trajectory` input is one ordered crossing with at least three frames.
The trainer evaluates it once with the oracle, caches the detached states,
and samples a downstream goal after the energy peak where possible. Absolute
energies and forces stored in the input file are ignored.

```powershell
pxd-trans-train @source --trajectory "$d/crossing-0.extxyz" "$d/crossing-1.extxyz" --epochs 10 --channels 16 --step-size 0.265 --max-step 0.38 --noise-scale 0.016 --output outputs/local.pt
pxd-trans-train @source @pair --weights outputs/local.pt --stage2-epochs 3 --stage2-lr 0.0001 --output outputs/refined.pt
```

These commands illustrate the general Adam training interface. The benchmark
driver uses its own training schedule, including L-BFGS for Stage 2. You may
also start from endpoints alone or combine the stages with `--trajectory`
and `--stage2-epochs`. A warm start restores the operator weights and
configuration with a fresh optimizer. The checkpoint stores the oracle's
SHA-256 or standalone seed and the precision. The CLI checks this provenance
at load time. Omitting `--oracle-checkpoint` on a new run selects the
untrained standalone model, with `--standalone-seed 0` by default.

### Python API

```python
import torch
from ase.io import read
from pxd_trans_jepa import (
    FrozenPxDOracle, IsomorphicIntentOperator, TransJEPATrainer,
    compare_with_ase_neb, rollout_transition_path,
)

torch.set_num_threads(1)
d = "outputs/hop"
oracle = FrozenPxDOracle.from_checkpoint(f"{d}/scf.pt", dtype=torch.float64)
saved = torch.load(f"{d}/operator.pt", map_location="cpu", weights_only=True)
model = IsomorphicIntentOperator(**saved["config"]).to(
    device=oracle.device, dtype=oracle.dtype
)
model.load_state_dict(saved["state_dict"])
a, b = read(f"{d}/initial.extxyz"), read(f"{d}/final.extxyz")
path = rollout_transition_path(model.eval(), oracle, a, b, max_steps=4)
print(path.summary())
print(path.saddle_atoms.get_potential_energy(), path.multipole_changes)

samples = rollout_transition_path(
    model, oracle, a, b, max_steps=4, mode="flow", n_branches=4,
    generator=torch.Generator(device=oracle.device).manual_seed(7),
)
print(samples.branch_barriers_eV, samples.selected_branch)
report = compare_with_ase_neb(model, oracle, a, b, max_steps=4, fmax=1e-5)
```

For training, the losses are tensors. Only include the transition parameters
in the optimizer. The goal branch and local branch reuse one flow time and
one prior draw.

```python
trainer = TransJEPATrainer(model, oracle).train()
states = trainer.encode_trajectory(read(f"{d}/crossing-0.extxyz", index=":"))
opt = torch.optim.Adam(model.parameters(), lr=1e-4)
opt.zero_grad(set_to_none=True)
losses = trainer.stage1_loss(states, t=0, goal_index=len(states) - 1)
losses["loss"].backward()
opt.step()

opt.zero_grad(set_to_none=True)
physics = trainer.variational_mep_loss(states[0], states[-1], steps=4)
physics["loss"].backward()
opt.step()
```

## Frozen PxD-World integration

`FrozenPxDOracle` accepts an existing `PxDWorldModel` (the upstream alias of
`PxDSCFModel`) or `PxDEPCModel`. It freezes every parameter and keeps the
model in evaluation mode even if an enclosing trainer is switched to training.
`from_checkpoint` delegates architecture reconstruction, file checks and
state restoration to upstream. Legacy EPC needs `kind="epc"` and has a
zero SCF-shift field. It supplies derivatives of the unrolled EPC model.

The production `PxD-SCF-Hyd81-SADL.pt` checkpoint also requires the matching
EqV3 OMat24 backbone, Eden readout YAML and the upstream `fairchem-core` and
`edengnn` installations. Set the paths to the files used with your checkpoint.

```python
oracle = FrozenPxDOracle.from_checkpoint(
    "checkpoints/PxD-SCF-Hyd81-SADL.pt",
    eqv3_checkpoint="omat24_gradient.pt",
    eden_yaml_path="eden-readout.yaml",
    device="cpu", dtype=torch.float32,
)
```

The corresponding flags are `--oracle-checkpoint`, `--eqv3-checkpoint`,
`--eden-yaml-path` and `--dtype float32`. Match the precision supported by
your backbone. Standalone SCF and EPC checkpoint round trips are tested.
The Hyd81 runs use a separate CUDA environment on SDIAT. The local standalone
test suite does not require the external model weights or a VASP installation.

For either ASE atoms or an upstream differentiable crystal graph,
`oracle.extract_state(...)` returns `ElectroAtomicState`. It carries Cartesian
positions, row cell, atomic numbers, masses, periodic edges, total energy
(eV), forces (eV/Å), optional stress (eV/Å³), `s_1`, `h_1`, relaxed
`coeff` and `delta_coeff_scf` of shape `(N, 3, 49)`, charges, dipoles,
potential, field and `k_tf`. Optional `external_field` uses V/Å. Supply
`field_ref_pos` if required by a residual Born head. The ordinary call
detaches every returned tensor. For a live coordinate derivative, use

```python
state = oracle.extract_state(a)
x = state.pos.clone().requires_grad_(True)
live = oracle.extract_state(state.graph_at(x), create_graph=True)
v = torch.randn_like(x)
hessian_v = -torch.autograd.grad((live.forces * v).sum(), x)[0]
```

`graph_at` rebuilds discrete neighbor identities while preserving live positions
and cell. For homogeneous strain use `state.graph_at(x @ F, state.cell @ F)`
with a differentiable deformation matrix `F` and `compute_stress=True`.
The SCF stationarity condition is $\mathcal E_c(R,c^*)=0$. The first
derivative follows the envelope theorem. The relaxed Hessian incorporates
$\mathcal E_{RR}-\mathcal E_{Rc}\mathcal E_{cc}^{-1}\mathcal E_{cR}$
via upstream implicit Sternheimer/PCG differentiation. Keeping the coordinate
graph alive enables that second term while the oracle weights remain fixed.

## Intent, symmetry and the two objectives

### Physical interpretation

The INTACT analogy pairs a local, physically observed transition with a
distant, deployable goal. Both intents query **one** shared immediate-action
operator. In the Universal Committor interpretation the target basin is a
conditioning input. For an overdamped diffusion with constant scalar mobility
$\mu$ and $D=\mu k_BT$, conditioning on reaching $B$ before returning to
$A$ gives the Doob $h$-transform drift

$$
b^{h}(R)=\mu F_{\rm SCF}(R)+2D\,\nabla_R\log q_+(R\mid A,B),
\qquad q_+=\Pr_R(\tau_B<\tau_A).
$$

The operator learns a discrete displacement analogue,
$\Delta R=\Pi_{\rm COM}[\alpha_\eta F_{\rm SCF}+u_\eta]$, with a smooth
global trust radius. The two terms have units of Å after scaling the
conservative force by mobility in Å²/eV. The scalar head learns normalized
trajectory progress as a committor **proxy**. It approaches one at the goal,
and a softplus head gives a nonnegative barrier-to-go in eV. An exact
committor requires dynamical hitting probabilities. A progress level of
one half need not coincide with a first-order saddle in a general system.
Here the highest-energy interior image is used for climbing.

### From a crystal to a conditional action

1. **Periodic gauge.** Align the target cell by fractional coordinates.
   Use upstream LLL-reduced Wigner–Seitz minimum images, then Hungarian
   same-species matching. Optional `beta` adds scalar-feature costs.
   `align_states(a, b, method="sinkhorn")` transports features with a
   differentiable soft plan through `alignment.apply(values)`. Integer
   shifts and hard assignments are piecewise constant. Subtract
   $\sum_I M_I d_I/\sum_I M_I$ from each displacement. The strain
   $\mathrm{sym}(C_t^{-1}C_B)-I$ splits into trace and traceless
   symmetric components, $0e+2e$.
2. **Projection and intent.** A gated periodic message layer produces
   $z_t=P_\phi(s_t)$ in $C(0e+1o+2e)$. Inputs include shell norms, species,
   scalar features, multipoles, fields and conservative forces. Both the
   bridge harmonics and multipoles use cyclic $(y,z,x)$ axes. The vector
   permutation `[2,0,1]` and a two-index quadrupole rotation convert them
   to direct Cartesian e3nn axes. The intent combines normalized latent
   differences, guarded unit displacements, log-distance radial features,
   quadrupoles and cell strain. This retains scale information while making
   near and far directions comparable.
3. **Four slots.** The coupler consumes
   $[z_t,m_t,z_t\otimes_{\rm CG}m_t,\mathcal A(\Delta R_{t-1})]$.
   Channel-factorized Wigner products keep all paths into $0e,1o,1e,2e$.
   Axial channels contribute through invariant powers. History starts at
   zero. The deterministic head evaluates the velocity at zero prior and
   time zero. Flow mode integrates a COM-projected isotropic Gaussian with
   Heun RK2 (three steps by default). Every sampled branch is evaluated,
   and the lowest measured barrier wins.
4. **Stage 1.** The local projector receives gradients from both states.
   The distant query detaches **both** projections. With
   $u^*=\Pi_{\rm COM}(\Delta R-\alpha_0F)$ and prior $u^0$, both calls
   use $u^\tau=(1-\tau)u^0+\tau u^*$ and target velocity $u^*-u^0$.
   The quotient loss compares the goal prediction to a detached local
   prediction. Auxiliary losses train strain, progress and the remaining
   uphill energy. Upstream `pxd_epc.sadl` measures excitation and
   transmission, with centered scalar site rows and **uncentered**
   polar rows reshaped from `(N,C,3)` to `(3N,C)`. Effective rank is
   the exponential entropy of the normalized uncentered Gram eigenvalues.
5. **Stage 2.** Endpoint-only training differentiates the average squared
   normal force, arc-length variance, final gap and squared parallel force
   at the peak through all interior SCF calls. The Henkelman–Jónsson
   tangent follows the uphill segment or energy-weights both neighbors
   at extrema. The scalar peak index is discrete. The normal forces and
   tangents retain their coordinate gradients.

### Path conventions

`max_steps=K` means $K+1$ images including pinned endpoints. By default
the integrator fixes equal progress along the endpoint chord and learns all
transverse motion autoregressively. Use `fixed_progress=False` or
`--no-fixed-progress` for the unmodified intermediate proposals. The trust
radius applies to the raw proposal before progress correction and endpoint
pinning. Choose enough steps to resolve the path and inspect the last gap.
One chain costs $K+1$ calls. With $B$ branches the endpoints are shared,
so the cost is $2+B(K-1)$.

Inputs must be nonempty, unconstrained, fully periodic crystals of matching
composition and isotope masses. Choose compatible lattice bases and a
common origin. Long diffusion windings or exchanges ambiguous under nearest
matching require intermediate waypoints. The rollout also permits changing
cells using affine motion and the predicted symmetric rate. Its reported
normal force then describes only Cartesian site motion. The variational
CI-NEB loss and ASE comparison require a common fixed cell.

## Hyd81 vacancy benchmark

### Findings

The operator lowers the barrier error and maximum perpendicular force
relative to interpolation on average in both splits. It underestimates
the bend in every case, leaving all seven predicted barriers above the
converged values. Three CI steps reduce mean error further. The remaining
normal forces are substantial even after this refinement.

| Held-out set | Linear MAE (meV) | IDPP MAE (meV) | Zero-shot MAE (meV) | After 3 steps (meV) | Zero-shot wall speedup vs CI-NEB |
|---|---:|---:|---:|---:|---:|
| Intermediate pressures (3) | 203.25 | 162.35 | 102.75 | 42.73 | 15.10× |
| Doubled cells and shear (4) | 246.56 | 223.28 | 131.17 | 37.69 | 13.80× |

The small errors on doubled H₃S and CaH₆ (11.34 and 15.23 meV) coexist
with large misses on unit-cell CaH₆ (256.94 meV), doubled LaH₁₀
(223.43 meV) and sheared CaH₆ (274.66 meV). In unit-cell CaH₆ the
reference has three local peaks and a 0.524 Å bend. The generated path
bends by only 0.074 Å. The scalar barrier head also extrapolates poorly.
On doubled LaH₁₀ it gives 1291.03 meV, while the generated path gives
322.24 meV and CI-NEB gives 98.80 meV. The measurements support using
the operator to initialize refinement, with a separate convergence check
before treating its peak as a stationary point.

### What was held out

One FP32 operator learns from six fixed-cell pairs. H₃S contributes 140 and
210 GPa, CaH₆ contributes 150 and 215 GPa, and LaH₁₀ contributes 165 and
225 GPa. The training code checks this exact set, species counts and
reference cells. The path generator sees only endpoints and frozen-oracle
states. The converged bands serve as physical acceptance checks and
evaluation targets. No reference images, barriers, tangents or forces enter
training, model selection or scalar calibration.

- **Split 1** uses S₂H₅ at 175 GPa, Ca₂H₁₁ at 185 GPa and LaH₉ at 195 GPa.
- **Split 2** first duplicates each pristine intermediate-pressure cell
  along its first lattice vector, then removes one H. These cells contain
  15, 27 and 21 atoms. An additional 13-atom Ca₂H₁₁ case uses a triclinic
  cell obtained by right-multiplying the lattice by
    `[[1,-.02,.01],[0,1,-.01],[0,0,1]]` at fixed fractional coordinates
  before relaxing the two endpoints.

Pressure is the nominal label of the pristine Hyd81 lattice. All relaxations
keep those cell vectors fixed, including after vacancy formation. Only the
operator holds out the intermediate pressures. The frozen
[PxD-World model](https://github.com/klsk007/PxD-World) was trained on
pristine and perturbed structures from all nine pressure groups. All three
chemical families occur in operator training. Split 2 changes defect
concentration or strain. These experiments cannot establish transfer to an
unseen element, an unseen chemical family or an independently pressure-relaxed
defect phase.

### Selecting the hops

The site numbers below are zero-based indices in the original POSCAR.
The cell and composition come from the pristine structure. The indices
describe the vacancies in A and B before collective relaxation. They are
distinct from the atom indices after removing a proton and assigning sites.

- H₃S starts with vacancies 2 and 6. For the unit cells the product comes
  from exchanging x and y and applying the body-centering translation.
  In the doubled cell this first band stalled at 0.02077 eV/Å, with
  the largest residual on the climber. The accepted 6 → 4 vacancy pair
  uses y/z exchange and a centering translation of the relaxed product.
- CaH₆ starts with vacancies 2 and 9. The first 185 GPa edge path had only
  a 12 meV barrier. An inversion across the H₄ square tested sites 2 and
  4. Unstable endpoints required a displacement along the softest mode,
  relaxation and a new unit-cell product from x/y exchange. In the
  27-atom cell the 2 ↔ 9 bands failed the CI force criterion in both
  directions, including a reverse run with variable springs. The accepted
  9 → 10 pair uses y/z exchange. The initial positive xy shear gave only
  41.34 meV. The accepted negative xy shear starts from the relaxed
  unit-cell pair and re-relaxes both endpoints.
- LaH₁₀ uses cage sites 3 and 4 at 165 GPa and in the doubled cell.
  The corresponding 195 and 225 GPa unit-cell paths fell below 50 meV.
  For those pressures the accepted pairs connect the tetrahedral and cage
  sublattices at sites 1 and 3, ordered by increasing endpoint energy.
  The screening step used the La site to remove a large rigid drift in
  the original 225 GPa pair before choosing a periodic winding.

The acceptance rules require a distinct fixed-cell pair, endpoint forces
below 0.001 eV/Å, positive internal curvatures, a converged interior peak
at least 50 meV above A, a bend over 0.01 Å and a straight-path maximum
normal force over 0.05 eV/Å. These checks select challenging cases, so
averages characterize this small screened set. They do not estimate the
frequency of such hops in the bulk material. The seven-image barrier is
the highest sampled energy above A even for asymmetric or multipeak bands.
Across all 13 accepted cases, barriers span 59.77–203.51 meV. Seven
exceed 100 meV. The large bends in the 140 GPa H₃S and 150 GPa CaH₆
training paths involve collective motion. A converged discrete band
does not establish uniqueness or rule out lower pathways.

### Model and measurements

The v0.2.0 option `chord_conditioned=True` keeps a fixed site assignment and
periodic winding through the trajectory. It scales the learned polar residual
by the full chord length per interval and predicts an invariant per-site
response to the transverse force at the straight midpoint. The response has
a bounded amplitude and a sin² envelope. Each deterministic seven-image band
costs eight frozen force evaluations, including that extra midpoint query.
Zero-shot means zero NEB iterations and no parameter adaptation.

Stage 1 uses an independently force-perturbed crossing with 0.003 Å Gaussian
jitter per pair and 240 asymmetric INTACT Adam updates. Stage 2 uses the
six endpoint pairs for 12 Adam updates on a log-scaled
`variational_mep_loss`. Recomputing the frozen SCF graphs during backward
limits GPU memory. The scalar heads receive 500 calibration updates on the
six generated training bands. The target for q is fractional progress along
a path. A dynamical committor would require an ensemble of trajectories.
Polar effective rank uses the uncentered feature Gram matrix. The reported
multipole norm measures the change from the preceding image to the peak.

### Checkpoint and provenance

The [shared operator](checkpoints/PxD-TransJEPA-HydOOD-v0.2.0.pt) has
35,520 parameters and occupies 157,843 bytes. Job 327966 on an NVIDIA L40
trained it in 573.0 s with seed 8120, PyTorch 2.5.1+cu121 and ASE 3.28.0.
The 240 frozen force calls comprise 12 for the endpoints, 60 for the
crossings, 132 for variational training including backward replay and 36
for scalar calibration. The resulting 10.32 meV calibration MAE measures
agreement with the operator's own training rollouts. Held-out barrier
errors below use the peak of the generated path on the frozen potential.

| Artifact | SHA-256 |
|---|---|
| PxD-TransJEPA-HydOOD-v0.2.0.pt | `0df5da5e780f024c4916668aba08c15febdf73c8010f721604fe40a2bdb9c915` |
| Frozen best_joint.pt | `a98074e952805be27508881b45f423751ecfef27e103699831dfddf9e0eb42f2` |
| omat24_gradient.pt | `1c4b9139c1a14094ed724c3addd584ce07afaf0032e1ec77490d2c60ed8b8a2b` |
| eden-readout.yaml | `f125b1452e740f4556c62f7d7af8a4e7afeb10d25e88c51b6a7ffcd4298d80ab` |
| PxD-World v0.3.0 source archive, world020.tar.gz | `92b5db13a5031a9b128c66dd88c939310864e0f0022ce64ff25ae9171838fba2` |

The remote benchmark root retains the source archive. The adjacent local
PxD-World checkout changed during the run in `model.py`, `trainer.py` and
`variational_scf.py`. All cluster phases use the initial snapshot in
[the file manifest](benchmarks/hyd81_ood_vasp/oracle_sources.json).
The [training log](benchmarks/hyd81_ood_vasp/training.json) records the
configuration, six input hashes, epoch losses and cost. The
[path archive](benchmarks/hyd81_ood_vasp/hyd81_ood_results.json)
includes both endpoints, spectra, coordinates, energies, forces and all
per-case measurements. [Screening records](benchmarks/hyd81_ood_vasp/screening.json)
retain excluded trials. The [VASP audit](benchmarks/hyd81_ood_vasp/vasp_saddle_chgcar_audit.json)
contains input and output hashes, meshes, raw energies, forces, grid
integrals and paired errors.

### Reference geometry and costs

ASE relaxes unconstrained endpoints and aligns same-species sites with
periodic minimum images. Negative internal modes trigger symmetry breaking
and re-relaxation. The stability check uses one-sided Cartesian force
differences with a 0.0015 Å step, widened to 0.006 Å for H₃S after mode
descent because of FP32 sensitivity. Symmetry-equivalent columns use site
tolerances of 0.0005 Å or 0.000001 Å as recorded per pair. The check
symmetrizes the Hessian and projects out all three rigid translations.
Small positive curvatures depend on the stencil and neighbor shells.
The archive includes the unsymmetrized matrix's maximum skew as a diagnostic.
These numerical checks concern the frozen potential only.
The variational loss uses the mass-centered chain. Path comparisons
remove the unweighted mean translation from each image.
For density subtraction each frame shares the reactant's center of mass.

Reference bands start from the straight chord and use ASE climbing-image
NEB with improved tangents and an initial spring constant of 3 eV/Å².
BFGS uses an initial curvature of 12 eV/Å² and a maximum step of 0.05 Å.
For difficult bands a damped Anderson solver mixes the last 12 displacement
and force differences, limiting each step to 0.045 Å. From a fresh band
this solver enables climbing when the residual drops below 0.08 eV/Å
or after 24 steps. The 0.005 eV/Å stopping test includes the climber.
Linear and periodic IDPP paths have zero physical NEB steps. IDPP
optimizes an auxiliary distance objective. The three-step polish totals
include inference and an independent ASE re-evaluation. Timings include CUDA
synchronization, host overhead and force calculations, excluding queue time,
model loading, warmup, endpoint preparation and training. GPU sharing and
node variation can affect wall times. Each comparison counts the run that
produced its archived band. For CaH₆ at 150 GPa the reference includes
180 BFGS steps followed by 5 Anderson steps and the force calls to restart.
Screening attempts and a repeat after a metadata write failure are outside
these comparison costs.

### How to interpret the VASP checks

Each material uses four fixed geometries. A is the frozen-model reactant,
the linear frame is the arithmetic midpoint, and the other two frames are
the maxima on the zero-shot and converged frozen-model paths. The VASP
differences are **single-point energy offsets**. A fully relaxed DFT barrier
or first-order DFT saddle would require additional calculations. The force
norms help assess how far each frame is from DFT stationarity.

Hard-PAW sets are S_h/H_h, Ca_sv/H_h and La/H_h. The three stored reference
directories have no `KPOINTS` file. Their original `INCAR` files use
`KSPACING=0.200` and `KGAMMA=.TRUE.`. The audit checks the resulting mesh
against the pristine OUTCAR for every frame, allowing the irreducible count
to change with symmetry. SCF uses `ENCUT=650`, `EDIFF=1E-7`, `PREC=Accurate`,
`ISMEAR=1`, `SIGMA=0.20`, `NSW=0`, `IBRION=-1`, `LCHARG=.TRUE.` and
`LWAVE=.FALSE.`. The reactant determines NGXF, NGYF and NGZF for each
material. Every subsequent calculation fixes all three values.
The resulting Γ-centered meshes are 11³ for H₃S, 9³ for CaH₆ and 11³
for LaH₁₀. Three preliminary H₃S single points on the first screened
pair were excluded after the endpoint curvature check. Their replacements
use the re-relaxed pair. Only the twelve matched frames enter the audit.

The VASP deformation density is $d=\rho_{\rm CHGCAR}-\rho_{\rm SAD}$,
with a geometry-specific PAW superposition from `pxd_epc.vasp_io`.
`PxDWorldModel.predict_grid_density` predicts $\hat d$ on every voxel.
For $L(f)=V\,\mathrm{mean}(|f|)$ and $\Delta f=f(R)-f(A)$, the columns
in percent are $100L(\hat d-d)/N_e$,
$100L(\Delta \hat d-\Delta d)/N_e$ and
$100L(\Delta \hat d-\Delta d)/L(\Delta d)$.
The last column uses $L(\Delta \rho_{\rm CHGCAR})$ as denominator instead.
Adding identical SAD fields to both sides cancels them from the error
numerator. Paired values are undefined for A. The audit checks atom order
and periodic positions against the six-decimal CHGCAR header to within
half the last printed decimal. It uses full-precision POSCAR coordinates
for both SAD and the model. Each density prediction uses only the structure
and the frozen SCF coefficients. The comparison is at matching geometries,
so it measures the density model's error separately from the path error.

At the predicted peaks, VASP force norms fall relative to the linear
midpoint for all three compounds, but remain above the norms at the
CI-NEB geometries. The respective TransJEPA excesses over the CI-NEB
single points are **29.31, 146.19 and 12.44 meV** in TOTEN for H₃S,
CaH₆ and LaH₁₀. CaH₆ is the largest discrepancy. The 0.67–1.11% density
errors at those predicted peaks use the entire valence count. The much
smaller deformation change is harder to resolve, with 22.99–37.20%
relative errors.

<!-- hyd81-results -->
### Vacancy hops and endpoint stability

The last two columns give the largest displacement from the endpoint chord and the final ASE force maximum, including the climbing image. The minimum curvature is the lowest internal Cartesian Hessian eigenvalue across both endpoints in eV/Å².

| Case | Atoms | Max endpoint force (eV/Å) | Min curvature | Linear (meV) | CI-NEB (meV) | Bend (Å) | CI force (eV/Å) |
|---|---:|---:|---:|---:|---:|---:|---:|
| H3S_140GPa | 7 | 0.000466 | 0.8351 | 322.11 | 164.06 | 0.9053 | 0.00322 |
| H3S_210GPa | 7 | 0.000623 | 0.1021 | 187.08 | 59.77 | 0.1146 | 0.00162 |
| CaH6_150GPa | 13 | 0.000499 | 0.0885 | 756.71 | 119.32 | 0.6966 | 0.00332 |
| CaH6_215GPa | 13 | 0.000508 | 0.9707 | 351.51 | 66.95 | 0.3326 | 0.00291 |
| LaH10_165GPa | 10 | 0.000787 | 0.4621 | 612.85 | 203.51 | 0.3153 | 0.00415 |
| LaH10_225GPa | 10 | 0.000749 | 0.0337 | 193.95 | 150.07 | 0.1259 | 0.00423 |
| H3S_175GPa | 7 | 0.000608 | 0.5600 | 216.87 | 125.24 | 0.1345 | 0.00499 |
| CaH6_185GPa | 13 | 0.000623 | 0.7224 | 545.67 | 62.93 | 0.5239 | 0.00378 |
| LaH10_195GPa | 10 | 0.00073 | 0.1231 | 193.42 | 158.05 | 0.0882 | 0.00288 |
| H3S_175GPa_sc2x1x1 | 15 | 0.000469 | 0.3715 | 212.69 | 179.28 | 0.0695 | 0.00479 |
| CaH6_185GPa_sc2x1x1 | 27 | 0.000785 | 0.1849 | 112.02 | 78.21 | 0.0634 | 0.00455 |
| LaH10_195GPa_sc2x1x1 | 21 | 0.000786 | 0.4165 | 523.06 | 98.80 | 0.3213 | 0.00447 |
| CaH6_185GPa_sheared | 13 | 0.000655 | 0.5574 | 591.83 | 97.07 | 0.4950 | 0.00455 |

### Path accuracy

Barriers use the highest sampled energy relative to the reactant. Absolute errors and peak RMSDs use the converged CI-NEB band as reference. RMSD removes uniform translation in a common atom order and periodic winding. Bend is the largest atomic deviation from the endpoint chord after translation removal. Normal force statistics cover per-atom vector norms over all interior images, including the peak, using improved tangents.

| Case | Method | Barrier (meV) | Abs. error (meV) | RMSD (Å) | Max F⊥ (eV/Å) | RMS F⊥ (eV/Å) | Bend (Å) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Split 1 mean** | Linear | 318.65 | 203.25 | 0.10034 | 1.12600 | 0.43375 | 0.00000 |
| **Split 1 mean** | IDPP | 277.76 | 162.35 | 0.09694 | 0.96557 | 0.39322 | 0.01693 |
| **Split 1 mean** | TransJEPA | 218.15 | 102.75 | 0.08693 | 0.54441 | 0.22392 | 0.04622 |
| **Split 1 mean** | TransJEPA + CI | 158.13 | 42.73 | 0.05326 | 0.27669 | 0.10009 | 0.11853 |
| **Split 1 mean** | ASE CI-NEB | 115.41 | 0.00 | 0.00000 | 0.00387 | 0.00127 | 0.24887 |
| **Split 2 mean** | Linear | 359.90 | 246.56 | 0.08225 | 0.91801 | 0.32131 | 0.00000 |
| **Split 2 mean** | IDPP | 336.62 | 223.28 | 0.07932 | 0.79137 | 0.29071 | 0.03904 |
| **Split 2 mean** | TransJEPA | 244.50 | 131.17 | 0.07049 | 0.52401 | 0.19715 | 0.04028 |
| **Split 2 mean** | TransJEPA + CI | 151.03 | 37.69 | 0.04551 | 0.26341 | 0.08381 | 0.10963 |
| **Split 2 mean** | ASE CI-NEB | 113.34 | 0.00 | 0.00000 | 0.00413 | 0.00147 | 0.23729 |
| H3S_175GPa | Linear | 216.87 | 91.63 | 0.07644 | 1.50021 | 0.58691 | 0.00000 |
| H3S_175GPa | IDPP | 216.87 | 91.63 | 0.07644 | 1.50021 | 0.58691 | 0.00000 |
| H3S_175GPa | TransJEPA | 157.49 | 32.26 | 0.06739 | 0.61101 | 0.22288 | 0.04748 |
| H3S_175GPa | TransJEPA + CI | 133.15 | 7.92 | 0.03521 | 0.28163 | 0.09899 | 0.07544 |
| H3S_175GPa | ASE CI-NEB | 125.24 | 0.00 | 0.00000 | 0.00497 | 0.00165 | 0.13449 |
| CaH6_185GPa | Linear | 545.67 | 482.74 | 0.15364 | 1.51835 | 0.52135 | 0.00000 |
| CaH6_185GPa | IDPP | 425.89 | 362.96 | 0.14309 | 1.03844 | 0.40556 | 0.04166 |
| CaH6_185GPa | TransJEPA | 319.87 | 256.94 | 0.12987 | 0.77173 | 0.31512 | 0.07363 |
| CaH6_185GPa | TransJEPA + CI | 177.94 | 115.02 | 0.08250 | 0.36373 | 0.13469 | 0.20468 |
| CaH6_185GPa | ASE CI-NEB | 62.93 | 0.00 | 0.00000 | 0.00378 | 0.00103 | 0.52394 |
| LaH10_195GPa | Linear | 193.42 | 35.36 | 0.07096 | 0.35943 | 0.19300 | 0.00000 |
| LaH10_195GPa | IDPP | 190.51 | 32.45 | 0.07130 | 0.35808 | 0.18720 | 0.00914 |
| LaH10_195GPa | TransJEPA | 177.10 | 19.04 | 0.06352 | 0.25049 | 0.13375 | 0.01755 |
| LaH10_195GPa | TransJEPA + CI | 163.30 | 5.25 | 0.04206 | 0.18470 | 0.06660 | 0.07547 |
| LaH10_195GPa | ASE CI-NEB | 158.05 | 0.00 | 0.00000 | 0.00287 | 0.00111 | 0.08819 |
| H3S_175GPa_sc2x1x1 | Linear | 212.69 | 33.42 | 0.02938 | 0.81232 | 0.25551 | 0.00000 |
| H3S_175GPa_sc2x1x1 | IDPP | 212.70 | 33.42 | 0.02938 | 0.81232 | 0.25551 | 0.00000 |
| H3S_175GPa_sc2x1x1 | TransJEPA | 190.61 | 11.34 | 0.02528 | 0.33909 | 0.11218 | 0.02466 |
| H3S_175GPa_sc2x1x1 | TransJEPA + CI | 182.35 | 3.08 | 0.01460 | 0.16713 | 0.05583 | 0.04508 |
| H3S_175GPa_sc2x1x1 | ASE CI-NEB | 179.28 | 0.00 | 0.00000 | 0.00481 | 0.00086 | 0.06949 |
| CaH6_185GPa_sc2x1x1 | Linear | 112.02 | 33.81 | 0.02650 | 0.44574 | 0.12699 | 0.00000 |
| CaH6_185GPa_sc2x1x1 | IDPP | 112.02 | 33.81 | 0.02650 | 0.44574 | 0.12699 | 0.00000 |
| CaH6_185GPa_sc2x1x1 | TransJEPA | 93.44 | 15.23 | 0.02259 | 0.22722 | 0.08213 | 0.01606 |
| CaH6_185GPa_sc2x1x1 | TransJEPA + CI | 80.98 | 2.77 | 0.01567 | 0.24297 | 0.04361 | 0.03677 |
| CaH6_185GPa_sc2x1x1 | ASE CI-NEB | 78.21 | 0.00 | 0.00000 | 0.00361 | 0.00165 | 0.06341 |
| LaH10_195GPa_sc2x1x1 | Linear | 523.06 | 424.26 | 0.11935 | 1.00983 | 0.39376 | 0.00000 |
| LaH10_195GPa_sc2x1x1 | IDPP | 560.85 | 462.05 | 0.11903 | 0.91214 | 0.39357 | 0.10528 |
| LaH10_195GPa_sc2x1x1 | TransJEPA | 322.24 | 223.43 | 0.10474 | 0.68284 | 0.27159 | 0.05173 |
| LaH10_195GPa_sc2x1x1 | TransJEPA + CI | 147.72 | 48.92 | 0.07231 | 0.26948 | 0.09888 | 0.14622 |
| LaH10_195GPa_sc2x1x1 | ASE CI-NEB | 98.80 | 0.00 | 0.00000 | 0.00384 | 0.00141 | 0.32129 |
| CaH6_185GPa_sheared | Linear | 591.83 | 494.76 | 0.15377 | 1.40413 | 0.50896 | 0.00000 |
| CaH6_185GPa_sheared | IDPP | 460.89 | 363.82 | 0.14239 | 0.99528 | 0.38676 | 0.05088 |
| CaH6_185GPa_sheared | TransJEPA | 371.73 | 274.66 | 0.12937 | 0.84691 | 0.32270 | 0.06870 |
| CaH6_185GPa_sheared | TransJEPA + CI | 193.07 | 95.99 | 0.07947 | 0.37405 | 0.13691 | 0.21043 |
| CaH6_185GPa_sheared | ASE CI-NEB | 97.07 | 0.00 | 0.00000 | 0.00427 | 0.00195 | 0.49498 |

### Cost per transition

Each speedup divides the reference cost by the method cost for that transition. Split rows average the individual measurements and ratios with equal weight per transition.

| Case | Method | NEB steps | Force calls | Wall ms | Calls × | Time × |
|---|---|---:|---:|---:|---:|---:|
| **Split 1 mean** | Linear | 0 | 7 | 9787.1 | 40.05 | 24.13 |
| **Split 1 mean** | IDPP | 0 | 7 | 9710.8 | 40.05 | 24.59 |
| **Split 1 mean** | TransJEPA | 0 | 8 | 14985.7 | 35.04 | 15.10 |
| **Split 1 mean** | TransJEPA + CI | 3 | 30 | 45248.7 | 9.34 | 5.02 |
| **Split 1 mean** | ASE CI-NEB | 54.67 | 280.33 | 228655.1 | 1.00 | 1.00 |
| **Split 2 mean** | Linear | 0 | 7 | 10048.9 | 19.39 | 20.76 |
| **Split 2 mean** | IDPP | 0 | 7 | 10037.8 | 19.39 | 21.14 |
| **Split 2 mean** | TransJEPA | 0 | 8 | 14682.6 | 16.97 | 13.80 |
| **Split 2 mean** | TransJEPA + CI | 3 | 30 | 46630.7 | 4.53 | 4.32 |
| **Split 2 mean** | ASE CI-NEB | 25.75 | 135.75 | 195705.2 | 1.00 | 1.00 |
| H3S_175GPa | Linear | 0 | 7 | 8998.0 | 60.29 | 38.54 |
| H3S_175GPa | IDPP | 0 | 7 | 8649.7 | 60.29 | 40.09 |
| H3S_175GPa | TransJEPA | 0 | 8 | 21252.4 | 52.75 | 16.32 |
| H3S_175GPa | TransJEPA + CI | 3 | 30 | 48438.9 | 14.07 | 7.16 |
| H3S_175GPa | ASE CI-NEB | 83 | 422 | 346770.4 | 1.00 | 1.00 |
| CaH6_185GPa | Linear | 0 | 7 | 10494.2 | 22.43 | 8.26 |
| CaH6_185GPa | IDPP | 0 | 7 | 10572.8 | 22.43 | 8.20 |
| CaH6_185GPa | TransJEPA | 0 | 8 | 12150.3 | 19.62 | 7.14 |
| CaH6_185GPa | TransJEPA + CI | 3 | 30 | 45177.3 | 5.23 | 1.92 |
| CaH6_185GPa | ASE CI-NEB | 30 | 157 | 86705.1 | 1.00 | 1.00 |
| LaH10_195GPa | Linear | 0 | 7 | 9869.2 | 37.43 | 25.58 |
| LaH10_195GPa | IDPP | 0 | 7 | 9909.8 | 37.43 | 25.48 |
| LaH10_195GPa | TransJEPA | 0 | 8 | 11554.3 | 32.75 | 21.85 |
| LaH10_195GPa | TransJEPA + CI | 3 | 30 | 42129.9 | 8.73 | 5.99 |
| LaH10_195GPa | ASE CI-NEB | 51 | 262 | 252489.8 | 1.00 | 1.00 |
| H3S_175GPa_sc2x1x1 | Linear | 0 | 7 | 7945.9 | 23.14 | 32.14 |
| H3S_175GPa_sc2x1x1 | IDPP | 0 | 7 | 7482.5 | 23.14 | 34.13 |
| H3S_175GPa_sc2x1x1 | TransJEPA | 0 | 8 | 20364.8 | 20.25 | 12.54 |
| H3S_175GPa_sc2x1x1 | TransJEPA + CI | 3 | 30 | 44636.4 | 5.40 | 5.72 |
| H3S_175GPa_sc2x1x1 | ASE CI-NEB | 31 | 162 | 255352.0 | 1.00 | 1.00 |
| CaH6_185GPa_sc2x1x1 | Linear | 0 | 7 | 11742.7 | 13.14 | 13.86 |
| CaH6_185GPa_sc2x1x1 | IDPP | 0 | 7 | 11866.1 | 13.14 | 13.71 |
| CaH6_185GPa_sc2x1x1 | TransJEPA | 0 | 8 | 14098.6 | 11.50 | 11.54 |
| CaH6_185GPa_sc2x1x1 | TransJEPA + CI | 3 | 30 | 52159.6 | 3.07 | 3.12 |
| CaH6_185GPa_sc2x1x1 | ASE CI-NEB | 17 | 92 | 162726.3 | 1.00 | 1.00 |
| LaH10_195GPa_sc2x1x1 | Linear | 0 | 7 | 13264.4 | 21.00 | 16.00 |
| LaH10_195GPa_sc2x1x1 | IDPP | 0 | 7 | 13566.5 | 21.00 | 15.64 |
| LaH10_195GPa_sc2x1x1 | TransJEPA | 0 | 8 | 15537.8 | 18.38 | 13.66 |
| LaH10_195GPa_sc2x1x1 | TransJEPA + CI | 3 | 30 | 57510.9 | 4.90 | 3.69 |
| LaH10_195GPa_sc2x1x1 | ASE CI-NEB | 28 | 147 | 212174.8 | 1.00 | 1.00 |
| CaH6_185GPa_sheared | Linear | 0 | 7 | 7242.5 | 20.29 | 21.07 |
| CaH6_185GPa_sheared | IDPP | 0 | 7 | 7236.2 | 20.29 | 21.08 |
| CaH6_185GPa_sheared | TransJEPA | 0 | 8 | 8729.1 | 17.75 | 17.48 |
| CaH6_185GPa_sheared | TransJEPA + CI | 3 | 30 | 32215.7 | 4.73 | 4.74 |
| CaH6_185GPa_sheared | ASE CI-NEB | 27 | 142 | 152567.6 | 1.00 | 1.00 |

### Zero-shot operator diagnostics

The barrier head reads the initial query. The progress proxy q is evaluated at the zero-shot energy peak. Monotonicity is the fraction of adjacent increments that are nonnegative.

| Case | Barrier head (meV) | Nondecreasing fraction | q at peak | Polar effective rank | ‖Δc*‖ at peak |
|---|---:|---:|---:|---:|---:|
| **Split 1 mean** | 237.18 | 1.0000 | 0.5203 | 8.5190 | 0.028046 |
| **Split 2 mean** | 456.10 | 1.0000 | 0.4318 | 8.7158 | 0.030186 |
| H3S_175GPa | 94.93 | 1.0000 | 0.4755 | 8.0471 | 0.035543 |
| CaH6_185GPa | 250.44 | 1.0000 | 0.5071 | 8.4285 | 0.024308 |
| LaH10_195GPa | 366.17 | 1.0000 | 0.5783 | 9.0814 | 0.024286 |
| H3S_175GPa_sc2x1x1 | 79.26 | 1.0000 | 0.5617 | 8.3687 | 0.030821 |
| CaH6_185GPa_sc2x1x1 | 176.17 | 1.0000 | 0.4992 | 7.3859 | 0.024202 |
| LaH10_195GPa_sc2x1x1 | 1291.03 | 1.0000 | 0.2339 | 10.7793 | 0.039996 |
| CaH6_185GPa_sheared | 277.93 | 1.0000 | 0.4322 | 8.3291 | 0.025726 |

### VASP 6.3.2 single points

Energies are frame minus reactant at fixed lattice. The force norm is over all 3N Cartesian components. The last column is the largest individual atomic norm.

| Case | Frame | ΔTOTEN (meV) | ΔE(σ→0) (meV) | ‖F‖ (eV/Å) | Max F (eV/Å) |
|---|---|---:|---:|---:|---:|
| H3S_175GPa | A | 0.00 | 0.00 | 0.1070 | 0.0552 |
| H3S_175GPa | Linear midpoint | 211.80 | 211.42 | 1.9405 | 1.4404 |
| H3S_175GPa | TransJEPA | 158.97 | 158.64 | 0.7050 | 0.4823 |
| H3S_175GPa | CI-NEB | 129.66 | 129.27 | 0.1772 | 0.0767 |
| CaH6_185GPa | A | 0.00 | 0.00 | 0.2064 | 0.1100 |
| CaH6_185GPa | Linear midpoint | 474.46 | 472.87 | 2.5557 | 1.5787 |
| CaH6_185GPa | TransJEPA | 251.01 | 250.05 | 1.2774 | 0.7285 |
| CaH6_185GPa | CI-NEB | 104.82 | 105.29 | 0.3161 | 0.1649 |
| LaH10_195GPa | A | 0.00 | 0.00 | 0.2675 | 0.1161 |
| LaH10_195GPa | Linear midpoint | 207.55 | 207.14 | 0.8169 | 0.3986 |
| LaH10_195GPa | TransJEPA | 198.54 | 198.13 | 0.4485 | 0.2023 |
| LaH10_195GPa | CI-NEB | 186.10 | 185.54 | 0.2117 | 0.0893 |

### Full-grid CHGCAR comparison

| Case | Frame | Grid | Nₑ | Eρ (%) | EΔ,Nₑ (%) | EΔ,rel (%) | EΔ,rel total (%) |
|---|---|---|---:|---:|---:|---:|---:|
| H3S_175GPa | A | 56×56×56 | 17 | 1.169 | — | — | — |
| H3S_175GPa | Linear midpoint | 56×56×56 | 17 | 1.108 | 1.190 | 39.338 | 14.078 |
| H3S_175GPa | TransJEPA | 56×56×56 | 17 | 1.106 | 1.166 | 37.204 | 11.798 |
| H3S_175GPa | CI-NEB | 56×56×56 | 17 | 1.059 | 1.217 | 34.023 | 10.250 |
| CaH6_185GPa | A | 60×60×60 | 31 | 0.750 | — | — | — |
| CaH6_185GPa | Linear midpoint | 60×60×60 | 31 | 0.761 | 0.775 | 28.241 | 9.389 |
| CaH6_185GPa | TransJEPA | 60×60×60 | 31 | 0.667 | 0.721 | 25.019 | 8.214 |
| CaH6_185GPa | CI-NEB | 60×60×60 | 31 | 0.739 | 0.858 | 18.316 | 6.772 |
| LaH10_195GPa | A | 60×60×60 | 20 | 1.096 | — | — | — |
| LaH10_195GPa | Linear midpoint | 60×60×60 | 20 | 1.055 | 0.921 | 25.063 | 9.825 |
| LaH10_195GPa | TransJEPA | 60×60×60 | 20 | 1.087 | 1.105 | 22.987 | 9.221 |
| LaH10_195GPa | CI-NEB | 60×60×60 | 20 | 1.144 | 1.026 | 28.737 | 11.545 |
<!-- /hyd81-results -->

### Reproduction on SDIAT

Stage this checkout as `PxD-TransJEPA` and the upstream v0.3.0 source as
`PxD-World/src` inside the benchmark root. Use the licensed reference data
already present on SDIAT. All commands below submit compute-node jobs.
Run each submission separately, waiting for completion before proceeding.
Use a clean staging area for a fresh run. The archived root is
`/path/to/hpc_home/running/PxD_TransJEPA_v020`. The `restore` phase refuses to
overwrite existing work. It extracts the accepted endpoint coordinates and
stability records, verifying their hashes, without extracting any reference
paths. The separate training process opens only six endpoint files and
the matching pristine cells. To evaluate the supplied checkpoint, omit the
training command and retain `training.json`. Use `--cases` and `--frames`
for VASP subsets. The final density audit expects all twelve outputs.

```bash
source /opt/jhinno/unischeduler/etc/profile.unischeduler
# Start in the fresh staging area containing PxD-TransJEPA and PxD-World.
export HYD81_ROOT="$PWD"
scripts="$PWD/PxD-TransJEPA/benchmarks/hyd81_ood_vasp"
submit_hyd81() {
  local ranks="$1" script="$2" phase="$3"
  shift 3
  jsub -q gpu -n "$ranks" -R "span[hosts=1]" -gpgpu "1 gmem=42000" \
    -J "hyd_$phase" -o "$PWD/$phase.%J.out" -e "$PWD/$phase.%J.err" \
    bash "$scripts/$script" "$phase" "$@"
}
submit_hyd81 8 gpu_job.sh restore
submit_hyd81 8 gpu_job.sh preflight H3S_140GPa H3S_210GPa CaH6_215GPa CaH6_185GPa LaH10_165GPa LaH10_195GPa
submit_hyd81 8 gpu_job.sh preflight CaH6_150GPa
# Only if that BFGS run has a residual at or above 0.005 eV/Å
submit_hyd81 8 gpu_job.sh continue CaH6_150GPa
submit_hyd81 8 gpu_job.sh staged H3S_175GPa LaH10_225GPa H3S_175GPa_sc2x1x1 CaH6_185GPa_sc2x1x1 LaH10_195GPa_sc2x1x1 CaH6_185GPa_sheared
submit_hyd81 8 gpu_job.sh train
submit_hyd81 8 gpu_job.sh evaluate
submit_hyd81 8 gpu_job.sh archive
submit_hyd81 16 vasp_job.sh vasp
submit_hyd81 8 vasp_job.sh density
```

The [benchmark driver](benchmarks/hyd81_ood_vasp/run_hyd81_ood_gpu_bench.py)
also supports fresh screening. Run `endpoints` and `stability` in an empty
workspace in place of `restore`. The initial stability pass saves spectra
and flags negative modes as failures. Use `stabilize` to descend those
modes in H₃S and CaH₆, `clathrate` for the alternative LaH₁₀ pairs,
`transverse` for the doubled H₃S and CaH₆ cases, and `supercells CaH6_185GPa_sheared`
after stabilizing the CaH₆ unit cell. A fresh search can find different
minima, image spacings and iteration counts. The archived coordinates
fix the site assignment and periodic winding for comparison.

After syncing the archives and operator, run
`python -m benchmarks.hyd81_ood_vasp.report --update-readme` from the project
root to check the archived results and regenerate the tables. The large
oracle weights, PAW files and raw electronic grids stay on the cluster.

## Periodic interstitial benchmark

[The driver](benchmarks/run_hydride_proton_hop_bench.py) uses a 2.95 Å bcc
Ti₂H cell and symmetry-related tetrahedral H sites. Both Ti atoms can move.
The frozen standalone SCF potential has seed 1 and nonzero multipole drive
0.1. The operator has seed 42. A root solve for the symmetry-allowed host
shift gives an endpoint maximum force of $1.87\times10^{-9}$ eV/Å.
The full Hessian has three acoustic modes and six positive modes there.
At the reference saddle it has three acoustic modes, one negative eigenvalue
($-0.07274666$ eV/Å²), and five positive modes.

Two training crossings use transverse force kicks plus 0.003 Å Gaussian
perturbations. Training uses 240 paired Adam updates, endpoint-only L-BFGS
and 350 scalar-head calibration updates on the cached noisy crossings.
The reference band is solved **after** fitting. The benchmark measures
amortization on this same pair. It provides neither a held-out transfer
estimate nor an experimental activation energy.

The recorded run used Windows, Python 3.12.3, PyTorch 2.12.1+cpu, ASE
3.29.0, e3nn 0.4.4, SciPy 1.18.0, NumPy 2.4.4 and PxD-World 0.3.0,
FP64 on one CPU thread. All methods used five images. Times are measured
wall-clock values and will vary. Full precision is in the
[JSON report](benchmarks/proton_hop_benchmark.json).

| Method | Force calls | Wall ms | NEB steps | Barrier meV | Absolute error meV | Max perpendicular force eV/Å | Saddle RMSD Å |
|---|---:|---:|---:|---:|---:|---:|---:|
| Linear | 5 | 1131.04 | 0 | 5.476206 | 1.297143 | 0.019656838 | 0.059347 |
| Search-free | 5 | 1218.20 | 0 | 4.208869 | 0.029805 | 0.007397326 | 0.009585 |
| Search-free + CI polish | 19 | 4525.66 | 3 | 4.215603 | 0.036539 | 0.006294355 | 0.010696 |
| ASE CI-NEB from linear | 71 | 16654.62 | 22 | 4.179064 | 0.000000 | 0.000005764 | 0.000000 |

<details>
<summary>Exact measurements from the recorded run</summary>

```csv
method,force_calls,wall_time_ms,max_perp_force_eV_A,evaluated_barrier_eV,barrier_error_meV,saddle_rmsd_A
linear,5,1131.038699997589,0.01965683783012812,0.005476206320927657,1.2971426227212923,0.0593471527214447
search_free,5,1218.2012999837752,0.0073973259281724275,0.004208868699373647,0.029805001167282352,0.009585253367163897
polished,19,4525.659799983259,0.006294355088670273,0.0042156026888861,0.03653899067973532,0.010696003251987501
reference,71,16654.61840000353,0.000005764010490655481,0.0041790636982063645,0,0
```

The search-free branch gave `committor_monotonicity = 1.0`,
`polar_effective_rank = 3.079309207838398` and
`predicted_barrier_eV = 0.004417731212394795` from the initial query.

</details>

- **Speed.** The ratio is 14.2× by force calls and 13.671483× by time.
  Linear interpolation is slightly faster at equal cost but has a larger
  barrier error and residual. Training separately used 11 Stage-1 calls
  and 54 Stage-2 calls in 49,300.49 ms. Two additional Hessian
  evaluations validate the stationary points. The one-off training cost
  matters when only a single path is needed.
- **Accuracy.** The measured barrier is $\max_i E_i-E_0$. The auxiliary
  barrier head alone predicted 4.417731212 meV (0.238668 meV error).
  The maximum residual is
  the largest per-atom Euclidean normal force over interior images.
  Saddle RMSD uses periodic, species and COM alignment. ASE BFGS used
  improved tangents, $k=0.1$, initial curvature 1, maximum step 0.05 Å
  and convergence threshold $10^{-5}$ eV/Å. The final reference NEB
  force was $6.69091654\times10^{-6}$ eV/Å. The three-step polish
  includes an independent ASE re-evaluation of the learned band. It
  reduced the residual but slightly increased the barrier error and did
  not converge.
- **Progress.** The raw committor predictions were
  `[0.03582174, 0.27973397, 0.50083181, 0.70805971, 0.99999999997]`.
  Monotonicity was **1.0** (4 of 4 increments). The uncentered polar
  trunk effective rank across the four queries was **3.079309207838398**.
- **Electronic change.** Successive relaxed multipole Frobenius norms
  $\lVert c_i^*-c_{i-1}^*\rVert_F$ were `[0, 0.32773145, 0.34417430, 0.33520340, 0.33220978]`.
  The first frame defines zero. `multipole_from_initial` tracks the
  cumulative difference from the starting state.

## Verification

`python -m pytest -q` runs the real SCF, hard and soft gauge, gradient,
CLI, bifurcation and end-to-end tests. The strict checks include FP64
rotation, inversion, independent site permutations and wraps at $10^{-10}$,
FP32 at $10^{-5}$, mass-weighted acoustic residual below $10^{-12}$,
a bitwise oracle fingerprint after both stages, and finite differences
of the relaxed coordinate response. The separate C₂ test uses a rigid
periodic cage and checks the H-subspace saddle Hessian and both sampled
bypasses. The end-to-end test trains again and runs a fresh reference
without reading the saved report.

The Hyd81 archive test loads the FP32 operator on CPU, verifies the input
and checkpoint hashes, reconstructs the 13 ASE climbing-image force
residuals from saved forces and positions, recomputes the seven held-out
comparisons and checks all twelve VASP geometries, energy differences
and grid error normalizations. It also tests an isolated endpoint replay.
Regenerating raw SCF and DFT data requires the compute-node jobs above.

[MIT license](LICENSE)
