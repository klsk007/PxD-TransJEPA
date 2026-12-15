# PxD-TransJEPA

**Version 0.1.0** learns periodic crystal transition paths on a frozen
[PxD-World](https://github.com/klsk007/PxD-World) potential. Given two ASE
structures, it generates a band of images, evaluates its energy barrier, and
tracks electronic redistribution. The same operator can sample several
symmetry-breaking paths or initialize an ASE climbing-image NEB refinement.

On the supplied periodic Ti₂H problem the learned band took **5 force calls**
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
The Hyd81 metadata was inspected here, but its external runtime was unavailable.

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

[MIT license](LICENSE)
