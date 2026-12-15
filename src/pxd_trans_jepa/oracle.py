"""Read-only PxD-World adapter with optional live electronic response.

Geometry is Cartesian (Å), energies are in eV, forces in eV/Å and Cauchy
stress in eV/Å³. The bridge's harmonic blocks retain *its* cyclic basis.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path

import torch
from ase import Atoms
from ase.data import atomic_masses
from torch import Tensor, nn

from pxd_epc.graph import DifferentiableCrystalGraph, build_crystal_graph, find_periodic_neighbors
from pxd_world import PxDEPCConfig, PxDEPCModel, PxDWorldModel, VariationalSCFConfig


@dataclass
class _MassGraph(DifferentiableCrystalGraph):
    """Carry isotope masses between successive differentiable evaluations."""

    masses: Tensor

    def to(self, device=None, dtype=None) -> _MassGraph:
        graph = super().to(device=device, dtype=dtype)
        return _MassGraph(**vars(graph), masses=self.masses.to(graph.pos))


def _autograd_tensor(t: Tensor) -> Tensor:
    # A graph built inside inference_mode can contain integer indices that
    # cannot be saved for a subsequent force backward, even under enable_grad.
    return t.clone() if torch.is_inference(t) else t


@dataclass(frozen=True)
class ElectroAtomicState:
    """One crystal. `edge_vec` points from center to periodic neighbor.

    `h_1`, `coeff` and `delta_coeff_scf` use PxD's (y,z,x) harmonic
    frame. All explicit three-vectors use Cartesian (x,y,z). For EPC the
    SCF shift is zero and convergence diagnostics are absent.
    """

    pos: Tensor
    cell: Tensor
    z: Tensor
    masses: Tensor
    pbc: Tensor
    energy: Tensor
    forces: Tensor | None
    stress: Tensor | None
    s_1: Tensor
    h_1: Tensor
    coeff: Tensor
    delta_coeff_scf: Tensor
    charges: Tensor
    dipoles_cart: Tensor
    phi: Tensor
    field_cart: Tensor
    k_tf: Tensor
    edge_index: Tensor
    edge_vec: Tensor
    cutoff: float
    scf_iters: int | None = None
    scf_residual_rms: Tensor | None = None

    def graph_at(self, pos: Tensor, cell: Tensor | None = None) -> DifferentiableCrystalGraph:
        """Rebuild discrete connectivity, preserving both coordinate graphs.

        Passing `pos @ (I + eps)` and `cell @ (I + eps)` supports a live
        homogeneous strain. No coordinates are wrapped back into the cell.
        """
        cell = self.cell if cell is None else cell
        if pos.shape != self.pos.shape or cell.shape != (3, 3):
            raise ValueError("Expected (N, 3) positions and a (3, 3) cell")
        if not (torch.isfinite(pos).all() and torch.isfinite(cell).all()):
            raise ValueError("Nonfinite atomic positions or cell")
        if cell.detach().det().abs() < 1e-10:
            raise ValueError("A nonsingular 3D cell is required")
        edge, shifts = find_periodic_neighbors(
            pos.detach().cpu().numpy(), cell.detach().cpu().numpy(), self.cutoff
        )
        return _MassGraph(
            self.z,
            pos,
            cell,
            torch.as_tensor(edge, device=pos.device),
            torch.as_tensor(shifts, dtype=pos.dtype, device=pos.device),
            self.masses,
        )


class FrozenPxDOracle(nn.Module):
    """Take ownership of a variational SCF model or a legacy unrolled EPC model."""

    def __init__(self, model: PxDWorldModel | PxDEPCModel):
        super().__init__()
        if not isinstance(model, (PxDWorldModel, PxDEPCModel)):
            raise TypeError("Expected a PxDWorldModel or PxDEPCModel")
        if isinstance(model, PxDWorldModel) and not model.scf_layer.config.max_scf_iters:
            raise ValueError("A zero-iteration frozen trial does not define a relaxed SCF oracle")
        self.model = model
        self.force_calls = 0
        self.model.zero_grad(set_to_none=True)
        self.model.requires_grad_(False)
        # Fairchem stores these auxiliary modules in plain dictionaries.
        # Module.train() and requires_grad_() don't visit them automatically.
        for name in ("normalizers", "elementrefs"):
            for auxiliary in getattr(model.backbone, name, {}).values():
                if isinstance(auxiliary, nn.Module):
                    auxiliary.zero_grad(set_to_none=True)
                    auxiliary.requires_grad_(False).eval()
        self.eval()

    @classmethod
    def standalone(
        cls,
        seed: int = 0,
        *,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str = "cpu",
        scf_config: VariationalSCFConfig | None = None,
        **epc_kwargs,
    ) -> FrozenPxDOracle:
        """Reproducible untrained standalone backbone, native decoder and real SCF.

        Additional keywords configure PxDEPCConfig. Construction leaves
        the caller's random stream unchanged.
        """
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Use torch.float32 or torch.float64 for PxD-World")
        config = PxDEPCConfig(**epc_kwargs)
        if config.backbone_type != "standalone" or config.decoder_type != "native":
            raise ValueError("standalone() requires the standalone backbone and native decoder")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = PxDWorldModel(config=config, scf_config=scf_config, device="cpu")
        return cls(model.to(device=device, dtype=dtype))

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        kind: str = "scf",
        **kwargs,
    ) -> FrozenPxDOracle:
        """Use upstream validated loading, including EqV3 and Eden provenance.

        Pass `eqv3_checkpoint` and `eden_yaml_path` for Hyd81. Select
        `kind="epc"` explicitly for a checkpoint without SCF weights.
        """
        if kind not in {"scf", "epc"}:
            raise ValueError("kind must be 'scf' or 'epc'")
        model_cls = PxDWorldModel if kind == "scf" else PxDEPCModel
        return cls(model_cls.from_checkpoint(path, **kwargs))

    @property
    def cutoff(self) -> float:
        return self.model.config.cutoff

    @property
    def dtype(self) -> torch.dtype:
        return next(self.model.bridge.parameters()).dtype

    @property
    def device(self) -> torch.device:
        return next(self.model.bridge.parameters()).device

    def train(self, mode: bool = True) -> FrozenPxDOracle:
        """Stay in evaluation mode even when an enclosing trainer calls train()."""
        return super().train(False)

    @torch.inference_mode(False)
    @torch.enable_grad()
    def extract_state(
        self,
        atoms_or_graph: Atoms | DifferentiableCrystalGraph,
        compute_forces: bool = True,
        compute_stress: bool = False,
        create_graph: bool = False,
        external_field: Tensor | None = None,
        *,
        field_ref_pos: Tensor | None = None,
    ) -> ElectroAtomicState:
        """Evaluate one structure and optionally retain the exact force Jacobian.

        The caller-owned, possibly non-leaf graph.pos must remain connected:
        upstream uses its requires_grad flag to request the implicit
        Sternheimer/PCG response, independently of parameter training mode.
        Even detached force evaluation needs first derivatives internally.
        """
        if isinstance(atoms_or_graph, Atoms):
            graph = build_crystal_graph(
                atoms_or_graph, cutoff=self.cutoff, device=self.device, dtype=self.dtype
            )
            masses = graph.pos.new_tensor(atoms_or_graph.get_masses())
        elif isinstance(atoms_or_graph, DifferentiableCrystalGraph):
            graph = atoms_or_graph.to(device=self.device, dtype=self.dtype)
            graph = replace(
                graph, **{f.name: _autograd_tensor(getattr(graph, f.name)) for f in fields(graph)}
            )
            if isinstance(graph, _MassGraph):
                masses = graph.masses
            else:
                masses = graph.pos.new_tensor(atomic_masses)[graph.z]
        else:
            raise TypeError("Expected ASE Atoms or a DifferentiableCrystalGraph")
        if not torch.isfinite(masses).all() or (masses <= 0).any():
            raise ValueError("Masses must be finite and positive")

        if create_graph:
            if not graph.pos.requires_grad:
                graph = replace(graph, pos=graph.pos.detach().clone().requires_grad_())
            if compute_stress and not graph.cell.requires_grad:
                graph = replace(graph, cell=graph.cell.detach().clone().requires_grad_())
        else:
            graph = replace(graph, pos=graph.pos.detach(), cell=graph.cell.detach())
        field_args = {}
        if external_field is not None:
            if not isinstance(self.model, PxDWorldModel):
                raise ValueError("External fields require a variational SCF model")
            field = _autograd_tensor(torch.as_tensor(external_field, device=self.device))
            field_args["external_field"] = field if create_graph else field.detach()
            if field_ref_pos is not None:
                ref = _autograd_tensor(torch.as_tensor(field_ref_pos).to(graph.pos))
                field_args["field_ref_pos"] = ref if create_graph else ref.detach()
        elif field_ref_pos is not None:
            raise ValueError("field_ref_pos requires external_field")

        out = self.model.forward_graph(
            graph, compute_forces=compute_forces, compute_stress=compute_stress, **field_args
        )
        if compute_forces:
            self.force_calls += 1
        if not out.get("scf_converged", True):
            raise RuntimeError(
                "SCF did not converge; refusing a nonstationary electro-atomic state"
            )
        state = ElectroAtomicState(
            pos=graph.pos,
            cell=graph.cell,
            z=graph.z,
            masses=masses,
            pbc=torch.ones(3, dtype=torch.bool, device=self.device),
            energy=out["energy"].reshape(()),
            forces=out.get("forces"),
            stress=out.get("stress_tensor"),
            s_1=out["flow_info"]["s_1"],
            h_1=out["h_1"],
            coeff=out["coeff"],
            delta_coeff_scf=(
                out["delta_coeff_scf"]
                if "delta_coeff_scf" in out
                else torch.zeros_like(out["coeff"])
            ),
            charges=out["charges"],
            dipoles_cart=out["dipoles_cart"],
            phi=out["phi"],
            field_cart=out["field_cart"],
            k_tf=out["k_tf"],
            edge_index=graph.edge_index,
            edge_vec=graph.deformed_geometry()[2],
            cutoff=self.cutoff,
            scf_iters=out.get("scf_iters"),
            scf_residual_rms=out.get("scf_residual_rms"),
        )
        if create_graph:
            return state
        return replace(
            state,
            **{
                f.name: value.detach()
                for f in fields(state)
                if isinstance(value := getattr(state, f.name), Tensor)
            },
        )

    forward = extract_state
