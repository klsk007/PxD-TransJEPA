"""Batched inference for the zero energy-correction universal bridge only.

Different cells remain independent in Fairchem's batched graph. Differentiating
the positive-sign energy suffices at step zero. The negative sign and the
per-structure screened flow still supply all electronic features.
"""

from __future__ import annotations

import torch
from ase import Atoms
from pxd_epc.graph import build_crystal_graph, validate_periodic_atoms

from .alignment import free_mask_from_atoms
from .datasets import clean_geometry
from .oracle import ElectroAtomicState


def _signed(backbone, images, sign, features):
    inputs = []
    for a in images:
        cyc = Atoms(
            numbers=a.numbers,
            positions=sign * a.positions[:, [1, 2, 0]],
            cell=a.cell.array[:, [1, 2, 0]],
            pbc=True,
        )
        inputs.append(backbone.a2g.convert(cyc))
    batch = backbone.collate(inputs, otf_graph=True).to(backbone.dev)
    batch.pos.requires_grad_(sign == 1)
    activations = []
    handles = []
    if features:
        layers = (backbone.model.blocks[1], backbone.model.blocks[3], backbone.model.norm)
        for layer in layers:
            handles.append(
                layer.register_forward_hook(
                    lambda m, x, y: activations.append(y.detach().transpose(1, 2).contiguous())
                )
            )
    try:
        pred = backbone._signed_forward(batch)
    finally:
        for handle in handles:
            handle.remove()
    if sign < 0:
        return activations
    energies = pred["energy"] if isinstance(pred, dict) else pred
    if "energy" in backbone.normalizers:
        energies = backbone.normalizers["energy"].denorm(energies)
    energies = energies.reshape(len(images))
    forces = -torch.autograd.grad(energies.sum(), batch.pos)[0][:, [2, 0, 1]]
    ref = backbone.elementrefs.get("energy")
    z = batch.atomic_numbers.long()
    if ref is not None:
        if hasattr(ref, "element_references"):
            table = ref.element_references.to(energies)
            energies = energies + torch.stack(
                [table[i].sum() for i in z.split(list(map(len, images)))]
            )
        else:
            energies = ref(energies[:, None], batch).reshape(len(images))
    return energies.detach(), forces, activations


@torch.inference_mode(False)
@torch.enable_grad()
def warm_batch(oracle, images, *, features):
    model = oracle.model
    backbone = model.backbone
    images = [validate_periodic_atoms(clean_geometry(a)) for a in images]
    sizes = list(map(len, images))
    energies, forces, positive = _signed(backbone, images, 1, features)
    if not features:
        oracle.force_calls += len(images)
        return list(
            zip(energies.tolist(), [x.cpu().numpy() for x in forces.split(sizes)], strict=True)
        )
    with torch.no_grad():
        negative = _signed(backbone, images, -1, True)
        parity = backbone.parity_vec.to(energies)
        even = [
            ((x + y * parity) * 0.5).split(sizes) for x, y in zip(positive, negative, strict=True)
        ]
        odd = [
            ((x - y * parity) * 0.5)[:, :, 1:].split(sizes)
            for x, y in zip(positive, negative, strict=True)
        ]
        states = []
        for a, e, f, blocks in zip(
            images, energies, forces.split(sizes), zip(*even, *odd), strict=True
        ):
            g = build_crystal_graph(
                a, cutoff=oracle.cutoff, device=oracle.device, dtype=oracle.dtype
            )
            pos, cell, edge, cyclic = g.deformed_geometry()
            out = model._trial_from_backbone(g, pos, cell, cyclic, e, blocks, None, False)
            coeff = out["coeff"]
            states.append(
                ElectroAtomicState(
                    pos=pos,
                    cell=cell,
                    z=g.z,
                    masses=pos.new_tensor(a.get_masses()),
                    pbc=torch.ones(3, dtype=torch.bool, device=pos.device),
                    forces=f.contiguous(),
                    energy=out["energy"].reshape(()),
                    stress=None,
                    s_1=out["flow_info"]["s_1"],
                    h_1=out["h_1"],
                    coeff=coeff,
                    delta_coeff_scf=torch.zeros_like(coeff),
                    charges=out["charges"],
                    dipoles_cart=out["dipoles_cart"],
                    phi=out["phi"],
                    field_cart=out["field_cart"],
                    k_tf=out["k_tf"],
                    edge_index=g.edge_index,
                    edge_vec=edge,
                    cutoff=oracle.cutoff,
                    free_mask=free_mask_from_atoms(a, pos.device) if a.constraints else None,
                )
            )
        oracle.force_calls += len(images)
        return states
