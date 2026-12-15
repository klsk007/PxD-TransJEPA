"""Scheduled frozen oracle and CPU state conversion for new IDPP training frames."""

from dataclasses import fields, replace
import os
import socket
from pathlib import Path

import torch

from pxd_trans_jepa import FrozenPxDOracle

BASE = Path("/path/to/hpc_home/running")
SOURCES = (
    BASE / "eqv3_nep_v1/omat24_gradient.pt",
    BASE / "Gemini_xbridge/runs/flow_gemini_dft1616_k2_heun/best.pt",
    BASE / "PxD_EPC/repo_plan_b_scf_20261214/eden-readout.yaml",
)


def universal():
    if not socket.gethostname().startswith("node") or not os.environ.get("JH_JOBID"):
        raise RuntimeError("Use a scheduled GPU worker")
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    print("free / total bytes", torch.cuda.mem_get_info(), flush=True)
    return FrozenPxDOracle.universal_bridge(*SOURCES, device="cuda")


def cpu_state(state):
    tensors = {
        f.name: v.detach().to(device="cpu", copy=True).contiguous()
        for f in fields(state)
        if isinstance(v := getattr(state, f.name), torch.Tensor)
    }
    if not all(torch.isfinite(v).all() for v in tensors.values()):
        raise FloatingPointError("Nonfinite oracle features")
    return replace(state, **tensors)
