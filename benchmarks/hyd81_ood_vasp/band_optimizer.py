"""Damped multisecant relaxation of ASE's Cartesian improved-tangent NEB forces."""

from time import ctime

import numpy as np


def solve(neb, label, fmax=0.005, steps=240, *, adaptive=False, resume=False):
    """Relax a straight band before turning on the climbing image.

    Use the last 12 force and displacement differences (Anderson mixing).
    The nonconservative NEB force need not have a symmetric Jacobian.
    All convergence tests use raw ASE NEB forces, including the climber.
    For stalled bands the optional nonuniform springs move the spectator
    images off neighbor-shell crossings without acting on the climber.
    """
    neb.climb = resume
    history = []
    alpha = 0.04
    previous = np.inf
    for step in range(steps + 1):
        phase = step - (25 if resume else 0)
        if adaptive and phase >= 0 and phase % 60 == 0 and step < steps:
            u = np.linspace(-1, 1, len(neb.k))
            # Alternate the bias toward the two endpoints every 60 iterations.
            amp = (0.12, -0.12, 0.21, -0.21)[min(3, phase // 60)]
            neb.k = (3.0 * (1 + amp * u)).tolist()
            history.clear()
            previous = np.inf
            alpha = 0.04
            print("springs", label, neb.k)
        forces = neb.get_forces()
        peak = float(np.linalg.norm(forces, axis=1).max())
        if not np.isfinite(peak):
            raise ValueError("Nonfinite NEB residual")
        if not neb.climb and (peak < 0.08 or step >= 24):
            neb.climb = True
            history.clear()
            previous = np.inf
            forces = neb.get_forces()
            peak = float(np.linalg.norm(forces, axis=1).max())
        if step % 5 == 0:
            print(label, step, peak, np.round((neb.energies - neb.energies[0]) * 1000, 2), ctime())
            print("per image", np.linalg.norm(forces, axis=1).reshape(-1, neb.natoms).max(axis=1))
        if (neb.climb and peak < fmax) or step == steps:
            return step, peak
        x = neb.get_positions().ravel()
        f = forces.ravel()
        if peak > 2.5 * previous:
            history.clear()
            alpha = max(0.018, 0.8 * alpha)
        previous = peak
        history.append((x, f))
        history = history[-13:]
        disp = alpha * f
        if len(history) > 1:
            dx, df = np.diff(np.array(history), axis=0).transpose(1, 2, 0)
            # Truncate near-dependent secants to avoid amplifying FP32 noise.
            weights = np.linalg.lstsq(df, f, rcond=0.005)[0]
            disp -= (dx + alpha * df) @ weights
        disp = disp.reshape(-1, 3)
        norm = np.linalg.norm(disp, axis=1).max()
        disp *= min(1.0, 0.045 / max(1e-15, norm))
        new = (x.reshape(-1, 3) + disp).reshape(-1, neb.natoms, 3)
        new -= (new - neb.images[0].positions).mean(axis=1, keepdims=True)
        neb.set_positions(new.reshape(-1, 3))
