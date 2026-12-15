"""Measure training steps, path lengths and scaffold convergence without oracle calls."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
from ase.geometry import find_mic

from pxd_trans_jepa.alignment import free_mask_from_atoms
from .idpp_cache import geometry, inputs


def inspect(root):
    rows = inputs(root)
    result = {}
    for route in "AB":
        counts = Counter()
        lengths, minimum, iterations = [], [], []
        for row in rows:
            if row["route"] != route:
                continue
            key, split = row["key"], row["split"]
            first, last = geometry(root, row)
            with np.load(root / "scaffolds" / (key + ".npz")) as cache:
                path = cache["positions"]
                iterations.append(int(cache["idpp_steps"]))
                counts["converged"] += int(cache["idpp_converged"])
            fixed = ~free_mask_from_atoms(first).numpy()
            if (path[:, fixed] != first.positions[fixed]).any():
                raise ValueError(key)
            counts[split] += 1
            if split == "train":
                counts["new_training_frames"] += len(path) - 2
                delta = np.diff(path, axis=0)
                lengths.append(float(np.linalg.norm(delta, axis=-1).max()))
                for positions in path[1:-1]:
                    i, j = np.triu_indices(len(first), 1)
                    distances = find_mic(positions[j] - positions[i], first.cell, first.pbc)[1]
                    minimum.append(float(distances.min()))
        result[route] = dict(
            **counts,
            max_idpp_iterations=max(iterations),
            min_train_idpp_pair_A=min(minimum),
            max_train_idpp_step_A=max(lengths),
            above_old_limit=sum(v > (0.45 if route == "A" else 0.32) for v in lengths),
        )
    return result


if __name__ == "__main__":
    import sys

    print(json.dumps(inspect(Path(sys.argv[1])), indent=2))
