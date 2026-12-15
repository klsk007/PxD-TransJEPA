"""Extract validated, calculator-free bands once before sharding."""

import json
import pickle
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = Path("../PxD_TransJEPA_datasets")


def extract(dataset):
    from pxd_trans_jepa.datasets import litraj, fpdeerr, ca_cathodes, oc20neb

    reader = dict(li=litraj, fp=fpdeerr, ca=ca_cathodes, oc=oc20neb)[dataset]
    rows = []
    for i, r in enumerate(reader(ROOT)):
        key = f"{dataset}{i:04}"
        a = r["geometry"][0]
        peak = int(r["energy_eV"].argmax())
        fixed = ~r["free_mask"][0]
        tags = a.get_tags()
        entry = dict(
            route="B" if dataset == "oc" else "A",
            key=key,
            dataset=dataset,
            frames=len(r["geometry"]),
            n_atoms=len(a),
            fixed=int(fixed.sum()),
            formula=a.get_chemical_formula(),
            peak=peak,
            internal=0 < peak < len(r["geometry"]) - 1,
            **({"cell_delta": r["cell_delta"]} if dataset == "ca" else {}),
            **{k: r.get(k) for k in ("path_id", "split", "group", "ion", "reaction", "overlap")},
        )
        if dataset == "oc":
            entry["catalyst"] = a[tags != 2].get_chemical_formula(empirical=True)
            entry["adsorbates"] = int((tags == 2).sum())
            entry["fixed_delta"] = max(
                float(
                    np.linalg.norm(b.positions[fixed] - a.positions[fixed], axis=1).max(initial=0)
                )
                for b in r["geometry"]
            )
        with open(f"bands/{key}.pkl", "wb") as f:
            pickle.dump(r, f, protocol=5)
        rows.append(entry)
        if i % 200 == 0:
            print(entry, flush=True)
    Path(f"bands/{dataset}.json").write_text(json.dumps(rows))
    print(dataset, len(rows), sum(i["frames"] for i in rows), flush=True)


if __name__ == "__main__":
    import sys

    if Path("bands").is_symlink():
        raise RuntimeError("Refusing to write through the shared band archive link")
    Path("bands").mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(extract, sys.argv[1:] or ["ca", "fp", "li", "oc"]))
