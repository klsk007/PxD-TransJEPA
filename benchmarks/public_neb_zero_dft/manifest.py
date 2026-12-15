"""Freeze the splits and CI samples before training or evaluation."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def _order(value):
    return sha256(("pxd-v030/" + value).encode()).digest()


def build(folder=Path("bands")):
    rows = []
    for source, n, m in [("li", 1681, 9261), ("fp", 154, 1078), ("ca", 19, 133), ("oc", 635, 6350)]:
        part = json.loads((folder / f"{source}.json").read_text())
        if (
            len({r["path_id"] for r in part}) != n
            or len(part) != n
            or sum(i["frames"] for i in part) != m
        ):
            raise ValueError(f"Incomplete {source} archive")
        rows.extend(part)
    id_counts = Counter(r["group"] for r in rows if r["split"] == "val_id")
    val = set()
    left = 63
    for group in sorted(id_counts, key=_order):
        if id_counts[group] <= left:
            val.add(group)
            left -= id_counts[group]
    for row in rows:
        if row["split"] == "val_id":
            row["split"] = "val" if row["group"] in val else "train"
        elif row["split"] == "val_ood":
            row["split"] = "ood"
        row["ci"] = False
    oc = [r for r in rows if r["route"] == "B"]
    if Counter(i["split"] for i in oc) != dict(train=260, val=63, ood=312):
        raise ValueError("OC20 split mismatch")
    for attr in ["group", "catalyst"]:
        known = {i[attr] for i in oc if i["split"] != "ood"}
        if any(i[attr] in known for i in oc if i["split"] == "ood"):
            raise ValueError("Catalyst overlap")
    if not all(i["fixed_delta"] == 0 and i["adsorbates"] > 0 and i["internal"] for i in oc):
        raise ValueError("Unexpected slab record")
    if sum(bool(i["overlap"]) for i in rows) != 13:
        raise ValueError("Missing overlap records")
    # Fixed-cell, internal peak, at most one band per group in each stratum.
    quotas = {
        "li": 12,
        "fpLi": 6,
        "fpNa": 6,
        "ca": 6,
        "desorption": 4,
        "transfer": 13,
        "dissociation": 13,
    }
    used = set()
    for r in sorted(rows, key=lambda r: _order(r["path_id"])):
        if (
            r["split"] not in ("external", "test", "ood")
            or not r["internal"]
            or r.get("cell_delta", 0) > 1e-7
        ):
            continue
        category = r["reaction"] or ("fp" + r["ion"] if r["dataset"] == "fp" else r["dataset"])
        host = (r["dataset"], r["group"])
        if quotas[category] and host not in used:
            quotas[category] -= 1
            used.add(host)
            r["ci"] = True
    if any(quotas.values()):
        raise ValueError(quotas)
    return rows


if __name__ == "__main__":
    if Path("manifest.json").is_symlink():
        raise RuntimeError("Refusing to overwrite the shared manifest")
    rows = build()
    Path("manifest.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(Counter((r["dataset"], r["split"], r["reaction"]) for r in rows))
