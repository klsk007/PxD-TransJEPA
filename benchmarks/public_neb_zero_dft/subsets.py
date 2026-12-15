"""Deterministic rollout subsets for the frozen public v0.3.1 manifest."""

import json
from hashlib import sha256
from pathlib import Path

SEED = 31
VALIDATION_PREFIX = "pxd-v031/validation/"


def validation_rows(rows, route):
    """Choose the same 25 by key, independent of labels, ordering or checkpoint."""
    selected = [r for r in rows if r["route"] == route and r["split"] == "val"]
    if len({r["key"] for r in selected}) != len(selected) or len(selected) < 25:
        raise ValueError("Incomplete or duplicate validation set")
    return sorted(selected, key=lambda r: sha256((VALIDATION_PREFIX + r["key"]).encode()).digest())[
        :25
    ]


def is_converged(record: dict) -> bool:
    """Only count saved climbing-image runs meeting the original force tolerance."""
    return (
        record.get("converged") is True
        and record.get("climb") is True
        and 0 <= record["neb_fmax_eV_A"] <= 0.05
    )


def select_route(rows: list[dict], converged_keys: set[str], route: str) -> dict[str, list[str]]:
    """Choose the capped paired comparisons using manifest fields and CI status only."""
    if route not in ("A", "B"):
        raise ValueError(f"Unknown route {route}")
    rows = [r for r in rows if r["route"] == route]
    if len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Duplicate manifest key")

    def priority(key):
        digest = sha256(f"pxd-v031/test/{SEED}/{key}".encode()).digest()
        return key not in converged_keys, digest

    def sample(dataset, split, count, **fields):
        keys = [
            r["key"]
            for r in rows
            if r["dataset"] == dataset
            and r["split"] == split
            and all(r[k] == v for k, v in fields.items())
        ]
        if len(keys) < count:
            raise ValueError(f"Insufficient {dataset} {split} bands for {fields}")
        return sorted(keys, key=priority)[:count]

    val = [r["key"] for r in validation_rows(rows, route)]
    if route == "A":
        # LiTraj test has 157 five-image and 63 seven-image bands. FP overlap
        # marks reduced formulas shared with any LiTraj split (13 exclusions).
        return {
            "li": sample("li", "test", 36, frames=5) + sample("li", "test", 14, frames=7),
            "fp": sample("fp", "external", 25, ion="Li", overlap=False)
            + sample("fp", "external", 25, ion="Na", overlap=False),
            "ca": sample("ca", "external", 19),
            "li_val": val,
        }
    # All five OOD desorptions, then split the remaining 45 as evenly as possible.
    return {
        "oc": sample("oc", "ood", 5, reaction="desorption")
        + sample("oc", "ood", 23, reaction="dissociation")
        + sample("oc", "ood", 22, reaction="transfer"),
        "oc_val": val,
    }


def select_subsets(root: Path) -> dict[str, list[str]]:
    """Select keys before evaluation. Never consult model scores or launch CI-NEB."""
    rows = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    converged = set()
    for path in (root / "measurements" / "ci").glob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["key"] != path.stem:
            raise ValueError(f"CI reference key mismatch in {path}")
        if is_converged(record):
            converged.add(path.stem)
    return select_route(rows, converged, "A") | select_route(rows, converged, "B")
