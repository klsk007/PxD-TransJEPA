"""No test/validation oracle features and no reference labels in the extra cache."""

from dataclasses import dataclass
import pickle

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.constraints import FixAtoms

from benchmarks.public_neb_zero_dft.idpp_cache import geometry, save_features, scaffold


@dataclass
class State:
    pos: torch.Tensor


class RecordingOracle:
    force_calls = 0

    def extract_states(self, images):
        self.force_calls += len(images)
        for image in images:
            assert not image.info and image.calc is None and "labels" not in image.arrays
        return [State(torch.tensor(image.positions, requires_grad=True)) for image in images]


@pytest.mark.parametrize("split", ("train", "val"))
def test_extra_cache_only_encodes_clean_training_interiors(split, tmp_path):
    first = Atoms(
        "OH",
        positions=[[0, 0, 0], [-1, 1, 0]],
        cell=[8, 8, 8],
        pbc=True,
        constraint=FixAtoms(indices=[0]),
    )
    first.info["energy_eV"] = 19
    first.new_array("labels", np.arange(2))
    last = first.copy()
    last.positions[1, 0] = 1
    (tmp_path / "bands").mkdir()
    (tmp_path / "scaffolds").mkdir()
    row = dict(dataset="oc", split=split, key="oc0000", frames=5)
    with (tmp_path / "bands/oc0000.pkl").open("wb") as stream:
        pickle.dump({"geometry": [first, None, None, None, last]}, stream)
    assert scaffold((tmp_path, row))
    oracle = RecordingOracle()
    dest = tmp_path / "oc0000.pt"
    count = save_features(oracle, tmp_path, row, dest)
    data = torch.load(dest, weights_only=False)
    assert count == oracle.force_calls == len(data["states"]) == (3 if split == "train" else 0)
    assert data["positions"].shape == (5, 2, 3)
    assert data["positions"][:, 0].count_nonzero() == 0
    for i, state in enumerate(data["states"], 1):
        assert not state.pos.requires_grad and torch.equal(state.pos, data["positions"][i])
    assert "energy_eV" not in data


@pytest.mark.parametrize("split", ("ood", "test", "external"))
def test_reject_held_out_before_open(split, tmp_path):
    row = dict(dataset="li", split=split, key="li0000")
    with pytest.raises(ValueError, match="Ineligible"):
        geometry(tmp_path, row)


def test_bulk_helper_scans_only_missing_training_interiors(monkeypatch, tmp_path):
    from benchmarks.public_neb_zero_dft import idpp_cache

    rows = [dict(key=f"li{i:04}", route="A", split="train") for i in range(15)]
    rows += [
        dict(key="li0015", route="A", split="val"),
        dict(key="oc0000", route="B", split="train"),
    ]
    folder = tmp_path / "idpp"
    folder.mkdir()
    for name in ["li0000", "li0001", "li0013"]:
        (folder / f"{name}.pt").touch()
    touched = []

    def save(oracle, root, row, dest):
        assert not dest.exists()
        touched.append(row["key"])
        dest.touch()
        return 3

    monkeypatch.setattr(idpp_cache, "inputs", lambda _: rows)
    monkeypatch.setattr(idpp_cache, "universal", object)
    monkeypatch.setattr(idpp_cache, "save_features", save)
    assert idpp_cache.assist_bulk(tmp_path) == 12
    assert touched == ["li0014", "li0012", "li0011", "li0010"]
    assert idpp_cache.assist_bulk(tmp_path) == 0
