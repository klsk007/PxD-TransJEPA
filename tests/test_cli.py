"""Operator checkpoint round trip using an on-disk variational PxD model."""

import json

import pytest
import torch
from ase import Atoms
from ase.io import read, write

from pxd_trans_jepa.cli import rollout_main, train_main
from pxd_trans_jepa.oracle import FrozenPxDOracle


def test_transition_checkpoint_and_cli_rollout(tmp_path, capsys):
    oracle_path = tmp_path / "oracle.pt"
    trajectory = tmp_path / "hop.extxyz"
    weights, refined = tmp_path / "train.pt", tmp_path / "refined.pt"
    path = tmp_path / "path.extxyz"
    frames = [
        Atoms("HMg2", positions=[[x, 1, 1.5], [1, 1, 1], [3, 3, 2]], cell=[5] * 3, pbc=True)
        for x in (1.7, 2.06, 2.3)
    ]
    write(trajectory, frames)
    previous_threads = torch.get_num_threads()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.set_num_threads(1)
            oracle = FrozenPxDOracle.standalone(
                seed=7,
                cutoff=2.8,
                g_cutoff=2.0,
                flow_steps=1,
                flow_solver="euler",
            )
            oracle.model.save_checkpoint(oracle_path)
            source = ["--oracle-checkpoint", str(oracle_path)]
            endpoints = ["--initial", str(trajectory), "--final", str(trajectory), "--steps", "2"]
            train_main(
                [
                    *source,
                    "--trajectory",
                    str(trajectory),
                    "--channels",
                    "4",
                    "--output",
                    str(weights),
                ]
            )
            train_main(
                [
                    *source,
                    *endpoints,
                    "--weights",
                    str(weights),
                    "--stage2-epochs",
                    "1",
                    "--output",
                    str(refined),
                ]
            )
            initial = torch.load(weights, map_location="cpu", weights_only=True)
            updated = torch.load(refined, map_location="cpu", weights_only=True)
            assert updated["config"] == initial["config"] and updated["config"]["channels"] == 4
            assert not any("oracle" in name for name in updated["state_dict"])
            assert any(
                not torch.equal(param, initial["state_dict"][name])
                for name, param in updated["state_dict"].items()
            )
            capsys.readouterr()
            command = [*endpoints, "--weights", str(refined), "--output", str(path)]
            rollout_main([*source, *command, "--mode", "flow", "--branches", "2"])
            summary = json.loads(capsys.readouterr().out)
            assert summary["n_oracle_calls"] == 4
            barriers = summary["branch_barriers_eV"]
            assert len(barriers) == 2
            assert barriers[summary["selected_branch"]] == min(barriers)
            assert summary["evaluated_barrier_eV"] == min(barriers)
            images = read(path, index=":")
            assert len(images) == 3
            assert [im.info["committor"] for im in images] == pytest.approx(summary["committors"])
            assert [im.get_potential_energy() for im in images] == pytest.approx(
                summary["energies_eV"]
            )
            with pytest.raises(SystemExit, match="2"):
                rollout_main(command)
            assert "--oracle-checkpoint" in capsys.readouterr().err
    finally:
        torch.set_num_threads(previous_threads)
