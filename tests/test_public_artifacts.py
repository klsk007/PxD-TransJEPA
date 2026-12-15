"""Replay the v0.3.1 archive checks locally without any oracle evaluations."""

from collections import Counter

import torch
from ase.formula import Formula

from benchmarks.public_neb_zero_dft import pipeline, report, tables
from pxd_trans_jepa import __version__


def test_shipped_weights_archives_and_tables(monkeypatch):
    root = report.HERE.parents[1]
    monkeypatch.chdir(root)
    reports = {}
    for route, filename in report.NAMES.items():
        data = reports[route] = report.read(report.HERE / filename)
        assert data["route"] == route and data["version"] == __version__ == "0.3.1"
        report.check(data, pipeline.checkpoint(route))
        model = pipeline.load_model(route, "cpu", data["training"])
        assert model.projector.num_layers == 2 and model.projector.channels == 96
        assert model.prior == "idpp" and model.parallel_denoise
        assert model.residual.weight.count_nonzero() and model.step_head.weight.count_nonzero()
        assert all(torch.isfinite(p).all() for p in model.parameters())
        assert len(data["validation"]["cases"]) == 25
        assert not set(data["training"]["val_keys"]) & {c["key"] for c in data["cases"]}
    a, b = reports["A"], reports["B"]
    assert a["oracle_sha256"] == b["oracle_sha256"]
    assert a["cache_audit"] == b["cache_audit"]

    def reduced(row):
        return Formula(row["formula"]).reduce()[0].format("hill")

    lithium = {reduced(r) for r in a["manifest"] if r["dataset"] == "li"}
    fp = [r for r in a["cases"] if r["dataset"] == "fp"]
    assert lithium.isdisjoint(reduced(r) for r in fp)
    assert Counter(r["ion"] for r in fp) == {"Li": 25, "Na": 25}
    assert Counter(r["reaction"] for r in b["cases"]) == {
        "desorption": 5,
        "dissociation": 23,
        "transfer": 22,
    }
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert readme.split(tables.START)[1].split(tables.END)[0].strip() == tables.tables(reports)
