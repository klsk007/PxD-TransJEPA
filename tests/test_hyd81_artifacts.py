"""Check the production measurements and replay format without an HPC connection."""

from benchmarks.hyd81_ood_vasp import report
from benchmarks.hyd81_ood_vasp import run_hyd81_ood_gpu_bench as bench


def test_production_archives_and_endpoint_replay(tmp_path, monkeypatch):
    results = bench.load(bench.OUTPUT / "hyd81_ood_results.json")
    audit = bench.load(bench.OUTPUT / "vasp_saddle_chgcar_audit.json")
    assert results["training"] == bench.load(bench.OUTPUT / "training.json")
    report.check(results, audit)
    monkeypatch.setattr(bench, "WORK", tmp_path)
    bench.restore()
    for case in bench.ALL:
        folder = tmp_path / case
        assert {p.name for p in folder.iterdir()} == {"endpoints.json", "stability.json"}
        assert (
            bench.sha(folder / "endpoints.json")
            == results["preflight"][case]["stability"]["endpoint_hash"]
        )
