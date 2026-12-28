from pathlib import Path
import json
from axioreth_robotics_bench.merkle import verify_manifest
from axioreth_robotics_bench.runner import run_all


def test_benchmark_and_merkle_verification(tmp_path: Path):
    data_dir = Path(__file__).resolve().parents[1] / "data"
    summary = run_all(tmp_path, data_dir, n_boot=100)
    assert len(summary["records"]) == 54
    manifest = json.loads((tmp_path / "evidence_manifest.json").read_text(encoding="utf-8"))
    assert verify_manifest(manifest, summary["records"]) is True

    for regime in ("clean", "combined_severe"):
        rows = [r for r in summary["records"] if r["suite"] == "6dof_stress" and r["regime"] == regime]
        ax = next(r for r in rows if r["detector"] == "AxiorethKalmanEIV")
        assert 0.0 < ax["pr_auc"] <= 1.0
        assert ax["pr_auc_ci95"][0] <= ax["pr_auc"] <= ax["pr_auc_ci95"][1]
        assert 0.0 <= ax["conformal_alpha05"]["aci_normal_coverage"] <= 1.0
        assert ax["est_cpu_joules_per_1m"] > 0

    clean_ax = next(r for r in summary["records"] if r["suite"] == "6dof_stress" and r["regime"] == "clean" and r["detector"] == "AxiorethKalmanEIV")
    assert clean_ax["pr_auc"] >= 0.98
    sev_ax = next(r for r in summary["records"] if r["suite"] == "6dof_stress" and r["regime"] == "combined_severe" and r["detector"] == "AxiorethKalmanEIV")
    assert sev_ax["pr_auc"] >= 0.70

    tampered = json.loads(json.dumps(summary["records"]))
    tampered[0]["pr_auc"] = 0.0
    assert verify_manifest(manifest, tampered) is False
