import sys
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Investigation.results_curator import (
    build_status_matrix,
    scan_results,
    write_curated_outputs,
)


def _touch(path: Path, text: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_scan_results_classifies_model_task_and_artifact_type(tmp_path):
    root = tmp_path / "results"
    _touch(root / "DeepSeek-V2-Lite/exp_geom/plots/task1/task1_correlation_summary.csv", "a,b\n1,2\n")
    _touch(root / "DeepSeek-V2-Lite/exp_geom/plots/task1/task1_spearman_loss_pf.png")
    _touch(root / "DeepSeek-v2-Lite/exp_geom/plots/task6/task6_counterfactual_summary.csv", "a,b\n1,2\n")
    _touch(root / "DeepSeek-V2-Lite/sweep/_tmp_mmlu/abc/_rank0/local_acc.json", "{}")
    _touch(root / "cross_model/alignment_loss_correlation_table.md", "# table\n")

    manifest = scan_results(root)

    by_path = manifest.set_index("relative_path")
    task1_csv = by_path.loc["DeepSeek-V2-Lite/exp_geom/plots/task1/task1_correlation_summary.csv"]
    assert task1_csv["model"] == "DeepSeek-V2-Lite"
    assert task1_csv["model_canon"] == "DeepSeek-V2-Lite"
    assert task1_csv["experiment"] == "exp_geom"
    assert task1_csv["task"] == "task1"
    assert task1_csv["artifact_type"] == "table"
    assert task1_csv["artifact_role"] == "source_table"
    assert task1_csv["source_stage"] == "analysis"
    assert bool(task1_csv["paper_candidate"])

    legacy_task6 = by_path.loc["DeepSeek-v2-Lite/exp_geom/plots/task6/task6_counterfactual_summary.csv"]
    assert bool(legacy_task6["legacy"])
    assert legacy_task6["model_canon"] == "DeepSeek-V2-Lite"
    assert legacy_task6["task"] == "task6"

    temp_json = by_path.loc["DeepSeek-V2-Lite/sweep/_tmp_mmlu/abc/_rank0/local_acc.json"]
    assert temp_json["artifact_type"] == "temp"
    assert temp_json["artifact_role"] == "intermediate"
    assert temp_json["source_stage"] == "temp"
    assert not bool(temp_json["paper_candidate"])


def test_build_status_matrix_marks_available_evidence(tmp_path):
    root = tmp_path / "results"
    _touch(root / "DeepSeek-V2-Lite/exp1/plots/correlation_summary.csv", "a,b\n1,2\n")
    _touch(root / "DeepSeek-V2-Lite/exp_geom/plots/task1/task1_correlation_summary.csv", "a,b\n1,2\n")
    _touch(root / "DeepSeek-V2-Lite/exp_geom/plots/task6/task6_offline_summary.csv", "a,b\n1,2\n")
    _touch(root / "DeepSeek-V2-Lite/sweep/results.csv", "a,b\n1,2\n")
    _touch(root / "Moonlight-16B-A3B/exp_geom/plots/task6b/task6b_top1_agreement.csv", "a,b\n1,2\n")

    status = build_status_matrix(scan_results(root))

    ds = status.set_index("model").loc["DeepSeek-V2-Lite"]
    assert ds["exp1"] == "complete"
    assert ds["task1"] == "complete"
    assert ds["task6"] == "complete"
    assert ds["sweep"] == "complete"
    assert ds["task6b"] == "missing"

    moon = status.set_index("model").loc["Moonlight-16B-A3B"]
    assert moon["task6b"] == "complete"
    assert moon["task1"] == "missing"


def test_build_status_matrix_merges_legacy_deepseek_variants(tmp_path):
    root = tmp_path / "results"
    _touch(root / "DeepSeek-v2-Lite/exp_geom/plots/task4/task4_summary.csv", "a,b\n1,2\n")
    _touch(root / "DeepSeek-V2-Lite/exp_geom/plots/task6b/task6b_top1_agreement.csv", "a,b\n1,2\n")

    status = build_status_matrix(scan_results(root))

    assert status["model"].tolist() == ["DeepSeek-V2-Lite"]
    row = status.iloc[0]
    assert row["task4"] == "complete"
    assert row["task6b"] == "complete"


def test_write_curated_outputs_creates_manifest_status_and_gallery(tmp_path):
    root = tmp_path / "results"
    out = root / "curated"
    _touch(root / "DeepSeek-V2-Lite/exp_geom/plots/task1/task1_correlation_summary.csv", "a,b\n1,2\n")
    _touch(root / "DeepSeek-V2-Lite/exp_geom/plots/task1/task1_spearman_loss_pf.png")

    outputs = write_curated_outputs(root, out)

    assert (out / "manifest.csv").exists()
    assert (out / "status_matrix.csv").exists()
    assert (out / "status_matrix.md").exists()
    assert (out / "gallery.md").exists()
    assert (out / "README.md").exists()
    assert (out / "tables" / "artifact_summary_by_task.csv").exists()
    assert (out / "tables" / "paper_source_tables.csv").exists()
    assert outputs["manifest_rows"] == 2

    manifest = pd.read_csv(out / "manifest.csv")
    assert set(
        [
            "relative_path",
            "model",
            "model_canon",
            "experiment",
            "task",
            "artifact_type",
            "artifact_role",
            "source_stage",
        ]
    ).issubset(manifest.columns)


def test_curate_results_entrypoint_runs_from_repo_root(tmp_path):
    root = tmp_path / "results"
    _touch(root / "DeepSeek-V2-Lite/exp_geom/plots/task1/task1_correlation_summary.csv", "a,b\n1,2\n")
    script = ROOT / "Investigation" / "scripts" / "curate_results.py"

    result = subprocess.run(
        [sys.executable, str(script), "--results-root", str(root)],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0, result.stderr
    assert (root / "curated" / "manifest.csv").exists()
