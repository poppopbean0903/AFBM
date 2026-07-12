import sys
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Investigation.paper_viz.make_paper_figures import _load_task1, make_all_paper_figures


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_make_all_paper_figures_writes_pngs_and_index(tmp_path):
    root = tmp_path / "results"
    out = root / "curated" / "paper_figures"

    task1_rows = []
    for layer in [1, 19, 23]:
        for definition in ["router_visible", "parameter_flow"]:
            for metric in ["global", "selected", "coverage", "missing_energy"]:
                task1_rows.append(
                    {
                        "layer": layer,
                        "definition": definition,
                        "score_type": "subspace",
                        "metric": metric,
                        "spearman_loss": 0.01 * layer if metric == "missing_energy" else -0.005 * layer,
                        "spearman_loss_lo": 0.0,
                        "spearman_loss_hi": 0.0,
                    }
                )
    _write_csv(root / "DeepSeek-V2-Lite/exp_geom/plots/task1/task1_correlation_summary.csv", task1_rows)

    _write_csv(
        root / "DeepSeek-v2-Lite/exp_geom/plots/task6/task6_counterfactual_summary.csv",
        [
            {
                "layer": 19,
                "selector": "pf_greedy_all64",
                "prototype": "pf",
                "candidate_range": "all64",
                "intervention": "replace_selected_experts",
                "weight_policy": "ridge_alpha_pos_norm",
                "count": 10,
                "mean_delta_loss": 0.12,
                "frac_delta_negative": 0.4,
                "base_acc": 0.5,
                "cf_acc": 0.48,
            },
            {
                "layer": 19,
                "selector": "pf_greedy_router16",
                "prototype": "pf",
                "candidate_range": "router16",
                "intervention": "keep_router_top3_plus_recon_tail",
                "weight_policy": "router_logits_restricted_softmax",
                "count": 10,
                "mean_delta_loss": 0.03,
                "frac_delta_negative": 0.55,
                "base_acc": 0.5,
                "cf_acc": 0.51,
            },
            {
                "layer": 23,
                "selector": "rv_greedy_all64",
                "prototype": "rv",
                "candidate_range": "all64",
                "intervention": "replace_selected_experts",
                "weight_policy": "ridge_alpha_pos_norm",
                "count": 10,
                "mean_delta_loss": 0.22,
                "frac_delta_negative": 0.35,
                "base_acc": 0.5,
                "cf_acc": 0.46,
            },
            {
                "layer": 23,
                "selector": "rv_greedy_router16",
                "prototype": "rv",
                "candidate_range": "router16",
                "intervention": "keep_router_top3_plus_recon_tail",
                "weight_policy": "router_logits_restricted_softmax",
                "count": 10,
                "mean_delta_loss": 0.04,
                "frac_delta_negative": 0.52,
                "base_acc": 0.5,
                "cf_acc": 0.50,
            },
        ],
    )

    _write_csv(
        root / "cross_model/alignment_loss_correlation_table.csv",
        [
            {
                "model_canon": "DeepSeek-V2-Lite",
                "layer_band": "deep",
                "definition": "parameter_flow",
                "metric": "missing_energy",
                "mean_spearman_loss": 0.25,
                "median_spearman_loss": 0.24,
                "n_layers": 8,
            },
            {
                "model_canon": "Moonlight-16B-A3B",
                "layer_band": "deep",
                "definition": "parameter_flow",
                "metric": "missing_energy",
                "mean_spearman_loss": 0.18,
                "median_spearman_loss": 0.17,
                "n_layers": 8,
            },
        ],
    )

    _write_csv(
        root / "DeepSeek-V2-Lite/exp_geom/plots/task2/task2_cv.csv",
        [
            {
                "layer": 19,
                "model": "loss ~ rv",
                "score_type": "subspace",
                "cv_r2_loss": 0.04,
                "cv_mae_loss": 2.7,
                "cv_auroc_correct": 0.61,
            },
            {
                "layer": 23,
                "model": "loss ~ rv+pf+interaction",
                "score_type": "subspace",
                "cv_r2_loss": 0.07,
                "cv_mae_loss": 2.5,
                "cv_auroc_correct": 0.66,
            },
        ],
    )

    _write_csv(
        root / "DeepSeek-V2-Lite/exp_geom/plots/task3_random_baseline.csv",
        [
            {
                "layer": 19,
                "definition": "parameter_flow",
                "score_type": "subspace",
                "baseline": "per_def",
                "real_mean": 0.21,
                "random_mean": 0.03,
                "real_spearman_loss": 0.22,
                "random_spearman_loss": 0.01,
            },
            {
                "layer": 23,
                "definition": "parameter_flow",
                "score_type": "subspace",
                "baseline": "per_def",
                "real_mean": 0.25,
                "random_mean": 0.03,
                "real_spearman_loss": 0.30,
                "random_spearman_loss": 0.02,
            },
        ],
    )

    _write_csv(
        root / "DeepSeek-V2-Lite/exp_geom/plots/task4/task4_summary.csv",
        [
            {
                "definition": "router_visible",
                "summary": "early_z",
                "spearman_loss": 0.20,
                "auroc_correct": 0.61,
                "cv_auroc_correct": 0.58,
            },
            {
                "definition": "router_visible",
                "summary": "late_minus_early",
                "spearman_loss": -0.25,
                "auroc_correct": 0.65,
                "cv_auroc_correct": 0.62,
            },
            {
                "definition": "parameter_flow",
                "summary": "late_z",
                "spearman_loss": 0.30,
                "auroc_correct": 0.68,
                "cv_auroc_correct": 0.64,
            },
        ],
    )

    _write_csv(
        root / "DeepSeek-V2-Lite/exp_geom/plots/task5_parameter_flow/task5/task5_overlap_summary_by_layer.csv",
        [
            {
                "selector": "row",
                "layer": 19,
                "count": 100,
                "mean_overlap": 0.9,
                "mean_jaccard": 0.12,
                "mean_coverage_gain": 0.20,
                "mean_missing_reduction": 0.08,
                "spearman_overlap_loss": -0.17,
                "spearman_coverage_gain_loss": 0.21,
            },
            {
                "selector": "row",
                "layer": 23,
                "count": 100,
                "mean_overlap": 0.7,
                "mean_jaccard": 0.10,
                "mean_coverage_gain": 0.24,
                "mean_missing_reduction": 0.10,
                "spearman_overlap_loss": -0.22,
                "spearman_coverage_gain_loss": 0.26,
            },
        ],
    )

    _write_csv(
        root / "DeepSeek-V2-Lite/exp_geom/plots/task6b/task6b_top1_agreement.csv",
        [
            {
                "selector": "pf_greedy_all64",
                "prototype": "pf",
                "candidate_range": "all64",
                "layer": 19,
                "count": 100,
                "frac_top1_align_vs_recon": 1.0,
                "frac_top1_router_vs_recon": 0.05,
                "frac_top1_align_vs_router": 0.05,
            },
            {
                "selector": "rv_greedy_router16",
                "prototype": "rv",
                "candidate_range": "router16",
                "layer": 23,
                "count": 100,
                "frac_top1_align_vs_recon": 0.45,
                "frac_top1_router_vs_recon": 0.40,
                "frac_top1_align_vs_router": 0.35,
            },
        ],
    )

    _write_csv(
        root / "DeepSeek-v2-Lite/sweep_layer8/results.csv",
        [
            {
                "dataset": "mmlu",
                "candidate_scope": "na",
                "routing_mode": "baseline",
                "signal": "na",
                "subspace_def": "na",
                "score_type": "na",
                "intervene_layer": 8,
                "accuracy": 0.58,
            },
            {
                "dataset": "mmlu",
                "candidate_scope": "top_m",
                "routing_mode": "base_plus_signal",
                "signal": "subspace_align",
                "subspace_def": "parameter_flow",
                "score_type": "subspace",
                "intervene_layer": 8,
                "accuracy": 0.59,
            },
            {
                "dataset": "gsm8k",
                "candidate_scope": "na",
                "routing_mode": "baseline",
                "signal": "na",
                "subspace_def": "na",
                "score_type": "na",
                "intervene_layer": 8,
                "accuracy": 0.35,
            },
            {
                "dataset": "gsm8k",
                "candidate_scope": "top_m",
                "routing_mode": "base_plus_signal",
                "signal": "subspace_align",
                "subspace_def": "parameter_flow",
                "score_type": "subspace",
                "intervene_layer": 8,
                "accuracy": 0.33,
            },
        ],
    )

    index = make_all_paper_figures(root, out, formats=("png",))

    names = set(index["figure_id"])
    assert {
        "task1_loss_correlation",
        "task2_predictive_power",
        "task3_real_vs_random",
        "task4_depth_trajectory_summary",
        "task5_overlap_diagnostics",
        "task6_counterfactual_effects",
        "task6b_reconstruction_agreement",
        "sweep_accuracy_delta",
        "cross_model_deep_missing_energy",
    }.issubset(names)
    assert (out / "fig_task1_loss_correlation.png").exists()
    assert (out / "fig_task2_predictive_power.png").exists()
    assert (out / "fig_task3_real_vs_random.png").exists()
    assert (out / "fig_task4_depth_trajectory_summary.png").exists()
    assert (out / "fig_task5_overlap_diagnostics.png").exists()
    assert (out / "fig_task6_counterfactual_effects.png").exists()
    assert (out / "fig_task6b_reconstruction_agreement.png").exists()
    assert (out / "fig_sweep_accuracy_delta.png").exists()
    assert (out / "fig_cross_model_deep_missing_energy.png").exists()
    assert (out / "figure_index.csv").exists()


def test_make_paper_figures_entrypoint_runs_from_repo_root(tmp_path):
    root = tmp_path / "results"
    _write_csv(
        root / "cross_model/alignment_loss_correlation_table.csv",
        [
            {
                "model_canon": "DeepSeek-V2-Lite",
                "layer_band": "deep",
                "definition": "parameter_flow",
                "metric": "missing_energy",
                "mean_spearman_loss": 0.25,
                "median_spearman_loss": 0.24,
                "n_layers": 8,
            }
        ],
    )
    script = ROOT / "Investigation" / "scripts" / "make_paper_figures.py"

    result = subprocess.run(
        [sys.executable, str(script), "--results-root", str(root), "--formats", "png"],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0, result.stderr
    assert (root / "curated" / "paper_figures" / "fig_cross_model_deep_missing_energy.png").exists()


def test_make_paper_figures_defaults_to_png_only(tmp_path):
    root = tmp_path / "results"
    out = root / "curated" / "paper_figures"
    _write_csv(
        root / "cross_model/alignment_loss_correlation_table.csv",
        [
            {
                "model_canon": "DeepSeek-V2-Lite",
                "layer_band": "deep",
                "definition": "parameter_flow",
                "metric": "missing_energy",
                "mean_spearman_loss": 0.25,
                "median_spearman_loss": 0.24,
                "n_layers": 8,
            }
        ],
    )

    make_all_paper_figures(root, out)

    assert (out / "fig_cross_model_deep_missing_energy.png").exists()
    assert not (out / "fig_cross_model_deep_missing_energy.pdf").exists()
    assert not (out / "fig_cross_model_deep_missing_energy.svg").exists()


def test_task1_loader_canonicalizes_legacy_deepseek_model_name(tmp_path):
    root = tmp_path / "results"
    rows = [
        {
            "layer": 1,
            "definition": "parameter_flow",
            "score_type": "subspace",
            "metric": "missing_energy",
            "spearman_loss": 0.1,
        }
    ]
    _write_csv(root / "DeepSeek-v2-Lite/exp_geom/plots/task1/task1_correlation_summary.csv", rows)
    _write_csv(root / "DeepSeek-V2-Lite/exp_geom/plots/task1/task1_correlation_summary.csv", rows)

    df = _load_task1(root)

    assert set(df["model"]) == {"DeepSeek-V2-Lite"}
