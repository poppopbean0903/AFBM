import os
import subprocess
from pathlib import Path


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INVESTIGATION_DIR = Path(ROOT) / "Investigation"


def _bash(script: str) -> str:
    env = os.environ.copy()
    env["INV_MODEL_ROOT"] = "/models"
    result = subprocess.run(
        ["bash", "-c", script],
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return result.stdout.strip()


def test_16b_alias_expands_to_both_model_paths():
    out = _bash("source Investigation/model_presets.sh; inv_expand_model_specs 16b")

    assert out.splitlines() == [
        "DeepSeek-MoE-16B|/models/DeepSeek-MoE-16B",
        "Moonlight-16B-A3B|/models/Moonlight-16B-A3B",
    ]


def test_named_model_and_absolute_path_resolve_to_name_path_pairs():
    out = _bash(
        "source Investigation/model_presets.sh; "
        "inv_expand_model_specs 'DeepSeek-MoE-16B,/custom/Moonlight-16B-A3B/'"
    )

    assert out.splitlines() == [
        "DeepSeek-MoE-16B|/models/DeepSeek-MoE-16B",
        "Moonlight-16B-A3B|/custom/Moonlight-16B-A3B/",
    ]


def test_shell_entrypoints_include_optional_task5_stage():
    for script_name in ("run_all.sh", "run_experiment.sh"):
        text = (INVESTIGATION_DIR / script_name).read_text(encoding="utf-8")

        assert 'SKIP_TASK5="${SKIP_TASK5:-false}"' in text
        assert "run_task5_alignment_overlap.py" in text
        assert "--output_dir \"$task5_dir\"" in text
        assert "--plots_dir \"$geom_plots_dir\"" in text
