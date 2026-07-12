import os
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_TAG = (
    "Train_Model-dsv2lite_Alg-sft-Data_balanced_20k_"
    "lr2e-4_gbs64_ga1_ep1_len512_r32_a128_rt1"
)


def run_submit_eval_groups(*args: str, benches: str = "livebench") -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update(
        {
            "BENCHES": benches,
            "DRY_RUN": "1",
            "FORCE_REEVAL": "1",
            "UPLOAD_CODE": "false",
        }
    )
    return subprocess.run(
        ["bash", "submit_training/submit_eval_groups.sh", *args],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )


def test_submit_eval_groups_dry_run_works_from_repo_root() -> None:
    result = run_submit_eval_groups("--train-tag", TRAIN_TAG, "--dry-run")

    assert result.returncode == 0, result.stdout
    assert "[submit]" in result.stdout


def test_submit_eval_groups_binds_eval_env_to_eval_suite_command() -> None:
    result = run_submit_eval_groups("--train-tag", TRAIN_TAG, "--dry-run")

    assert result.returncode == 0, result.stdout
    command_lines = [line for line in result.stdout.splitlines() if line.startswith("Command  :")]
    assert command_lines, result.stdout
    command = command_lines[0]
    assert "EVAL_MODEL=/cache/SavedModels/model bash eval_model_suite.sh" in command
    assert "EVAL_MODEL=/cache/SavedModels/model && bash eval_model_suite.sh" not in command


def test_submit_eval_groups_binds_pretrained_eval_env_to_eval_suite_command() -> None:
    result = run_submit_eval_groups(
        "--pretrained",
        "--model",
        "Moonlight-16B-A3B",
        "--dry-run",
        benches="math500",
    )

    assert result.returncode == 0, result.stdout
    command_lines = [line for line in result.stdout.splitlines() if line.startswith("Command  :")]
    assert command_lines, result.stdout
    command = command_lines[0]
    assert "ARCH=kimi bash ma_fetch_model_ckpt.sh && PROJECT_DIR=" in command
    assert (
        "EVAL_BASE_MODEL=1 "
        "EVAL_MODEL=/home/ma-user/work/cxw/model_ckpt/Moonlight-16B-A3B "
        "bash eval_model_suite.sh"
    ) in command
    assert "bash ma_fetch_model_ckpt.sh && bash eval_model_suite.sh" not in command
