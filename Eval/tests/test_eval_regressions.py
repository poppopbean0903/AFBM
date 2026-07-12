import json
from pathlib import Path
from types import SimpleNamespace

from Eval import benchmark_specs
from Eval import collect_table1_results
from Eval import eval_math500_dp
from Eval import eval_policy
from Eval import evalplus_shards
from Eval import livebench_shards
from Eval import lm_eval_shards
from Eval import merge_lm_eval_results
from Eval import summarize_run
from Scripts.Inference import chat_template


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_gsm8k_prefers_flexible_extract_over_strict_match(tmp_path: Path) -> None:
    result_root = tmp_path / "run"
    _write_json(
        result_root / "gsm8k" / "model" / "results_2026-06-24.json",
        {
            "results": {
                "gsm8k": {
                    "exact_match,strict-match": 0.0,
                    "exact_match_stderr,strict-match": 0.0,
                    "exact_match,flexible-extract": 0.1766,
                    "exact_match_stderr,flexible-extract": 0.0105,
                }
            }
        },
    )

    score = collect_table1_results.collect_run(result_root).scores["GSM8K"]

    assert score.value == 0.1766
    assert score.stderr == 0.0105


def test_summary_treats_diagnostics_failure_as_failed_not_ok(tmp_path: Path) -> None:
    result_root = tmp_path / "run"
    _write_json(
        result_root / "math500" / "math500_dp_merged.json",
        {"overall": {"n": 500, "acc": 0.17}},
    )
    _write_json(
        result_root / "math500" / "diagnostics_failure.json",
        {"reason": "hit_max_tokens", "first_n_hit_max_ratio": 1.0},
    )

    summary = summarize_run.summarize(result_root)

    assert summary["benches"]["MATH500"]["status"] == "failed"
    assert summary["benches"]["MATH500"]["score"] is None
    assert "MATH500" in summary["missing"]


def test_math500_fewshot_helper_formats_problem_and_boxed_answer() -> None:
    sample = SimpleNamespace(input="What is 1+1?", target="2")

    text = eval_math500_dp.format_math500_fewshot(sample)

    assert "Problem:\nWhat is 1+1?" in text
    assert "Solution:\n\\boxed{2}" in text


def test_sft_chat_template_patch_replaces_native_template(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    _write_json(
        model_dir / "tokenizer_config.json",
        {"chat_template": "{% for message in messages %}{{ message['role'] + ': ' + message['content'] }}{% endfor %}"},
    )

    chat_template._patch_dir(str(model_dir))

    patched = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert "<|eot_id|>" in patched["chat_template"]
    assert "<|start_header_id|>" in patched["chat_template"]


def test_benchmark_specs_keep_evalscope_official_dataset_ids() -> None:
    math500 = benchmark_specs.get_spec("math500")
    gpqa = benchmark_specs.get_spec("gpqa")
    gpqa_gen = benchmark_specs.get_spec("gpqa_gen")
    gsm8k = benchmark_specs.get_spec("gsm8k")

    assert math500.task == "math_500"
    assert math500.evalscope_dataset_args["math_500"]["dataset_id"] == "AI-ModelScope/MATH-500"
    assert math500.default_num_fewshot == 0
    assert math500.evalscope_dataset_args["math_500"]["prompt_template"] == (
        benchmark_specs.MATH500_PROMPT_TEMPLATE
    )
    assert "Please reason step by step" in math500.evalscope_dataset_args["math_500"]["prompt_template"]
    # Default gpqa = lm-eval loglikelihood (base-pretrained comparable)
    assert gpqa.backend == "lm_eval"
    assert gpqa.task == "gpqa_diamond_zeroshot"
    assert gpqa.default_num_fewshot == 0
    # Generative path retained as gpqa_gen
    assert gpqa_gen.task == "gpqa_diamond"
    assert gpqa_gen.evalscope_dataset_args["gpqa_diamond"]["dataset_id"] == "AI-ModelScope/gpqa_diamond"
    assert gpqa_gen.evalscope_dataset_args["gpqa_diamond"]["few_shot_num"] == 0
    assert gpqa_gen.default_num_fewshot == 0
    assert gpqa_gen.default_max_gen_toks == 512
    assert gpqa_gen.evalscope_dataset_args["gpqa_diamond"]["prompt_template"] == (
        benchmark_specs.GPQA_PROMPT_TEMPLATE
    )
    assert "ANSWER: [LETTER]" in gpqa_gen.evalscope_dataset_args["gpqa_diamond"]["prompt_template"]
    assert "Think step by step" in gpqa_gen.evalscope_dataset_args["gpqa_diamond"]["prompt_template"]
    assert gsm8k.default_num_fewshot == 8


def test_gpqa_base_policy_uses_identity_chat_template(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    _write_json(
        model_dir / "tokenizer_config.json",
        {
            "chat_template": "{% for message in messages %}User: {{ message['content'] }}\nAssistant:{% endfor %}",
            "eos_token": "<eos>",
        },
    )
    _write_json(model_dir / "config.json", {"eos_token_id": 1, "model_type": "deepseek_v2"})

    p = eval_policy.build_policy(str(model_dir), "gpqa_gen", base_flag=1)
    assert p["num_fewshot"] == 0
    assert p["max_gen_toks"] == 512
    assert p["evalscope_chat_template"] == benchmark_specs.BASE_IDENTITY_CHAT_TEMPLATE
    assert "\n\nQuestion:" in p["stop_strings_service"]
    assert "User:" in p["stop_strings_service"]
    assert "Assistant:" in p["stop_strings_service"]


def test_math500_base_policy_uses_identity_chat_template(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    _write_json(
        model_dir / "tokenizer_config.json",
        {
            "chat_template": "{% for message in messages %}**User**: {{ message['content'] }}{% endfor %}",
            "eos_token": "<eos>",
        },
    )
    _write_json(model_dir / "config.json", {"eos_token_id": 1, "model_type": "deepseek_v2"})

    p = eval_policy.build_policy(str(model_dir), "math500", base_flag=1)

    assert p["evalscope_chat_template"] == benchmark_specs.BASE_IDENTITY_CHAT_TEMPLATE
    assert "Assistant:" in p["stop_strings_service"]


def test_math500_prompt_shared_with_dp_adapter() -> None:
    assert eval_math500_dp.MATH500_PROMPT_TEMPLATE == benchmark_specs.MATH500_PROMPT_TEMPLATE
    assert (
        eval_math500_dp.MATH500_FEWSHOT_QUERY_TEMPLATE
        == benchmark_specs.MATH500_FEWSHOT_QUERY_TEMPLATE
    )
    assert "Please reason step by step" in eval_math500_dp.MATH500_PROMPT_TEMPLATE
    assert "\\boxed{{}}" in eval_math500_dp.MATH500_PROMPT_TEMPLATE


def test_math500_dp_model_args_injects_policy_chat_template() -> None:
    merged = eval_math500_dp.model_args_with_chat_template(
        '{"precision":"torch.bfloat16"}',
        benchmark_specs.BASE_IDENTITY_CHAT_TEMPLATE,
    )

    assert json.loads(merged) == {
        "precision": "torch.bfloat16",
        "chat_template": benchmark_specs.BASE_IDENTITY_CHAT_TEMPLATE,
    }


def test_eval_policy_uses_official_fewshot_and_generation_defaults(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    _write_json(
        model_dir / "tokenizer_config.json",
        {
            "chat_template": "{% for message in messages %}User: {{ message['content'] }}\nAssistant:{% endfor %}",
            "eos_token": "<eos>",
        },
    )
    _write_json(model_dir / "config.json", {"eos_token_id": 1})

    math_policy = eval_policy.build_policy(str(model_dir), "math500", base_flag=1)
    bbh_policy = eval_policy.build_policy(str(model_dir), "bbh", base_flag=1)

    assert math_policy["num_fewshot"] == 0
    assert math_policy["num_fewshot_source"] == "benchmark_spec"
    assert bbh_policy["max_gen_toks"] == 1024
    assert bbh_policy["max_gen_toks_source"] == "benchmark_spec"
    assert bbh_policy["apply_chat_template"] is False
    assert bbh_policy["fewshot_as_multiturn"] is False
    assert "Assistant:" in bbh_policy["stop_strings_service"]


def test_sft_bbh_enables_fewshot_as_multiturn(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    _write_json(
        model_dir / "tokenizer_config.json",
        {
            "chat_template": (
                "{% for message in messages %}"
                "<|start_header_id|>{{ message['role'] }}<|end_header_id|>\n"
                "{{ message['content'] }}<|eot_id|>{% endfor %}"
            ),
            "eos_token": "<|eot_id|>",
        },
    )
    _write_json(model_dir / "config.json", {"eos_token_id": 1})

    bbh = eval_policy.build_policy(str(model_dir), "bbh", base_flag=0)
    gsm = eval_policy.build_policy(str(model_dir), "gsm8k", base_flag=0)
    mmlu = eval_policy.build_policy(str(model_dir), "mmlu", base_flag=0)

    assert bbh["apply_chat_template"] is True
    assert bbh["fewshot_as_multiturn"] is True
    assert gsm["fewshot_as_multiturn"] is True
    # MMLU is loglikelihood / no default fewshot override -> multiturn off
    assert mmlu["fewshot_as_multiturn"] is False
    assert not bbh["validation_error"]


def test_build_generation_config_adds_repetition_for_deepseek_v2(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    _write_json(model_dir / "config.json", {"model_type": "deepseek_v2", "eos_token_id": 100001})

    cfg = eval_policy.build_generation_config(
        model_dir=str(model_dir),
        max_tokens=128,
        eos_token_id=100001,
        stop_strings=["<eos>"],
        vllm=False,
        base_model=True,
    )

    assert cfg["repetition_penalty"] == 1.1
    assert cfg["extra_body"]["repetition_penalty"] == 1.1
    assert cfg["extra_body"]["no_repeat_ngram_size"] == 12
    assert cfg["extra_body"]["eos_token_id"] == 100001


def test_build_generation_config_skips_repetition_for_sft(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    _write_json(model_dir / "config.json", {"model_type": "deepseek_v2"})

    cfg = eval_policy.build_generation_config(
        model_dir=str(model_dir),
        max_tokens=128,
        eos_token_id=100001,
        base_model=False,
    )

    assert "repetition_penalty" not in cfg


def test_build_generation_config_skips_repetition_for_live_code_bench(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    _write_json(model_dir / "config.json", {"model_type": "deepseek_v3", "eos_token_id": 1})

    cfg = eval_policy.build_generation_config(
        model_dir=str(model_dir),
        max_tokens=128,
        eos_token_id=1,
        base_model=True,
        bench="live_code_bench",
    )

    assert "repetition_penalty" not in cfg
    assert "no_repeat_ngram_size" not in cfg["extra_body"]


def test_live_code_bench_base_stops_are_eos_only(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    _write_json(
        model_dir / "tokenizer_config.json",
        {"eos_token": "<｜end▁of▁sentence｜>"},
    )
    _write_json(model_dir / "config.json", {"eos_token_id": 100001})

    p = eval_policy.build_policy(str(model_dir), "live_code_bench", base_flag=1)

    assert p["stop_strings_service"] == ["<｜end▁of▁sentence｜>"]


def test_sft_policy_fails_native_template_without_mutating(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    native = "{% for message in messages %}User: {{ message['content'] }}\nAssistant:{% endfor %}"
    _write_json(model_dir / "tokenizer_config.json", {"chat_template": native})

    policy = eval_policy.build_policy(str(model_dir), "gsm8k", base_flag=0)

    after = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert "chat_template" in policy["validation_error"]
    assert after["chat_template"] == native


def test_evalplus_sparse_ids_are_sharded_by_actual_task_ids() -> None:
    ranges = evalplus_shards.ranges_from_task_numbers([2, 3, 4, 6, 7, 799, 800, 809], 3)

    assert ranges == [(2, 5), (6, 8), (799, 810)]


def test_lm_eval_shards_cover_all_samples_without_overlap() -> None:
    shards = lm_eval_shards.plan_sample_shards(
        "mmlu_pro",
        8,
        limit=32,
    )
    seen: set[tuple[str, int]] = set()
    for shard in shards:
        for task, idxs in shard.items():
            for idx in idxs:
                key = (task, idx)
                assert key not in seen
                seen.add(key)
    assert len(seen) == 32


def test_merge_lm_eval_results_weighted_average(tmp_path: Path) -> None:
    s0 = tmp_path / "s0"
    s1 = tmp_path / "s1"
    for d, score, n in ((s0, 1.0, 2), (s1, 0.0, 2)):
        d.mkdir()
        payload = {
            "results": {
                "mmlu_pro_math": {
                    "name": "mmlu_pro_math",
                    "sample_len": n,
                    "exact_match,custom-extract": score,
                    "exact_match_stderr,custom-extract": 0.0,
                }
            },
            "model_name_sanitized": "model",
        }
        (d / "results_a.json").write_text(json.dumps(payload), encoding="utf-8")
    merged = merge_lm_eval_results.merge_shard_results([s0, s1])
    assert merged["results"]["mmlu_pro_math"]["sample_len"] == 4
    assert merged["results"]["mmlu_pro_math"]["exact_match,custom-extract"] == 0.5


def test_livebench_uses_ground_truth_judgment_and_category_average(tmp_path: Path) -> None:
    result_root = tmp_path / "run"
    judgment = result_root / "livebench" / "data" / "live_bench" / "math" / "task_a" / "model_judgment" / "ground_truth_judgment.jsonl"
    judgment.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"model": "m", "score": 1.0, "task": "task_a", "category": "math", "question_id": "1"},
        {"model": "m", "score": 0.0, "task": "task_a", "category": "math", "question_id": "2"},
        {"model": "m", "score": 0.25, "task": "task_b", "category": "instruction_following", "question_id": "3"},
    ]
    judgment.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    score = collect_table1_results.collect_run(result_root).scores["Livebench"]

    assert score.value == 0.375


def test_livebench_vllm_server_plan_groups_npus_by_tp() -> None:
    plan = livebench_shards.plan_vllm_servers(
        ["0", "1", "2", "3", "4", "5", "6", "7"],
        server_tp=2,
        data_parallel=0,
        base_port=8200,
    )

    assert [(p.rank, p.npus, p.port) for p in plan] == [
        (0, ("0", "1"), 8200),
        (1, ("2", "3"), 8201),
        (2, ("4", "5"), 8202),
        (3, ("6", "7"), 8203),
    ]


def test_livebench_merge_shard_answer_files_rewrites_model_id(tmp_path: Path) -> None:
    answer_dir = tmp_path / "data" / "live_bench" / "math" / "task_a" / "model_answer"
    answer_dir.mkdir(parents=True)
    rows0 = [
        {"question_id": "q2", "model_id": "eval_model_shard0", "choices": [{"turns": ["b"]}]},
    ]
    rows1 = [
        {"question_id": "q1", "model_id": "eval_model_shard1", "choices": [{"turns": ["a"]}]},
        {"question_id": "q2", "model_id": "eval_model_shard1", "choices": [{"turns": ["b2"]}]},
    ]
    (answer_dir / "eval_model_shard0.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows0) + "\n",
        encoding="utf-8",
    )
    (answer_dir / "eval_model_shard1.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows1) + "\n",
        encoding="utf-8",
    )

    out = livebench_shards.merge_answer_shards_in_directory(
        answer_dir,
        final_model_id="eval_model",
        shard_model_ids=["eval_model_shard0", "eval_model_shard1"],
    )

    merged = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["question_id"] for r in merged] == ["q1", "q2"]
    assert {r["model_id"] for r in merged} == {"eval_model"}
    assert merged[1]["choices"][0]["turns"] == ["b2"]


def test_bbh_missing_answer_phrase_triggers_fail_reason() -> None:
    from Eval import eval_diagnostics

    records = [
        {
            "output_tokens": 10,
            "time_sec": None,
            "extracted_answer": "",
            "correct": 0.0,
            "hit_max_tokens": False,
            "stop_reason": "custom_stop",
            "full_output": "I think it is 24.",
        }
        for _ in range(5)
    ]
    stats = eval_diagnostics.compute_stats(records, bench="bbh")
    assert stats["bbh_answer_phrase_hit_rate"] == 0.0
    reasons = eval_diagnostics.check_bench_fail_reasons(stats, "bbh")
    assert reasons and reasons[0]["reason"] == "bbh_missing_answer_phrase"


def test_gpqa_invalid_letter_triggers_fail_reason() -> None:
    from Eval import eval_diagnostics

    records = [
        {
            "output_tokens": 10,
            "time_sec": None,
            "extracted_answer": letter,
            "correct": 0.0,
            "hit_max_tokens": False,
            "stop_reason": "custom_stop",
            "full_output": f"Assistant: {letter}",
        }
        for letter in ("E", "I", "E", "I", "E", "I")
    ]
    stats = eval_diagnostics.compute_stats(records, bench="gpqa")
    assert stats["gpqa_invalid_letter_rate"] == 1.0
    reasons = eval_diagnostics.check_bench_fail_reasons(stats, "gpqa")
    assert reasons and reasons[0]["reason"] == "gpqa_invalid_letter"


def test_evalplus_injects_model_eos_into_provider_utility(tmp_path: Path, monkeypatch) -> None:
    from evalplus.provider import utility as util

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    from Eval import run_evalplus_codegen as wrap

    monkeypatch.setattr(wrap, "_eos_stop_strings", lambda _p: ["<｜end▁of▁sentence｜>", "[EOS]"])
    before = list(util.EOS)
    try:
        wrap._inject_eos_into_evalplus_stops(str(model_dir))
        assert "<｜end▁of▁sentence｜>" in util.EOS
        assert "[EOS]" in util.EOS
    finally:
        util.EOS[:] = before
        # EOS may have been reassigned to a new list
        if util.EOS is not before and isinstance(util.EOS, list):
            util.EOS = before
