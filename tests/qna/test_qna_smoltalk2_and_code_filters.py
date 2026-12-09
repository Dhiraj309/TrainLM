"""Tests for Stage 2 SmolTalk2 caps/long-doc blend, Stage 3 English allowlist, Python syntax filter, and DataClean interop."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("transformers")

from trainlm import PackedBinDataset
from trainlm.qna.data_prep import (
    DEFAULT_EVAL_BENCHMARK_PATH,
    FINEPDFS_DCLM_FINEWEB_REPO,
    SMOLTALK2_MID_EXCLUDED_TOKENS,
    SMOLTALK2_REPO,
    SMOLTALK2_SFT_ENGLISH_ALLOWLIST,
    SWALLOW_CODE_V2_REPO,
    SWALLOW_MATH_V2_REPO,
    build_stage1_25b_sources,
    build_stage2_4b_sources,
    clean_and_filter_document,
    encode_sft_trajectory,
    iter_custom_sft_trajectories,
    iter_custom_text_dataset,
    load_custom_preference_pairs,
    pack_stage3_sft_trajectories,
    passes_python_syntax_filter,
    stream_smoltalk2_documents,
    stream_smoltalk2_sft_trajectories,
    stream_stage2_4b_corpus,
)
from trainlm.qna.tokenizer import (
    ASSISTANT_TOKEN,
    END_TOKEN,
    TOOL_OUT_CLOSE_TOKEN,
    TOOL_OUT_OPEN_TOKEN,
    USER_TOKEN,
    build_qna_bpe_tokenizer,
)


def _tiny_qna_tokenizer(tmp_path: Path):
    corpus = [
        "Transformers compute self attention over packed sequence blocks.",
        "FinePDFs clean English documents support 4096 context window training.",
        "Python syntax filter drops broken code before tokenization.",
        "Short factual answers avoid hallucination when tool snippets lack evidence.",
    ] * 24
    return build_qna_bpe_tokenizer(
        corpus,
        vocab_size=512,
        min_frequency=1,
        output_dir=tmp_path / "tok",
    )


def test_python_syntax_compile_filter_and_stage1_flags() -> None:
    valid_py = (
        "def count_vowels(text: str) -> int:\n"
        "    pattern = r'\\d+'\n"
        "    return sum(1 for ch in text.lower() if ch in 'aeiou') + len(pattern) * 0\n"
        "result = count_vowels('strawberry') + len('padding for minimum document length threshold in quality filter check')\n"
    )
    assert passes_python_syntax_filter(valid_py) is True
    assert clean_and_filter_document(valid_py, is_code=True, is_python=True) is not None

    broken_py = (
        "def broken_func(x:\n"
        "    for i in range(10)\n"
        "        print(i)\n"
        "# padding comment to satisfy min doc chars without valid python syntax at all 1234567890\n"
    )
    assert passes_python_syntax_filter(broken_py) is False
    assert clean_and_filter_document(broken_py, is_code=True, is_python=True) is None

    # Non-python code should not be rejected by Python compile() filter.
    sql_doc = (
        "SELECT users.id, articles.title, articles.score FROM curated_articles AS articles "
        "JOIN users ON users.id = articles.author_id WHERE articles.score > 0.85 "
        "AND articles.language = 'en' ORDER BY articles.score DESC LIMIT 50;"
    )
    assert clean_and_filter_document(sql_doc, is_code=True, is_python=False) is not None

    specs = build_stage1_25b_sources()
    by_sub = {s.data_dir: s for s in specs if s.data_dir is not None}
    assert by_sub["python"].is_python is True
    assert by_sub["markdown"].is_python is False
    assert by_sub["sql"].is_python is False


def test_stage2_smoltalk2_mid_filters_think_and_caps_length_and_preserves_2k_4k_docs(tmp_path: Path) -> None:
    tok = _tiny_qna_tokenizer(tmp_path)
    opened_configs: list[str | None] = []

    short_clean = {
        "messages": [
            {"role": "user", "content": "Explain why QK-norm helps deep transformer training stability."},
            {"role": "assistant", "content": "QK-norm bounds attention logits so high learning rates stay stable."},
        ]
    }
    think_row = {
        "messages": [
            {"role": "user", "content": "Compute 19 * 23."},
            {"role": "assistant", "content": "<think>step by step internal monologue...</think>437"},
        ]
    }
    oversized_row = {
        "messages": [
            {"role": "user", "content": "Write a huge essay."},
            {"role": "assistant", "content": "word " * 350},
        ]
    }

    def _fake_split_names(*_args, **_kwargs) -> list[str]:
        return [
            "Llama_Nemotron_Post_Training_Dataset_reasoning_r1",
            "OpenThoughts3_1.2M",
            "smoltalk-multilingual-8languages_lang_5_no_think",
            "smoltalk-smollm3_everyday-conversations_no_think",
        ]

    def _fake_loader(repo_id: str, name: str | None = None, **kwargs):
        assert repo_id == SMOLTALK2_REPO
        opened_configs.append(kwargs.get("split"))
        return [short_clean, think_row, oversized_row]

    docs = list(
        stream_smoltalk2_documents(
            split_group="Mid",
            max_examples=10,
            max_chars=5_000,
            max_tokens=150,
            tokenizer=tok,
            include_think=False,
            include_multilingual=False,
            blend_long_english_docs=False,
            include_builtin_traces=False,
            split_names_fn=_fake_split_names,
            loader_fn=_fake_loader,
        )
    )
    assert opened_configs == ["smoltalk-smollm3_everyday-conversations_no_think"]
    for bad in SMOLTALK2_MID_EXCLUDED_TOKENS:
        assert all(bad not in str(cfg).lower() for cfg in opened_configs)
    assert len(docs) == 1
    assert "QK-norm bounds attention logits" in docs[0]
    assert "<think>" not in docs[0]

    # Backward-compatible default source builder retains 35/25/20/20 weights,
    # while include_long_english_docs + Swallow options work when enabled.
    default_specs = build_stage2_4b_sources()
    assert abs(sum(s.weight for s in default_specs) - 1.0) < 1e-6
    assert len(default_specs) == 5

    swallow_specs = build_stage2_4b_sources(
        math_source="swallow_math_v2",
        code_source="swallow_code_v2",
        include_long_english_docs=True,
    )
    assert abs(sum(s.weight for s in swallow_specs) - 1.0) < 1e-6
    repos = {s.repo_id for s in swallow_specs}
    assert SWALLOW_MATH_V2_REPO in repos
    assert SWALLOW_CODE_V2_REPO in repos
    assert FINEPDFS_DCLM_FINEWEB_REPO in repos

    long_2k_4k_text = " ".join(
        f"Chapter {i}: metric alpha_{i * 11} balances gradient norm beta_{i * 17} and schedule step gamma_{i * 23}."
        for i in range(110)
    )
    too_short_long_slot = "Too short for 2K-4K slot."

    def _fake_mix_loader(repo_id: str, name: str | None = None, data_dir: str | None = None, **_kwargs):
        if repo_id == FINEPDFS_DCLM_FINEWEB_REPO:
            return [{"text": too_short_long_slot}] + [{"text": long_2k_4k_text} for _ in range(4)]
        if repo_id == SWALLOW_MATH_V2_REPO:
            return [
                {
                    "text": (
                        "Theorem 1 states that any continuous strictly convex quadratic objective "
                        "possesses a unique global minimizer under Euclidean L2 regularization constraints."
                    )
                }
            ] * 4
        if repo_id == SWALLOW_CODE_V2_REPO:
            return [
                {"code": "def broken(x:\n  return x\n" + ("# unique_comment " + "".join(f"w{k} " for k in range(30)))},
                {"code": "def square(x: int) -> int:\n    return x * x\nprint(square(12), 'long enough valid python sample for quality checks')"},
            ] * 3
        if repo_id == SMOLTALK2_REPO:
            return [short_clean, think_row] * 3
        return [
            {
                "text": (
                    "FinePhrase synthetic tutorial: RMSNorm normalizes activations cleanly before "
                    "linear projections, keeping attention entropy well behaved during pretraining."
                )
            }
        ] * 4

    mix_docs = list(
        stream_stage2_4b_corpus(
            max_total_documents=20,
            math_source="swallow_math_v2",
            code_source="swallow_code_v2",
            include_long_english_docs=True,
            smoltalk2_max_chars=5_000,
            smoltalk2_max_tokens=150,
            tokenizer=tok,
            loader_fn=_fake_mix_loader,
        )
    )
    assert any(len(doc) >= 6_000 for doc in mix_docs)
    assert all("<think>" not in doc for doc in mix_docs)
    assert all("def broken(x:" not in doc for doc in mix_docs)


def test_stage3_smoltalk2_sft_english_allowlist_and_skip_oversized_no_truncate(tmp_path: Path) -> None:
    tok = _tiny_qna_tokenizer(tmp_path)
    opened_splits: list[str | None] = []

    def _fake_split_names(*_args, **_kwargs) -> list[str]:
        return [
            "smoltalk-multilingual-8languages_lang_5_no_think",
            "LongAlign-64k",
            "OpenThoughts3-1.2M_think",
            "smoltalk-smollm3_everyday-conversations_no_think",
            "OpenHermes-2.5_no_think",
        ]

    fits_traj = {
        "messages": [
            {"role": "user", "content": "Say hello concisely."},
            {"role": "assistant", "content": "Hello."},
        ]
    }
    oversized_traj = {
        "messages": [
            {"role": "user", "content": "Write a very long document."},
            {"role": "assistant", "content": "long token sequence " * 80},
        ]
    }

    def _fake_loader(repo_id: str, name: str | None = None, **kwargs):
        assert repo_id == SMOLTALK2_REPO
        opened_splits.append(kwargs.get("split"))
        return [oversized_traj, fits_traj]

    trajs = list(
        stream_smoltalk2_sft_trajectories(
            max_examples=12,
            tool_mix_ratio=0.5,
            tokenizer=tok,
            max_length=128,
            include_think=False,
            include_multilingual=False,
            split_names_fn=_fake_split_names,
            loader_fn=_fake_loader,
        )
    )
    assert set(opened_splits) == {
        "smoltalk-smollm3_everyday-conversations_no_think",
        "OpenHermes-2.5_no_think",
    }
    assert set(opened_splits).issubset(set(SMOLTALK2_SFT_ENGLISH_ALLOWLIST))
    assert "smoltalk-multilingual-8languages_lang_5_no_think" not in opened_splits
    assert "LongAlign-64k" not in opened_splits
    assert "OpenThoughts3-1.2M_think" not in opened_splits
    assert len(trajs) >= 6
    # Oversized trajectory was skipped before packing, while concise + mixed tool traces survived.
    assert any(t[0]["content"] == "Say hello concisely." for t in trajs)
    assert all("long token sequence long token sequence long token sequence" not in t[-1]["content"] for t in trajs)
    assert any(
        TOOL_OUT_OPEN_TOKEN in turn["content"] or "<|python|>" in turn["content"] or "<|search|>" in turn["content"]
        for traj in trajs
        for turn in traj
    )

    # Direct encode/pack check: skip_if_exceeds_max_length=True drops oversized instead of chopping mid-turn.
    assert (
        encode_sft_trajectory(
            oversized_traj["messages"],
            tok,
            max_length=48,
            skip_if_exceeds_max_length=True,
        )
        is None
    )
    out_dir = tmp_path / "stage3_packed"
    summary = pack_stage3_sft_trajectories(
        [oversized_traj["messages"], fits_traj["messages"], fits_traj["messages"], fits_traj["messages"]],
        tok,
        out_dir,
        max_length=48,
        vocab_size=len(tok),
        skip_if_exceeds_max_length=True,
    )
    assert summary.total_documents == 3
    assert summary.has_sidecars is True
    ds = PackedBinDataset.from_directory(out_dir, sequence_length=32)
    sample = next(iter(ds))
    decoded = tok.decode(sample["input_ids"].tolist(), skip_special_tokens=False)
    assert decoded.rstrip().endswith(END_TOKEN) or END_TOKEN in decoded
    assert USER_TOKEN in decoded and ASSISTANT_TOKEN in decoded


def test_dataclean_custom_dataset_interoperability_and_cli(tmp_path: Path) -> None:
    from scripts.qna import prepare_data

    tok = _tiny_qna_tokenizer(tmp_path)
    tok_dir = tmp_path / "tok"

    # 1. Stage 1 custom local JSONL.gz + cursor resume.
    s1_jsonl = tmp_path / "dataclean_stage1.jsonl.gz"
    s1_rows = [
        {
            "cleaned_text": (
                f"Curated DataClean sample document {i} explains how grouped-query attention reduces "
                f"KV cache memory bandwidth while preserving long-context recall across distributed worker rank {i}."
            )
        }
        for i in range(6)
    ]
    with gzip.open(s1_jsonl, "wt", encoding="utf-8") as gz:
        for row in s1_rows:
            gz.write(json.dumps(row) + "\n")

    cursor_file = tmp_path / "s1_cursor.json"
    s1_out = tmp_path / "s1_shards"
    assert (
        prepare_data.main(
            [
                "--stage",
                "stage1",
                "--stage1-custom-dataset",
                str(s1_jsonl),
                "--custom-text-col",
                "cleaned_text",
                "--tokenizer-dir",
                str(tok_dir),
                "--output-dir",
                str(s1_out),
                "--max-docs-per-source",
                "3",
                "--cursor-file",
                str(cursor_file),
            ]
        )
        == 0
    )
    cursor_data = json.loads(cursor_file.read_text(encoding="utf-8"))
    assert cursor_data["total_documents"] == 3
    assert (
        prepare_data.main(
            [
                "--stage",
                "stage1",
                "--stage1-custom-dataset",
                str(s1_jsonl),
                "--custom-text-col",
                "cleaned_text",
                "--tokenizer-dir",
                str(tok_dir),
                "--output-dir",
                str(s1_out),
                "--max-docs-per-source",
                "3",
                "--cursor-file",
                str(cursor_file),
            ]
        )
        == 0
    )
    assert len(list(PackedBinDataset.from_directory(s1_out, sequence_length=64))) > 0

    # 2. Stage 2 custom JSONL: filters eval leak + <think> and respects --smoltalk2-max-chars.
    eval_items = json.loads(Path(DEFAULT_EVAL_BENCHMARK_PATH).read_text(encoding="utf-8"))["items"]
    leak_prompt = max((item["prompt"] for item in eval_items), key=lambda p: len(p.split()))
    s2_jsonl = tmp_path / "dataclean_stage2.jsonl"
    s2_rows = [
        {"text": leak_prompt + " Detailed historical background note examining early distributed shard attention kernels."},
        {"text": "<think>internal reasoning chain</think> Final concise derivation explaining why bounded attention weights stabilize optimization."},
        {
            "text": (
                "Clean analytical explanation from DataClean without reasoning dumps: RoPE scaling "
                "to theta=500000 preserves relative phase resolution over 4096-token windows across deep decoder models."
            )
        },
    ]
    s2_jsonl.write_text("\n".join(json.dumps(r) for r in s2_rows) + "\n", encoding="utf-8")
    s2_docs = list(
        iter_custom_text_dataset(
            s2_jsonl,
            enable_quality_filters=True,
            decontaminate_eval=True,
            max_chars=1000,
            exclude_think=True,
        )
    )
    assert len(s2_docs) == 1
    assert "DataClean without reasoning dumps" in s2_docs[0]

    # 3. Stage 3 custom SFT JSONL via CLI -> TokenSidecar shards.
    s3_jsonl = tmp_path / "dataclean_stage3.jsonl"
    s3_rows = [
        {
            "messages": [
                {"role": "user", "content": "Count r in strawberry."},
                {"role": "assistant", "content": f"<|python|>print('strawberry'.count('r'))</|python|>{TOOL_OUT_OPEN_TOKEN}3{TOOL_OUT_CLOSE_TOKEN}There are 3.{END_TOKEN}"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "Explain RMSNorm."},
                {"role": "assistant", "content": "RMSNorm normalizes hidden activations cleanly by root mean square."},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "Huge prompt"},
                {"role": "assistant", "content": "too long " * 120},
            ]
        },
    ]
    s3_jsonl.write_text("\n".join(json.dumps(r) for r in s3_rows) + "\n", encoding="utf-8")
    s3_out = tmp_path / "s3_shards"
    assert (
        prepare_data.main(
            [
                "--stage",
                "stage3",
                "--stage3-custom-dataset",
                str(s3_jsonl),
                "--tokenizer-dir",
                str(tok_dir),
                "--output-dir",
                str(s3_out),
                "--seq-len",
                "64",
            ]
        )
        == 0
    )
    s3_ds = PackedBinDataset.from_directory(s3_out, sequence_length=32)
    assert s3_ds.has_supervision_sidecars is True
    s3_samples = list(s3_ds)
    assert len(s3_samples) >= 1
    assert "loss_mask" in s3_samples[0]

    # 4. Stage 4 custom preferences (JSONL + repo::config loader).
    s4_in = tmp_path / "dataclean_pref.jsonl"
    s4_in.write_text(
        json.dumps(
            {
                "prompt": "Capital of Japan?",
                "chosen": [{"role": "assistant", "content": "Tokyo."}],
                "rejected": [{"role": "assistant", "content": "Osaka."}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    s4_out = tmp_path / "s4_merged.jsonl"
    assert (
        prepare_data.main(
            [
                "--stage",
                "stage4",
                "--stage4-preference-jsonl",
                str(s4_in),
                "--output-dir",
                str(tmp_path),
                "--preference-out",
                str(s4_out),
            ]
        )
        == 0
    )
    merged_lines = [json.loads(line) for line in s4_out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(item["prompt"] == "Capital of Japan?" for item in merged_lines)

    seen_repo_cfg: list[tuple[str, str | None]] = []

    def _fake_pref_loader(repo_id: str, config_name: str | None = None, **_kwargs):
        seen_repo_cfg.append((repo_id, config_name))
        return [
            {
                "prompt": "What is 2+2?",
                "chosen": [{"role": "assistant", "content": "4."}],
                "rejected": [{"role": "assistant", "content": "5."}],
            }
        ]

    loaded_prefs = load_custom_preference_pairs("org/dataclean-prefs::en_clean", loader_fn=_fake_pref_loader)
    assert seen_repo_cfg == [("org/dataclean-prefs", "en_clean")]
    assert loaded_prefs[0]["prompt"] == "What is 2+2?"

    # Optional Parquet test if pyarrow is present in environment.
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        return
    pq_path = tmp_path / "dataclean_s3.parquet"
    table = pa.table(
        {
            "messages": [
                json.dumps(
                    [
                        {"role": "user", "content": "Explain RMSNorm."},
                        {"role": "assistant", "content": "RMSNorm normalizes by root-mean-square magnitude."},
                    ]
                )
            ]
        }
    )
    pq.write_table(table, pq_path)
    pq_trajs = list(iter_custom_sft_trajectories(pq_path, tokenizer=tok, max_length=128))
    assert len(pq_trajs) == 1
    assert pq_trajs[0][0]["content"] == "Explain RMSNorm."


def test_pull_assets_explicit_v1_and_packed_bin_dataset(tmp_path: Path) -> None:
    import shutil

    from scripts.qna import pull_assets

    tok = _tiny_qna_tokenizer(tmp_path)
    src_s3 = tmp_path / "src_repo" / "stage3_sft"
    src_s3.mkdir(parents=True)
    pack_stage3_sft_trajectories(
        [
            [
                {"role": "user", "content": "Count r in strawberry."},
                {
                    "role": "assistant",
                    "content": (
                        f"<|python|>print('strawberry'.count('r'))</|python|>"
                        f"{TOOL_OUT_OPEN_TOKEN}3{TOOL_OUT_CLOSE_TOKEN}There are 3.{END_TOKEN}"
                    ),
                },
            ]
        ]
        * 4,
        tok,
        src_s3,
        max_length=256,
        vocab_size=len(tok),
    )

    def _fake_snapshot(*, repo_id: str, local_dir: str, allow_patterns=None, token=None):
        del repo_id, allow_patterns, token
        dest = Path(local_dir) / "stage3_sft"
        dest.mkdir(parents=True, exist_ok=True)
        for item in src_s3.iterdir():
            if item.is_file():
                shutil.copy2(item, dest / item.name)

    pulled_dir = tmp_path / "pulled_s3"
    res = pull_assets.pull_asset(
        "owner/trainlm-qna-shards",
        asset="stage3",
        output_dir=pulled_dir,
        snapshot_fn=_fake_snapshot,
    )
    assert res["verification"]["manifest_count"] == 1
    ds = PackedBinDataset.from_directory(pulled_dir, sequence_length=32)
    assert ds.has_supervision_sidecars is True
    samples = list(ds)
    assert len(samples) >= 1 and "loss_mask" in samples[0]

