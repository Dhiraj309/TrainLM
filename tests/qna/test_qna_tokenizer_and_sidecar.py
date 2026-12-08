"""Tests for Q&A BPE special tokens, TokenSidecar loss_mask SFT packing, and Stage 1 guards."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("transformers")

from transformers import AutoTokenizer

from trainlm import PackedBinDataset, TrainLMTrainer, TrainLMTrainingArguments
from trainlm.qna.data_prep import (
    build_builtin_stage3_trajectories,
    encode_sft_trajectory,
    pack_stage3_sft_trajectories,
    stream_stage1_corpus,
)
from trainlm.qna.presets import build_qna_model
from trainlm.qna.tokenizer import (
    ASSISTANT_TOKEN,
    END_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    PYTHON_CLOSE_TOKEN,
    PYTHON_OPEN_TOKEN,
    REQUIRED_TOOL_TOKENS,
    SEARCH_CLOSE_TOKEN,
    SEARCH_OPEN_TOKEN,
    TOOL_OUT_CLOSE_TOKEN,
    TOOL_OUT_OPEN_TOKEN,
    USER_TOKEN,
    build_qna_bpe_tokenizer,
    validate_qna_tokenizer,
)


def _sample_corpus() -> list[str]:
    return [
        "Transformers compute self attention over packed token sequences with RMSNorm.",
        "How many r characters appear in strawberry? Python counts exactly three.",
        "Web search returns concise factual snippets inside tool output tags.",
        "When retrieved documents lack the answer, abstain clearly without guessing.",
    ] * 24


def test_qna_tokenizer_single_id_special_tokens_and_roundtrip(tmp_path: Path) -> None:
    tok_dir = tmp_path / "qna_tok"
    tok = build_qna_bpe_tokenizer(_sample_corpus(), vocab_size=512, min_frequency=1, output_dir=tok_dir)
    ids = validate_qna_tokenizer(tok)
    assert set(REQUIRED_TOOL_TOKENS).issubset(ids.keys())
    assert len(set(ids.values())) == len(REQUIRED_TOOL_TOKENS)

    sample = (
        f"{USER_TOKEN}How many r's in strawberry?{END_TOKEN}"
        f"{ASSISTANT_TOKEN}{PYTHON_OPEN_TOKEN}print('strawberry'.count('r')){PYTHON_CLOSE_TOKEN}"
        f"{TOOL_OUT_OPEN_TOKEN}3{TOOL_OUT_CLOSE_TOKEN}"
        f"There are 3.{END_TOKEN}{EOS_TOKEN}"
    )
    encoded = tok.encode(sample, add_special_tokens=False)
    for token in (
        USER_TOKEN,
        ASSISTANT_TOKEN,
        PYTHON_OPEN_TOKEN,
        PYTHON_CLOSE_TOKEN,
        TOOL_OUT_OPEN_TOKEN,
        TOOL_OUT_CLOSE_TOKEN,
        END_TOKEN,
        EOS_TOKEN,
    ):
        assert ids[token] in encoded
    decoded = tok.decode(encoded, skip_special_tokens=False)
    for token in (USER_TOKEN, ASSISTANT_TOKEN, PYTHON_OPEN_TOKEN, TOOL_OUT_OPEN_TOKEN, END_TOKEN):
        assert token in decoded

    reloaded = AutoTokenizer.from_pretrained(tok_dir)
    reloaded_ids = validate_qna_tokenizer(reloaded)
    assert reloaded_ids == ids
    assert reloaded.pad_token == PAD_TOKEN
    assert reloaded.eos_token == EOS_TOKEN


def test_stage3_sft_sidecar_masks_prompts_and_tool_outputs_to_zero(tmp_path: Path) -> None:
    tok = build_qna_bpe_tokenizer(_sample_corpus(), vocab_size=512, min_frequency=1)
    vocab = tok.get_vocab()
    user_id = vocab[USER_TOKEN]
    assistant_id = vocab[ASSISTANT_TOKEN]
    tool_open_id = vocab[TOOL_OUT_OPEN_TOKEN]
    tool_close_id = vocab[TOOL_OUT_CLOSE_TOKEN]
    search_open_id = vocab[SEARCH_OPEN_TOKEN]
    search_close_id = vocab[SEARCH_CLOSE_TOKEN]
    python_open_id = vocab[PYTHON_OPEN_TOKEN]
    python_close_id = vocab[PYTHON_CLOSE_TOKEN]
    end_id = vocab[END_TOKEN]

    trajectories = build_builtin_stage3_trajectories()
    categories = {item["category"] for item in trajectories}
    assert categories == {"direct_chat", "web_search", "python_exec", "abstention"}

    for item in trajectories:
        encoded = encode_sft_trajectory(item["turns"], tok, max_length=512)
        assert encoded is not None
        inp = encoded["input_ids"]
        tgt = encoded["target_ids"]
        mask = encoded["loss_mask"]
        assert len(inp) == len(tgt) == len(mask)

        # User turn span and tool_out spans must strictly have loss_mask == 0 & target == -100.
        first_assistant = inp.index(assistant_id)
        assert inp[0] == user_id
        assert all(m == 0 for m in mask[: first_assistant + 1])
        assert all(t == -100 for t in tgt[: first_assistant + 1])

        if tool_open_id in inp:
            t_start = inp.index(tool_open_id)
            t_end = inp.index(tool_close_id)
            assert all(m == 0 for m in mask[t_start : t_end + 1])
            assert all(t == -100 for t in tgt[t_start : t_end + 1])
            # Assistant continuation + <|end|> after </|tool_out|> must be supervised.
            end_positions = [i for i, tid in enumerate(inp) if tid == end_id and i > t_end]
            assert end_positions
            assert all(mask[i] == 1 and tgt[i] == inp[i] for i in range(t_end + 1, end_positions[-1] + 1))

        if item["category"] in {"web_search", "abstention"}:
            s_open = inp.index(search_open_id)
            s_close = inp.index(search_close_id)
            assert all(mask[i] == 1 for i in range(s_open, s_close + 1))
        if item["category"] == "python_exec":
            p_open = inp.index(python_open_id)
            p_close = inp.index(python_close_id)
            assert all(mask[i] == 1 for i in range(p_open, p_close + 1))

    shard_dir = tmp_path / "stage3_shards"
    summary = pack_stage3_sft_trajectories(
        [item["turns"] for item in trajectories] * 6,
        tok,
        shard_dir,
        max_length=256,
        vocab_size=len(tok),
    )
    assert summary.has_sidecars is True
    assert len(summary.manifest_paths) >= 1

    ds = PackedBinDataset.from_directory(shard_dir, sequence_length=64)
    assert ds.has_supervision_sidecars is True
    sample = next(iter(ds))
    assert "loss_mask" in sample
    assert "attention_mask" not in sample
    assert sample["loss_mask"].dtype == torch.bool
    assert int((~sample["loss_mask"]).sum().item()) > 0
    assert int(sample["loss_mask"].sum().item()) > 0

    model = build_qna_model(
        "trainlm_qna_85m",
        vocab_size=len(tok),
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=256,
        max_position_embeddings=64,
    )
    trainer = TrainLMTrainer(
        model=model,
        args=TrainLMTrainingArguments(
            output_dir=tmp_path / "run_s3",
            accelerator="cpu",
            per_device_train_batch_size=1,
            sequence_length=64,
            max_steps=1,
            logging_steps=1,
            save_strategy="no",
            bf16=False,
            torch_compile=False,
            loss_implementation="chunked_linear",
            logits_chunk_size=64,
            optim="muon",
            lr_scheduler_type="wsd",
            z_loss_weight=1e-4,
            report_to="none",
        ),
        train_dataset=ds,
    )
    state = trainer.train()
    assert state.step == 1
    assert state.loss is not None


def test_climb_mix_requires_allow_noncommercial_guard() -> None:
    with pytest.raises(ValueError, match="allow-noncommercial"):
        next(stream_stage1_corpus(include_climb_mix=True, allow_noncommercial=False))


def test_python_edu_excluded_by_default_and_guarded_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    from trainlm.qna.data_prep import STAGE1_SMOLLM_SUBSETS

    assert all(subset != "python-edu" for _repo, subset, _w in STAGE1_SMOLLM_SUBSETS)
    with pytest.raises(ValueError, match="blob_id"):
        next(stream_stage1_corpus(include_python_edu=True, fetch_python_edu_from_s3=False))

    fake_datasets = types.ModuleType("datasets")

    def _fake_load_dataset(repo: str, subset: str | None = None, **_kwargs):
        if subset == "python-edu":
            return [{"blob_id": "abc123"}]
        return [{"text": f"Inline doc from {subset}"}]

    fake_datasets.load_dataset = _fake_load_dataset
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

    docs = list(
        stream_stage1_corpus(
            max_documents_per_source=5,
            include_python_edu=True,
            swh_fetcher=lambda blob_id: f"def fetched_{blob_id}():\n    return 42",
        )
    )
    assert "Inline doc from fineweb-edu-dedup" in docs
    assert "Inline doc from cosmopedia-v2" in docs
    assert any("def fetched_abc123" in d for d in docs)


def test_25b_direct_text_loader_gated_error_missing_columns_and_smoltalk2(tmp_path: Path) -> None:
    from trainlm.qna.data_prep import (
        CorpusSourceSpec,
        FINEPDFS_DCLM_FINEWEB_REPO,
        STARCODERDATA_REPO,
        build_stage1_25b_sources,
        stream_smoltalk2_documents,
        stream_smoltalk2_preferences,
        stream_smoltalk2_sft_trajectories,
        stream_stage1_25b_corpus,
        stream_weighted_corpus,
    )

    sources = build_stage1_25b_sources()
    repo_ids = {s.repo_id for s in sources}
    assert FINEPDFS_DCLM_FINEWEB_REPO in repo_ids
    assert STARCODERDATA_REPO in repo_ids

    def _fake_loader(repo_id: str, config_name: str | None = None, **kwargs):
        if repo_id == STARCODERDATA_REPO and not kwargs.get("token"):
            raise RuntimeError("401 Client Error: Gated dataset requires authentication.")
        if repo_id == FINEPDFS_DCLM_FINEWEB_REPO:
            return [{"text": "finepdfs sample document"}]
        if repo_id == "HuggingFaceFW/finephrase":
            return [{"phrase": "finephrase sample document"}]
        if repo_id == STARCODERDATA_REPO:
            return [{"content": f"def star_{kwargs.get('data_dir')}(): pass"}]
        if repo_id == "HuggingFaceTB/finemath":
            return [{"text": f"finemath {config_name} problem"}]
        if repo_id == "HuggingFaceTB/smoltalk2":
            if config_name == "Mid":
                return [{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}]
            if config_name == "SFT":
                return [{"messages": [{"role": "user", "content": "q"}, {"role": "tool", "content": "3"}, {"role": "assistant", "content": "ans"}]}]
            if config_name == "Preference":
                return [{"prompt": "p", "chosen": "good", "rejected": "bad"}]
        raise AssertionError(f"Unexpected dataset call: {repo_id}, {config_name}, {kwargs}")

    with pytest.raises(PermissionError, match="huggingface.co/datasets/bigcode/starcoderdata"):
        list(stream_stage1_25b_corpus(max_total_documents=5, hf_token=None, loader_fn=_fake_loader))

    mixed = list(
        stream_stage1_25b_corpus(
            max_total_documents=24,
            hf_token="hf_test_token",
            loader_fn=_fake_loader,
            enable_quality_filters=False,
        )
    )
    assert any("finepdfs" in doc for doc in mixed)
    assert any("finephrase" in doc for doc in mixed)
    assert any("star_python" in doc for doc in mixed)
    assert any("finemath" in doc for doc in mixed)

    bad_spec = (CorpusSourceSpec(repo_id="custom/broken", text_columns=("text",)),)
    with pytest.raises(ValueError, match="observed keys"):
        list(
            stream_weighted_corpus(
                bad_spec,
                loader_fn=lambda *_a, **_kw: [{"wrong_col": "x"} for _ in range(12)],
                enable_quality_filters=False,
            )
        )

    mid_docs = list(stream_smoltalk2_documents(include_builtin_traces=False, loader_fn=_fake_loader))
    assert len(mid_docs) == 1 and USER_TOKEN in mid_docs[0] and ASSISTANT_TOKEN in mid_docs[0]

    sft_turns = list(stream_smoltalk2_sft_trajectories(include_builtin_seed=False, loader_fn=_fake_loader))
    assert sft_turns[0][1]["role"] == "tool_out"

    prefs = list(stream_smoltalk2_preferences(loader_fn=_fake_loader))
    assert prefs == [{"prompt": "p", "chosen": "good", "rejected": "bad"}]

    from scripts.qna import build_tokenizer

    tok_32k_dir = tmp_path / "tok_165m"
    assert (
        build_tokenizer.main(
            ["--output-dir", str(tok_32k_dir), "--arch-preset", "trainlm_small_165m", "--vocab-size", "512", "--min-frequency", "1", "--dry-run"]
        )
        == 0
    )


def test_stage1_stage2_mix_weights_quality_scrubbers_decontam_and_chunked_resume(tmp_path: Path) -> None:
    from trainlm.qna.data_prep import (
        FINEPDFS_DCLM_FINEWEB_REPO,
        FINEPHRASE_REPO,
        FINEMATH_REPO,
        SMOLTALK2_REPO,
        STARCODERDATA_REPO,
        build_stage1_25b_sources,
        build_stage2_4b_sources,
        clean_and_filter_document,
        deduplicate_and_decontaminate_preferences,
        deduplicate_and_decontaminate_sft,
        load_pack_cursor,
        pack_stage1_texts_to_shards,
        stream_stage2_4b_corpus,
        upload_and_prune_shard_batch,
    )

    s1_sources = build_stage1_25b_sources()
    assert pytest.approx(sum(s.weight for s in s1_sources)) == 1.0
    assert pytest.approx(sum(s.weight for s in s1_sources if s.repo_id == FINEPDFS_DCLM_FINEWEB_REPO)) == 0.65
    assert pytest.approx(sum(s.weight for s in s1_sources if s.repo_id == FINEPHRASE_REPO)) == 0.15
    assert pytest.approx(sum(s.weight for s in s1_sources if s.repo_id == STARCODERDATA_REPO)) == 0.12
    assert pytest.approx(sum(s.weight for s in s1_sources if s.repo_id == FINEMATH_REPO)) == 0.08
    starcoder_w = {s.data_dir: s.weight for s in s1_sources if s.repo_id == STARCODERDATA_REPO}
    assert starcoder_w == {"python": 0.07, "markdown": 0.03, "sql": 0.01, "javascript": 0.01}

    s2_sources = build_stage2_4b_sources()
    assert pytest.approx(sum(s.weight for s in s2_sources)) == 1.0
    assert pytest.approx(sum(s.weight for s in s2_sources if s.repo_id == FINEPHRASE_REPO)) == 0.35
    assert pytest.approx(sum(s.weight for s in s2_sources if s.repo_id == FINEMATH_REPO)) == 0.25
    assert pytest.approx(sum(s.weight for s in s2_sources if s.repo_id == SMOLTALK2_REPO)) == 0.20
    assert pytest.approx(sum(s.weight for s in s2_sources if s.repo_id == STARCODERDATA_REPO)) == 0.20

    # Quality scrubbers: boilerplate removal, duplicate line filter, 5-gram filter, code filter.
    dirty_doc = (
        "Accept all cookies\n"
        "Please enable JavaScript\n"
        "Distributed language model training uses packed uint32 shards for fast sequential throughput. "
        "Grouped-query attention lowers decoding memory bandwidth across long multi-turn tool sessions. "
        "Sanitized subprocess sandboxes isolate untrusted user expressions cleanly."
    )
    cleaned = clean_and_filter_document(dirty_doc)
    assert cleaned is not None and "Accept all cookies" not in cleaned
    assert clean_and_filter_document("too short") is None
    assert clean_and_filter_document("\n".join(["Repeated filler line with many words inside."] * 8)) is None
    assert clean_and_filter_document(("alpha beta gamma delta epsilon " * 10)) is None
    assert clean_and_filter_document("x = '" + ("a" * 520) + "'", is_code=True) is None
    assert clean_and_filter_document("!@#$%^&*()_+-=[]{}|;':\",./<>? " * 10, is_code=True) is None

    # 13-gram decontamination & prompt deduplication on Stage 3 & Stage 4.
    long_eval_like = (
        "NASA and ESA launched the James Webb Space Telescope on December 25 2021 aboard an Ariane 5 rocket."
    )
    sft_items = [
        [{"role": "user", "content": long_eval_like}, {"role": "assistant", "content": "2021"}],
        [{"role": "user", "content": "Explain quicksort complexity."}, {"role": "assistant", "content": "O(n log n) average."}],
        [{"role": "user", "content": "Explain  quicksort complexity!"}, {"role": "assistant", "content": "Duplicate prompt."}],
    ]
    kept_sft = list(deduplicate_and_decontaminate_sft(sft_items))
    assert len(kept_sft) == 1 and "quicksort" in kept_sft[0][0]["content"].lower()

    pref_items = [
        {"prompt": long_eval_like, "chosen": "a", "rejected": "b"},
        {"prompt": "Summarize RoPE.", "chosen": "good", "rejected": "bad"},
        {"prompt": "Summarize RoPE!", "chosen": "dup", "rejected": "bad"},
    ]
    kept_pref = deduplicate_and_decontaminate_preferences(pref_items)
    assert len(kept_pref) == 1 and kept_pref[0]["prompt"] == "Summarize RoPE."

    # Weighted Stage 2 4b corpus streaming check.
    def _fake_s2_loader(repo_id: str, config_name: str | None = None, **kwargs):
        if repo_id == SMOLTALK2_REPO:
            return [{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]}]
        if repo_id == STARCODERDATA_REPO:
            return [{"content": "def helper(x):\n    return x * 2\n" * 10}]
        return [{"text": "High quality educational STEM prose sentence explaining calculus and linear algebra clearly. " * 4}]

    s2_docs = list(stream_stage2_4b_corpus(max_total_documents=8, hf_token="tok", loader_fn=_fake_s2_loader))
    assert len(s2_docs) >= 3

    # Chunked sequential shard packing + cursor + mock HF upload/prune + PackedBinDataset compatibility.
    tok = build_qna_bpe_tokenizer(_sample_corpus(), vocab_size=512, min_frequency=1)
    docs = [f"Document number {i}: transformers learn statistical structure across packed shards." for i in range(12)]
    out_dir = tmp_path / "chunked_shards"
    cursor_path = out_dir / "pack_cursor.json"
    uploaded_names: list[str] = []

    class _FakeHF:
        def upload_file(self, *, path_or_fileobj, path_in_repo, **_kw):
            uploaded_names.append(f"{path_in_repo}:{Path(path_or_fileobj).name}")

    def _batch_cb(batch_manifests, next_idx, tot_toks, tot_docs):
        upload_and_prune_shard_batch(
            batch_manifests,
            hf_upload_repo="owner/qna-25b",
            hf_path_prefix="stage1_25b",
            prune_local=True,
            cursor_path=cursor_path,
            next_shard_index=next_idx,
            total_tokens=tot_toks,
            total_documents=tot_docs,
            seen_documents=tot_docs,
            hf_api=_FakeHF(),
        )

    summary = pack_stage1_texts_to_shards(
        docs,
        tok,
        out_dir,
        vocab_size=len(tok),
        shard_tokens=60,
        start_shard_index=5,
        flush_every_shards=2,
        on_shard_batch=_batch_cb,
    )
    assert summary.next_shard_index > 5
    assert any("stage1_00005.manifest.json" in item for item in uploaded_names)
    assert any("stage1_00006.manifest.json" in item for item in uploaded_names)
    cursor_state = load_pack_cursor(cursor_path)
    assert cursor_state["next_shard_index"] == summary.next_shard_index
    assert list(out_dir.glob("*.bin")) == []

    # PackedBinDataset.from_directory loads multiple sequential prefixes/indices seamlessly.
    multi_dir = tmp_path / "multi_shards"
    pack_stage1_texts_to_shards(docs[:6], tok, multi_dir, vocab_size=len(tok), shard_tokens=80, start_shard_index=0)
    pack_stage1_texts_to_shards(docs[6:], tok, multi_dir, vocab_size=len(tok), shard_tokens=80, start_shard_index=10)
    ds_multi = PackedBinDataset.from_directory(multi_dir, sequence_length=16)
    assert len(list(iter(ds_multi))) >= 1

