from transformers import  AutoProcessor,AutoModelForCausalLM,AutoModelForSeq2SeqLM,AutoModelForSequenceClassification, AutoModelForMultimodalLM, TrainingArguments, Trainer, TrainerCallback, DataCollatorForSeq2Seq, DataCollatorWithPadding
import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
import math, os, glob, copy, hashlib, json, time


Head= {
    "causal_lm":      AutoModelForCausalLM,
    "seq2seq":        AutoModelForSeq2SeqLM,
    "classification": AutoModelForSequenceClassification,
    "multimodal":     AutoModelForMultimodalLM,
}

def _dtype(x):
    return getattr(torch, x) if isinstance(x, str) and x != "auto" else x

def load_model_and_processor(cfg):
    training = cfg.get("mode", "train") == "train"

    # revision = tag/commit of model_id on the Hub (e.g. a released full fine-tune);
    # processor_id: where the tokenizer comes from if model_id has none (a local checkpoint-*)
    processor = AutoProcessor.from_pretrained(cfg.get("processor_id", cfg["model_id"]),
                                              revision=None if cfg.get("processor_id") else cfg.get("revision"))
    tokenizer = getattr(processor, "tokenizer", processor)

    default_map = {"": 0} if torch.cuda.is_available() else None
    model = Head[cfg["task"]].from_pretrained(
        cfg["model_id"],
        revision=cfg.get("revision"),
        dtype=_dtype(cfg.get("dtype", "auto")),
        device_map=cfg.get("device_map", default_map),
        **cfg.get("load_kwargs", {}),
    )

    use_cache = cfg.get("use_cache", not training)
    model.config.use_cache = use_cache
    if hasattr(model.config, "text_config"):                    
        model.config.text_config.use_cache = use_cache

    if cfg.get("verbose"):
        print("Linear layer types:", sorted({n.split(".")[-1] for n, m in model.named_modules()
                                             if isinstance(m, torch.nn.Linear)}))

    quantized = cfg.get("load_kwargs", {}).get("quantization_config") is not None
    grad_ckpt = cfg.get("gradient_checkpointing", True)

    if cfg.get("adapter_path"):        # local folder or Hub repo id; adapter_revision = tag/commit on the Hub
        model = PeftModel.from_pretrained(model, cfg["adapter_path"], is_trainable=training,
                                          revision=cfg.get("adapter_revision"))
        if not training and cfg.get("merge_adapter") and not quantized:
            model = model.merge_and_unload()                     

    elif training and cfg.get("use_lora"):                       
        if quantized:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=grad_ckpt)
        elif grad_ckpt:
            model.enable_input_require_grads()
        lora = dict(cfg["lora_config"])
        if lora.get("target_modules") == "language_model_linear":       # LoRA on the text model only (no vision)
            lora["target_modules"] = language_model_linear_names(model)
        model = get_peft_model(model, LoraConfig(**lora))
        model.print_trainable_parameters()

    frozen_kw = cfg.get("must_stay_frozen", [])
    bad = [n for n, p in model.named_parameters() if p.requires_grad and any(k in n for k in frozen_kw)]
    assert not bad, f"these should be frozen but are trainable: {bad[:3]}"

    if not training:
        model.eval()

    return processor, tokenizer, model

NOT_LANGUAGE_MODEL = ("visual", "vision", "multi_modal_projector", "lm_head", "mtp")


def language_model_linear_names(model):
    """Full names of every nn.Linear of the LANGUAGE model (what "all-linear" means for a text-only editor):
    vision tower, multimodal projector and lm_head excluded. Full names, so PEFT cannot also match a vision layer
    that shares a suffix (e.g. q_proj in Gemma 3's SigLIP tower)."""
    names = [n for n, m in model.named_modules()
             if isinstance(m, torch.nn.Linear) and not any(k in n for k in NOT_LANGUAGE_MODEL)]
    assert names, "no language-model linear layers found"
    return names


def language_model_params(model):
    """Parameters of the language model (embeddings included, vision tower / projector excluded; tied weights once)."""
    seen, total = set(), 0
    for n, p in model.named_parameters():
        if any(k in n for k in ("visual", "vision", "multi_modal_projector")) or id(p) in seen:
            continue
        seen.add(id(p)); total += p.numel()
    return total


def editor_train_dataset(examples, tokenizer, max_len):
    """datasets.Dataset (input_ids, labels, attention_mask) of editor examples (prepare_health_data.editor_prompt),
    tokenised exactly as the Step 3 probe (prepare_health_data.tokenize_editor). Raises if any example > max_len."""
    from datasets import Dataset
    from prepare_health_data import tokenize_editor
    rows = [tokenize_editor(ex, tokenizer, max_len=max_len) for ex in examples]
    return Dataset.from_dict({k: [r[k] for r in rows] for k in ("input_ids", "labels", "attention_mask")})


def push_adapter_to_hub(folder, repo_name, tag=None, private=True, commit_message=None,
                        ignore_patterns=("training_args.bin", "optimizer.pt", "scheduler.pt",
                                         "rng_state.pth", "trainer_state.json")):
    """
    Upload a saved adapter folder (e.g. <output_dir>/final) to the Hugging Face Hub and tag it,
    so notebooks can load it with cfg["adapter_path"] = repo id, cfg["adapter_revision"] = tag.
    Needs a write token (`hf auth login`, or HF_TOKEN). Training-state files are not uploaded.
    Note: `private` only applies when the repo is created; an existing repo keeps its setting.
    """
    from huggingface_hub import HfApi
    api = HfApi()
    repo = api.create_repo(repo_name, private=private, exist_ok=True).repo_id
    api.upload_folder(folder_path=folder, repo_id=repo, ignore_patterns=list(ignore_patterns),
                      commit_message=commit_message or f"Upload {os.path.basename(os.path.normpath(folder))}")
    if tag:
        api.create_tag(repo, tag=tag, exist_ok=True)
    print(f"{repo} (private={api.model_info(repo).private})" + (f" tag={tag}" if tag else ""))
    return repo


def merge_adapter_to_folder(cfg, out_dir):
    """
    Base model + LoRA adapter (cfg as load_model_and_processor: model_id, revision, task, adapter_path,
    adapter_revision) merged in bf16 and saved with its processor/tokenizer to out_dir, for engines that cannot apply
    the adapter themselves (vLLM fallback). Skips the work if out_dir already holds a saved model. Returns out_dir.
    """
    if os.path.exists(os.path.join(out_dir, "config.json")):
        print("merged model already saved:", out_dir)
        return out_dir
    processor, _, model = load_model_and_processor(cfg | {"mode": "eval", "dtype": "bfloat16", "merge_adapter": True})
    assert not isinstance(model, PeftModel), "adapter was not merged"
    model.save_pretrained(out_dir, safe_serialization=True)
    processor.save_pretrained(out_dir)
    del model
    torch.cuda.empty_cache()
    print("merged model saved:", out_dir)
    return out_dir


def _adapter_files(api, repo, revision):
    """{file name: content hash (LFS sha256 or git blob id)} of a Hub repo revision, README excluded."""
    info = api.model_info(repo, revision=revision, files_metadata=True)
    return {s.rfilename: (s.lfs.sha256 if s.lfs else s.blob_id) for s in info.siblings if s.rfilename != "README.md"}


def release_adapter(repo, candidate_revision, tag, card=None, message=None):
    """
    Mark an already uploaded adapter commit as the release `tag` without re-uploading the weights. With `card`: if the
    repo's main branch holds exactly the candidate's files, a new README.md is committed to main and that commit is
    tagged (checked: identical adapter files); otherwise the candidate commit itself is tagged (old README kept).
    Returns (tagged commit sha, whether the card was updated).
    """
    from huggingface_hub import HfApi
    api = HfApi()
    want = _adapter_files(api, repo, candidate_revision)
    target, updated = candidate_revision, False
    if card is not None and _adapter_files(api, repo, "main") == want:
        target = api.upload_file(path_or_fileobj=card.encode("utf-8"), path_in_repo="README.md", repo_id=repo,
                                 commit_message=message or f"Model card for {tag}").oid
        updated = True
    elif card is not None:
        print("main differs from the candidate: tagging the candidate commit, README not updated")
    assert _adapter_files(api, repo, target) == want, "tagged commit must hold the candidate's adapter files"
    api.create_tag(repo, tag=tag, revision=target, tag_message=message, exist_ok=False)
    sha = api.model_info(repo, revision=tag).sha
    print(f"{repo}: tag {tag} -> {sha} (private={api.model_info(repo).private}, card updated={updated})")
    return sha, updated


def push_dataset_to_hub(folder, repo_name, tag=None, private=True, commit_message=None):
    """
    Upload a folder of data files as a (private) Hugging Face DATASET repo and tag it. Returns
    (repo_id, commit sha of the tag) -> record both in run_info so the exact version can be reloaded.
    `private` only applies when the repo is created; the result reports the actual setting.
    """
    from huggingface_hub import HfApi
    api = HfApi()
    repo = api.create_repo(repo_name, repo_type="dataset", private=private, exist_ok=True).repo_id
    api.upload_folder(folder_path=folder, repo_id=repo, repo_type="dataset",
                      commit_message=commit_message or f"Upload {os.path.basename(os.path.normpath(folder))}")
    if tag:
        api.create_tag(repo, tag=tag, repo_type="dataset", exist_ok=True)
    info = api.dataset_info(repo, revision=tag)
    print(f"{repo} (private={info.private}) tag={tag} sha={info.sha}")
    return repo, info.sha


def env_info():
    """Library versions and GPU of this runtime (recorded with every training/generation run)."""
    import platform, importlib.metadata as md
    info ={"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_count": torch.cuda.device_count()}
    for p in ("transformers", "accelerate", "peft", "datasets", "sacrebleu", "huggingface_hub"):
        try:
            info[p] = md.version(p)
        except md.PackageNotFoundError:
            info[p] = None
    return info


def log_step(path, name, **fields):
    """Add/replace entry `name` in a step-level JSON log (created if missing), with env_info() and a
    timestamp: used for every generation cell (training runs get env_info in run_info.json)."""
    import datetime
    log = {}
    if os.path.exists(path):
        with open(path) as f:
            log = json.load(f)
    log[name] = json.loads(json.dumps(fields, default=str)) | {
        "env": env_info(), "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(log, f, indent=2, default=str)
    return log[name]


def push_model_to_hub(folder, repo_name, tag=None, private=True, tokenizer=None, **kw):
    """
    Same as push_adapter_to_hub for a FULL model folder (e.g. a selected checkpoint-* of a full
    fine-tune). Checkpoints saved by train() have no tokenizer: pass it to save it into the
    folder first, so the Hub repo loads with cfg["model_id"] = repo, cfg["revision"] = tag.
    """
    if tokenizer is not None:
        tokenizer.save_pretrained(folder)
    return push_adapter_to_hub(folder, repo_name, tag=tag, private=private, **kw)


def _ids(id):
    return id["input_ids"] if isinstance(id,dict) else id

def setup_tokenizer(tokenizer, pad_side="right"):
    tokenizer.padding_side = pad_side
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def tokenize(row, tokenizer,max_len=None):
    target = row["completion"][0]["content"]

    prompt_text = tokenizer.apply_chat_template(row["prompt"], tokenize=False,
                                                add_generation_prompt=True, enable_thinking=False)

    full_text = tokenizer.apply_chat_template(row["prompt"] + row["completion"], tokenize=False,
                                              enable_thinking=False)
    end = full_text[full_text.rindex(target) + len(target):]

    prompt = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    answer = tokenizer(target + end, add_special_tokens=False)["input_ids"]

    full = prompt + answer
    labels = [-100] * len(prompt) + answer

    if max_len and len(full) > max_len:
        raise ValueError(f"Row longer than max_len={max_len}: {len(full)} tokens")

    return {"input_ids": full, "labels": labels, "attention_mask": [1] * len(full)}


def tokenize_seq2seq(pairs, tokenizer, max_len=256, fold=None, folds=None, seed=42, src="en"):
    """
    NLLB training set from prepare_health_data.load_nllb_pairs ({lang: en-lang dataset}),
    all directions in one shuffled dataset (columns: input_ids, attention_mask, labels, trg, row_id;
    Trainer drops trg/row_id).
      input_ids = [eng_Latn] + source + [</s>]   (identical to what generate_nllb feeds the model;
                                                  the source is norm()-ed as in generate_nllb)
      labels    = [tgt code] + target + [</s>]   (the collator builds decoder_input_ids =
                                                  [</s>, tgt code, ...], as forced_bos_token_id does)
    Built from token ids instead of the tokenizer's mutable src_lang/tgt_lang state, so every row
    gets its own target code. Pairs longer than max_len on either side are DROPPED (counted), never
    truncated. fold="A"/"B" keeps only train rows of that fold (folds = document_folds() result).
    """
    from datasets import concatenate_datasets
    from evaluate import NLLB_CODES, norm
    if fold is not None:
        assert folds is not None, "fold needs folds=document_folds(...)"
        row_fold = folds["row_fold"]
    eos, src_code = tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids(NLLB_CODES[src])

    # the hand-built source must match the tokenizer's own NLLB encoding (= the generation input)
    tokenizer.src_lang = NLLB_CODES[src]
    probe = norm(next(iter(pairs.values()))[0][src])
    built = [src_code] + tokenizer(probe, add_special_tokens=False)["input_ids"] + [eos]
    assert tokenizer(probe)["input_ids"] == built, "NLLB source format differs from the tokenizer's"

    parts, dropped = [], {}
    for lang, ds in pairs.items():
        tgt_code = tokenizer.convert_tokens_to_ids(NLLB_CODES[lang])
        n0 = len(ds)
        if fold is not None:
            ds = ds.filter(lambda r: row_fold[r["row_id"]] == fold)

        def enc(batch):
            s = tokenizer([norm(t) for t in batch[src]], add_special_tokens=False)["input_ids"]
            t = tokenizer(batch[lang], add_special_tokens=False)["input_ids"]
            ids = [[src_code] + x + [eos] for x in s]
            return {"input_ids": ids, "attention_mask": [[1] * len(x) for x in ids],
                    "labels": [[tgt_code] + y + [eos] for y in t],
                    "trg": [lang] * len(s), "row_id": batch["row_id"]}

        ds = ds.map(enc, batched=True, remove_columns=ds.column_names)
        n1 = len(ds)
        ds = ds.filter(lambda r: len(r["input_ids"]) <= max_len and len(r["labels"]) <= max_len)
        dropped[lang] = n1 - len(ds)
        print(f"{lang}: {n0} pairs" + (f" -> fold {fold}: {n1}" if fold else "") +
              f" -> {len(ds)} (dropped {dropped[lang]} over {max_len} tokens)")
        parts.append(ds)
    out = concatenate_datasets(parts).shuffle(seed=seed).flatten_indices()
    print(f"total {len(out)} pairs, dropped {sum(dropped.values())}")
    return out


def check_seq2seq_examples(ds, tokenizer, collator, k=2):
    """
    Decode k examples per target language and assert the NLLB format:
    source = eng_Latn ... </s>, labels = <tgt code> ... </s>, collator decoder_input_ids =
    </s> <tgt code> ... (what generation produces with forced_bos_token_id). Prints the examples.
    """
    from evaluate import NLLB_CODES
    eos, src_code = tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids(NLLB_CODES["en"])
    langs = sorted(set(ds["trg"]))
    for lang in langs:
        code = tokenizer.convert_tokens_to_ids(NLLB_CODES[lang])
        idx = [i for i, t in enumerate(ds["trg"]) if t == lang][:k]
        feats = [{c: ds[i][c] for c in ("input_ids", "attention_mask", "labels")} for i in idx]
        batch = collator(feats)
        for j, i in enumerate(idx):
            x, y = ds[i]["input_ids"], ds[i]["labels"]
            assert x[0] == src_code and x[-1] == eos, f"bad source format ({lang}, row {i})"
            assert y[0] == code and y[-1] == eos and y.count(code) == 1, f"bad label format ({lang}, row {i})"
            dec = batch["decoder_input_ids"][j].tolist()
            assert dec[:2] == [eos, code], \
                f"decoder inputs should start with </s> {NLLB_CODES[lang]} ({lang}, row {i}): {dec[:3]}"
            print(f"[{lang}] src: {tokenizer.decode(x)[:150]}")
            print(f"[{lang}] tgt: {tokenizer.decode(y)[:150]}")
            print(f"[{lang}] dec: {tokenizer.convert_ids_to_tokens(dec[:3])}")
    print(f"format OK for {len(langs)} languages")


class Seq2SeqCollator(DataCollatorForSeq2Seq):
    """
    DataCollatorForSeq2Seq that always returns decoder_input_ids for encoder-decoder models.
    transformers 5 dropped prepare_decoder_input_ids_from_labels from M2M100/NLLB, so the stock
    collator no longer builds them; the model would shift the labels itself, but NOT when the
    Trainer pops the labels first (label_smoothing_factor > 0) -> forward without decoder inputs.
    Same shift as the model: [decoder_start (= </s> for NLLB), labels[:-1]], -100 -> pad.
    """
    def __call__(self, features, return_tensors=None):
        batch = super().__call__(features, return_tensors)
        if "decoder_input_ids" not in batch and batch.get("labels") is not None and self.model is not None:
            labels, conf = batch["labels"], self.model.config
            dec = labels.new_full(labels.shape, conf.pad_token_id)
            dec[:, 1:] = labels[:, :-1]
            dec[:, 0] = conf.decoder_start_token_id
            batch["decoder_input_ids"] = dec.masked_fill(dec == -100, conf.pad_token_id)
        return batch


def get_collator(cfg, tokenizer, model=None):
    if cfg["task"] == "seq2seq":
        return Seq2SeqCollator(tokenizer, model=model, padding=True,   # decoder inputs for NLLB
                               label_pad_token_id=-100, pad_to_multiple_of=8)
    if cfg["task"] in ("causal_lm", "multimodal"):
        return DataCollatorForSeq2Seq(tokenizer, model=None, padding=True,
                                      label_pad_token_id=-100, pad_to_multiple_of=8)
    if cfg["task"] == "classification":
        return DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    raise ValueError(f"No collator for task {cfg['task']}")

_RUN_KEYS = ["learning_rate", "num_train_epochs", "max_steps", "per_device_train_batch_size",
             "gradient_accumulation_steps", "seed", "lr_scheduler_type", "warmup_ratio", "warmup_steps",
             "label_smoothing_factor", "weight_decay"]      # keys absent from a config are skipped


def run_fingerprint(cfg, train_ds, training_config):
    """What identifies a run: model/adapter config, training data (size + first/last rows) and
    the main hyperparameters. Stored as <output_dir>/run_info.json."""
    n = len(train_ds)
    idx = sorted(set(range(min(20, n))) | set(range(max(0, n - 20), n)))
    sample = [train_ds[i].get("input_ids", str(train_ds[i])) for i in idx]
    info = {"model_id": cfg.get("model_id"), "lora_config": cfg.get("lora_config"), "n_train": n,
            "train_sample_sha1": hashlib.sha1(json.dumps(sample, default=str).encode()).hexdigest(),
            "args": {k: training_config.get(k) for k in _RUN_KEYS if k in training_config}}
    return json.loads(json.dumps(info, default=str, sort_keys=True))   # same form as when re-read


def should_resume(output_dir, info, resume="auto"):
    """
    resume="auto": resume only if output_dir has checkpoints from the SAME run (run_info.json
    matches); checkpoints from another or an unknown run raise instead of being silently
    continued (e.g. m1_sent pointed at m1_mix's folder). resume=True/False forces the choice.
    Model-only checkpoints (save_only_model=True: no optimizer/scheduler state) cannot be resumed
    correctly (the Trainer would continue with a fresh optimizer and LR schedule): "auto" then
    restarts from scratch with a message (the same run overwrites its checkpoints); True raises.
    """
    ckpts = glob.glob(os.path.join(output_dir, "checkpoint-*"))
    if ckpts:
        last = max(ckpts, key=lambda p: int(p.rsplit("-", 1)[-1]) if p.rsplit("-", 1)[-1].isdigit() else -1)
        model_only = not any(os.path.exists(os.path.join(last, f))
                             for f in ("optimizer.pt", "optimizer.bin", "optimizer.safetensors"))
    if resume != "auto":
        if resume and ckpts and model_only:
            raise ValueError(f"{last} is a model-only checkpoint (no optimizer state): it cannot be "
                             "resumed. Use resume='auto' or False to restart the run from scratch.")
        return bool(resume) and bool(ckpts)
    if not ckpts:
        return False
    path = os.path.join(output_dir, "run_info.json")
    if not os.path.exists(path):
        raise ValueError(f"{output_dir} has checkpoints but no run_info.json (unknown run). "
                         "Use a new output_dir, or pass resume=True to continue it anyway.")
    with open(path) as f:
        saved = json.load(f)
    if saved.get("fingerprint") != info:
        raise ValueError(f"{output_dir} has checkpoints from a different run "
                         f"(run_info.json differs). Use a new output_dir for this run.")
    if model_only:
        print(f"[resume] {os.path.basename(last)} is model-only (save_only_model=True, no optimizer "
              "state), so training cannot continue from it: RESTARTING FROM SCRATCH (same run, "
              "same seed; existing checkpoints are overwritten as the new epochs are saved).")
        return False
    return True


def update_run_info(output_dir, **fields):
    """Add or replace top-level fields in <output_dir>/run_info.json (e.g. selection=..., hub=...).
    The fingerprint is left untouched, so should_resume still recognises the run."""
    path = os.path.join(output_dir, "run_info.json")
    with open(path) as f:
        info = json.load(f)
    assert "fingerprint" not in fields, "the fingerprint must not be changed"
    info.update(json.loads(json.dumps(fields, default=str)))
    with open(path, "w") as f:
        json.dump(info, f, indent=2, default=str)
    return info


def delete_checkpoints(output_dir, keep, dry_run=True):
    """
    Remove checkpoint-* folders (and final/) of a run except those in `keep` (folder names, e.g.
    ["checkpoint-1650"]). dry_run=True (default) only prints what would be removed.
    Run only after the selected checkpoint is on the Hub.
    """
    import shutil
    keep = set(keep)
    targets = sorted(p for p in glob.glob(os.path.join(output_dir, "checkpoint-*")) +
                     glob.glob(os.path.join(output_dir, "final")) if os.path.basename(p) not in keep)
    missing = [k for k in keep if not os.path.isdir(os.path.join(output_dir, k))]
    assert not missing, f"kept folders not found: {missing}"
    for p in targets:
        print(("would remove " if dry_run else "removing ") + p)
        if not dry_run:
            shutil.rmtree(p)
    return targets


class _StepTimer(TrainerCallback):
    """Wall-clock time of every optimizer step (smoke tests: seconds/step without the warm-up steps)."""
    def __init__(self):
        self.times, self._t = [], None

    def on_step_begin(self, args, state, control, **kw):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._t = time.time()

    def on_step_end(self, args, state, control, **kw):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.times.append(time.time() - self._t)


class TargetOnlyLossTrainer(Trainer):
    """
    Same causal-LM loss as the default (cross-entropy on every position whose next-token label is not -100, summed
    and divided by the number of such tokens in the accumulated batch), but the vocabulary logits are computed only
    at those positions (logits_to_keep = boolean mask) instead of over the whole prompt + target. With ~250k-token
    vocabularies the full-sequence logits dominate training memory; the loss value and gradients are unchanged.
    The lm_head is applied to those positions in chunks of `ce_chunk` under activation checkpointing, so at most one
    chunk's logits (ce_chunk x vocab) exist at a time, in the forward and in the backward pass.
    """
    loss_is_scaled_for_ga = True        # normalised below over the accumulated batch (or divided by the GA steps)
    ce_chunk = 512

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        import torch.nn.functional as F
        from torch.utils.checkpoint import checkpoint
        inputs = dict(inputs)
        labels = inputs.pop("labels")
        shift = labels[:, 1:]
        keep = torch.zeros_like(labels, dtype=torch.bool)
        keep[:, :-1] = shift != -100
        targets = shift[keep[:, :-1]]
        # run the model with lm_head = identity: "logits" are then the final hidden states at the kept positions
        base = self.accelerator.unwrap_model(model)
        base = base.get_base_model() if hasattr(base, "get_base_model") else base
        lm_head = base.lm_head
        base.lm_head = torch.nn.Identity()
        try:
            out = model(**inputs, logits_to_keep=keep, use_cache=False)
        finally:
            base.lm_head = lm_head
        hidden = out.logits.reshape(-1, out.logits.shape[-1])

        def ce_sum(h, t):
            # inside trainer.train() accelerate converts model outputs to fp32: back to the lm_head dtype (bf16)
            return F.cross_entropy(lm_head(h.to(lm_head.weight.dtype)).float(), t, reduction="sum")
        loss = hidden.new_zeros((), dtype=torch.float32)
        for i in range(0, hidden.shape[0], self.ce_chunk):
            loss = loss + checkpoint(ce_sum, hidden[i:i + self.ce_chunk], targets[i:i + self.ce_chunk],
                                     use_reentrant=False)
        if num_items_in_batch is not None:
            loss = loss / num_items_in_batch
        else:
            # current_gradient_accumulation_steps only exists inside trainer.train() (not in the memory checks)
            loss = loss / keep.sum().clamp(min=1) / getattr(self, "current_gradient_accumulation_steps", 1)
        return (loss, out) if return_outputs else loss


def _forward_backward_peak(trainer, examples):
    """Peak GPU memory (GB) of one forward + backward on `examples` (no optimizer step; gradients cleared)."""
    batch = trainer.data_collator(examples)
    batch = {k: v.to(trainer.args.device) for k, v in batch.items()}
    model = trainer.model
    # the Trainer only turns activation (gradient) checkpointing on inside trainer.train(); do it here too, with the
    # same kwargs, or this check measures a model without checkpointing (far more memory than the real run)
    args = trainer.args
    if getattr(args, "activation_checkpointing", None) or getattr(args, "gradient_checkpointing", None):
        kw = dict(getattr(args, "activation_checkpointing_kwargs", None)
                  or getattr(args, "gradient_checkpointing_kwargs", None) or {})
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable(activation_checkpointing_kwargs=kw or None)
        else:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kw or None)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    with trainer.compute_loss_context_manager():
        loss = trainer.compute_loss(model, batch)
    trainer.accelerator.backward(loss)
    model.zero_grad(set_to_none=True)
    del loss, batch
    return round(torch.cuda.max_memory_allocated() / 1e9, 2)


def longest_batch_memory_check(trainer, train_ds, per_device_batch):
    """One forward + backward on the `per_device_batch` longest training examples. Returns the length and peak GPU
    memory; raises torch.OutOfMemoryError (message includes the length) if the worst batch of the full run would not
    fit, so a long run cannot fail hours in."""
    lengths = [len(x) for x in train_ds["input_ids"]]
    idx = sorted(range(len(lengths)), key=lambda i: -lengths[i])[:per_device_batch]
    n = max(lengths[i] for i in idx)
    try:
        peak = _forward_backward_peak(trainer, [train_ds[i] for i in idx])
    except torch.OutOfMemoryError:
        oom = True
    else:
        oom = False
    if oom:
        trainer.model.zero_grad(set_to_none=True)
        raise torch.OutOfMemoryError(f"longest batch ({per_device_batch} x {n} tokens) does not fit")
    return {"longest_batch_len": n, "longest_batch_peak_gb": peak}


def memory_profile(trainer, train_ds, quantiles=(0.5, 0.9, 0.95, 0.99, 0.999, 1.0)):
    """Batch-1 forward + backward peak memory at training examples of the given length quantiles: what fits.
    Returns rows {quantile, length, n_longer, peak_gb or 'OOM'} (ids/numbers only)."""
    import gc
    lengths = [len(x) for x in train_ds["input_ids"]]
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    rows = []
    for q in quantiles:
        i = order[min(len(order) - 1, int(q * (len(order) - 1)))]
        row = {"quantile": q, "length": lengths[i], "n_longer": sum(l > lengths[i] for l in lengths)}
        try:
            row["peak_gb"] = _forward_backward_peak(trainer, [train_ds[i]])
        except torch.OutOfMemoryError:
            row["peak_gb"] = "OOM"
        trainer.model.zero_grad(set_to_none=True)
        gc.collect(); torch.cuda.empty_cache()
        print(row)
        rows.append(row)
    return rows


class DevBpcCallback(TrainerCallback):
    """
    M2 Step 4: teacher-forced dev bits per character (evaluate.editor_nll_probe) on fixed editor examples, after the
    checkpoint saves at `at_steps` and at the end of training (final weights). Rows go to
    {out_dir}/dev_bpc_step{N}.jsonl (model name 'step{N}'); the probe resumes from that file, so a run that crashed
    mid-evaluation can finish it (evaluate_saved_checkpoint in the notebook). The model is put back in train mode.
    """
    def __init__(self, examples, tokenizer, out_dir, at_steps=(40, 80)):
        self.examples, self.tokenizer, self.out_dir, self.at_steps = examples, tokenizer, out_dir, set(at_steps)
        self.done = {}

    def run(self, model, step):
        from evaluate import editor_nll_probe
        os.makedirs(self.out_dir, exist_ok=True)
        was_training = model.training
        t0 = time.time()
        rows = editor_nll_probe(model, self.tokenizer, self.examples, f"step{step}",
                                out_path=os.path.join(self.out_dir, f"dev_bpc_step{step}.jsonl"))
        if was_training:
            model.train()
        self.done[step] = round(time.time() - t0)
        print(f"[dev bpc] step {step}: {len(rows)} rows in {self.done[step]} s")

    def on_save(self, args, state, control, model=None, **kw):
        if state.global_step in self.at_steps and state.global_step not in self.done:
            self.run(model, state.global_step)

    def on_train_end(self, args, state, control, model=None, **kw):
        if state.global_step not in self.done:
            self.run(model, state.global_step)


def train(cfg, model, tokenizer, train_ds, eval_ds, training_config, smoke_test=False, smoke_steps=50,
          resume="auto", smoke_warmup=2, target_only_loss=False, callbacks=None):
    """Smoke test: smoke_steps optimizer steps, no saving/eval; trainer.smoke_stats = seconds/step over the steps
    after the first smoke_warmup, peak GPU memory, tokens per step (padded batch), projected full-run hours.
    target_only_loss: TargetOnlyLossTrainer (logits only where labels != -100; M2 editor). A smoke test then first
    checks memory on the longest training batch."""
    tc = copy.deepcopy(training_config)

    if smoke_test:
        tc["output_dir"] = tc["output_dir"].rstrip("/") + "_smoke"
        tc["max_steps"] = smoke_steps
        tc["save_strategy"] = "no"
        tc["eval_strategy"] = "no"
        tc["logging_steps"] = 5

    info = run_fingerprint(cfg, train_ds, training_config)
    do_resume = False if smoke_test else should_resume(tc["output_dir"], info, resume)
    if not smoke_test:
        os.makedirs(tc["output_dir"], exist_ok=True)
        with open(os.path.join(tc["output_dir"], "run_info.json"), "w") as f:
            json.dump({"fingerprint": info, "training_config": tc,
                       "cfg": {k: v for k, v in cfg.items() if k != "load_kwargs"},
                       "env": env_info()},            # not part of the fingerprint
                      f, indent=2, default=str)

    args = TrainingArguments(**tc)
    timer = _StepTimer()
    trainer_cls = TargetOnlyLossTrainer if target_only_loss else Trainer
    trainer = trainer_cls(model=model, args=args, train_dataset=train_ds,
                          eval_dataset=None if smoke_test else eval_ds,
                          data_collator=get_collator(cfg, tokenizer, model),
                          callbacks=([timer] if smoke_test else []) + list(callbacks or []) or None)

    mem_check = None
    if smoke_test and target_only_loss and torch.cuda.is_available():
        mem_check = longest_batch_memory_check(trainer, train_ds, tc["per_device_train_batch_size"])
        print("longest-batch memory check:", mem_check)
    if smoke_test and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=do_resume)

    if smoke_test:
        steps_done = trainer.state.global_step
        timed = timer.times[smoke_warmup:] or timer.times
        eff_batch = tc["per_device_train_batch_size"] * tc.get("gradient_accumulation_steps", 1)
        total_steps = math.ceil(len(train_ds) / eff_batch) * tc.get("num_train_epochs", 1)
        sec = sum(timed) / len(timed)
        trainer.smoke_stats = {
            "steps": steps_done, "timed_steps": len(timed), "warmup_steps_skipped": min(smoke_warmup, len(timer.times)),
            "sec_per_step": round(sec, 2), "step_times": [round(t, 2) for t in timer.times],
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2) if torch.cuda.is_available() else None,
            "eff_batch": eff_batch, "full_run_steps": total_steps,
            "full_run_hours": round(sec * total_steps / 3600, 2), **(mem_check or {})}
        print(f"~{sec:.1f}s/step (steps {smoke_warmup + 1}-{steps_done}) -> full run ~{sec * total_steps / 3600:.1f} h "
              f"({total_steps} steps); peak memory {trainer.smoke_stats['peak_mem_gb']} GB")
    else:
        final = os.path.join(tc["output_dir"], "final")
        trainer.save_model(final)
        tokenizer.save_pretrained(final)

    return trainer



    


