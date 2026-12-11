from datasets import load_dataset
import numpy as np
import re, unicodedata
import random
from collections import Counter

ZW = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
LANG = {"en": "English", "am": "Amharic", "ha": "Hausa",
        "sw": "Swahili", "yo": "Yoruba", "zu": "Zulu"}
# AFRIDOC-MT revision used to build data/ (data/manifest.json "dataset_sha");
# same value as evaluate.AFRIDOC_REVISION (kept separate: the COMET worker env lacks `datasets`).
AFRIDOC_REVISION = "8ae06a3f73aa9194a0d29b32e6c1037b3f9420fb"

def clean_row(row,languages):
  c_row={}
  for lang in languages:
    text=row[lang] or ""
    text = unicodedata.normalize("NFC", text)
    text=ZW.sub("",text)
    text=CTRL.sub("",text)
    text = re.sub(r"[ \t\u00a0]+", " ", text)      
    text = re.sub(r"\n{3,}", "\n\n", text)  

    c_row[lang]= text.strip()
  
  return c_row


def filter_by_length(data, tok, max_len):
    kept, dropped = [], Counter()
    for ex in data:
        ids = tok.apply_chat_template(ex["prompt"] + ex["completion"],
                                      tokenize=True, enable_thinking=False)
        ids = ids["input_ids"] if isinstance(ids, dict) else ids
        ex["n_tokens"] = len(ids)
        if ex["n_tokens"] <= max_len:
            kept.append(ex)
        else:   # older records have only 'lang' (= target), source is English
            dropped[(ex.get("src", "en"), ex.get("trg") or ex["lang"], ex["level"])] += 1
    print("dropped:", dict(dropped))
    return kept

def check_pair(text1,text2):
  if not text1 or not text2:
    return False
  if text1==text2:
    return False
  
  return True


def token_len(col,tokenizer,lang,batch=512):
  out=[]

  for i in range(0,len(col),batch):
    batch_col=col[i:i+batch]
    out+=[len(x) for x in tokenizer(batch_col,add_special_tokens=False)["input_ids"]]
  
  return np.array(out)
  

def load_mt_dataset(name, config, split, lang1,lang2,tokenizer,is_test=False,revision=AFRIDOC_REVISION):
  # revision pins the HF dataset version (pass None for the latest)
  dataset=load_dataset(name,config,split=split,revision=revision).select_columns([lang1,lang2])
  dataset = dataset.map(lambda r, i: {"row_id": i}, with_indices=True) 
  dataset = dataset.map(clean_row, fn_kwargs={"languages": [lang1, lang2]})
  if not is_test:
    print("data size before ",len(dataset[lang1]),len(dataset[lang2]))
    dataset = dataset.filter(lambda row: check_pair(row[lang1],row[lang2]))
    total_tokens= token_len(dataset[lang1],tokenizer,lang1) + token_len(dataset[lang2],tokenizer,lang2)
    dataset = dataset.add_column("n_tokens", total_tokens.tolist())
    p=np.percentile(total_tokens,[50,95,99])
    print(f"Token size: p50={p[0]:.0f}  p95={p[1]:.0f}  p99={p[2]:.0f}  max={total_tokens.max()}")
    
    print("data size after ", len(dataset[lang1]),len(dataset[lang2]))
  return dataset

def convert_row_to_prompt_translate_psy(row,src,trg,level):
  source_lang,target_lang=LANG[src],LANG[trg]
  source_text,target_text=row[src],row[trg]
  system=(f"You are a professional {source_lang} to {target_lang} translator. "
            f"Your goal is to accurately convey the meaning and nuances of the "
            f"original {source_lang} text while adhering to {target_lang} grammar, "
            f"vocabulary, and cultural sensitivities. Produce only the "
            f"{target_lang} translation, without any additional explanations "
            "or commentary. "
  )
  user=(f"Please translate the following {source_lang} text into "
            f"{target_lang}: {source_text}.\n\nTranslation:"
        )
  return {
        "id": f"{level}-{row['row_id']}-{src}-{trg}", "lang": trg, "src": src, "trg": trg,
        "level": level, "row_id": row["row_id"],
        "prompt": [{"role": "system", "content": system},
                   {"role": "user", "content": user}],
        "completion": [{"role": "assistant", "content": target_text}],
    }


def build_lang_pair_dataset(model,dataset,src,trg,direc,level):
  p_dataset=[]
  if model=="TranslatePsy":
    if direc=="ONE":
      p_dataset.extend(dataset.map(convert_row_to_prompt_translate_psy,fn_kwargs={"src":src,"trg":trg,"level":level},remove_columns=dataset.column_names))
    elif direc=="BOTH":
      p_dataset.extend(dataset.map(convert_row_to_prompt_translate_psy,fn_kwargs={"src":src,"trg":trg,"level":level},remove_columns=dataset.column_names))
      p_dataset.extend(dataset.map(convert_row_to_prompt_translate_psy,fn_kwargs={"src":trg,"trg":src,"level":level},remove_columns=dataset.column_names))
    else:
      raise ValueError(f"DIrection not supported: {direc}")
  else:
    raise ValueError(f"Model not supported: {model}")
  return p_dataset

def build_dataset(model,datasets,src_langs,trg_langs,direc,level,seed=42):
  data=[]
  for i in range(len(src_langs)):
    src,trg,dataset=src_langs[i],trg_langs[i],datasets[i]
    data+=build_lang_pair_dataset(model,dataset,src,trg,direc,level)

  random.seed(seed)
  random.shuffle(data)

  return data


# ----------------------------------------------------------------------------- M2: NLLB data
AFRIDOC_DATASET = "masakhane/AfriDocMT"
TARGETS = ("am", "ha", "sw", "yo", "zu")


def load_nllb_pairs(split, tokenizer, langs=TARGETS, config="health", revision=AFRIDOC_REVISION):
  """
  {lang: en-lang pairs} for NLLB, cleaned and filtered exactly like the M1 data
  (load_mt_dataset: NFC, zero-width/control chars, empty or identical pairs removed).
  Each dataset keeps row_id (= index in the raw split), so test/val ids stay 'sent-{row_id}-en-{lang}'.
  """
  return {lang: load_mt_dataset(AFRIDOC_DATASET, config, split, "en", lang, tokenizer, revision=revision)
          for lang in langs}


def nllb_length_report(pairs, tokenizer, max_len=256):
  """
  Token lengths as NLLB sees them (incl. the language code and </s>, i.e. +2), per language and
  side: p50/p95/p99/max, number of pairs over max_len (these are dropped, not truncated, by
  finetune.tokenize_seq2seq) and tokens per word.
  """
  import pandas as pd
  rows = []
  for lang, ds in pairs.items():
    over = np.zeros(len(ds), dtype=bool)
    for side in ("en", lang):
      n = token_len(ds[side], tokenizer, side) + 2
      over |= n > max_len
      words = sum(len(t.split()) for t in ds[side])
      p = np.percentile(n, [50, 95, 99])
      rows.append({"lang": lang, "side": "source" if side == "en" else "target",
                   "p50": int(p[0]), "p95": int(p[1]), "p99": int(p[2]), "max": int(n.max()),
                   f"over_{max_len}": int((n > max_len).sum()),
                   "tokens_per_word": round(float((n - 2).sum()) / max(words, 1), 2)})
    rows.append({"lang": lang, "side": "pair", f"over_{max_len}": int(over.sum())})
  return pd.DataFrame(rows).set_index(["lang", "side"])


def tokenizer_fertility(tokenizers, texts):
  """
  Tokens per whitespace word (no special tokens) for several tokenizers on the SAME texts.
  tokenizers: {name: tokenizer}; texts: {lang: list of strings} (e.g. training references).
  Returns a DataFrame (lang x tokenizer). Use it for NLLB vs TranslatePsy vs editor candidates.
  """
  import pandas as pd
  out = {}
  for name, tok in tokenizers.items():
    tok = getattr(tok, "tokenizer", tok)                     # processor -> tokenizer
    out[name] = {lang: round(float(token_len(list(t), tok, lang).sum()) /
                             max(sum(len(x.split()) for x in t), 1), 2)
                 for lang, t in texts.items()}
  return pd.DataFrame(out)


def document_folds(seed=42, revision=AFRIDOC_REVISION, path=None, config="health", doc_config="doc_health"):
  """
  Cross-fitting split of the TRAIN split into folds "A"/"B" by DOCUMENT (sentences of one
  document never end up in different folds). Sentences are mapped to documents with the same
  realignment as the evaluation (evaluate.map_rows_to_docs, strict). Documents are shuffled with
  `seed`, then assigned largest first to the fold with fewer sentences, so the folds have about the
  same number of sentences. Also reports English sentences that occur in both folds (repeated
  boilerplate in different documents = possible leakage between folds).
  Returns {"row_fold": [fold per train row_id], "doc_fold": [...], ...}; saved as JSON to `path`.
  """
  import json
  from datasets import load_dataset
  from evaluate import map_rows_to_docs, norm
  units = load_dataset(AFRIDOC_DATASET, config, split="train", revision=revision)
  docs = load_dataset(AFRIDOC_DATASET, doc_config, split="train", revision=revision)
  doc_of = map_rows_to_docs(units["en"], docs["en"])
  size = Counter(doc_of)
  order = list(range(len(docs)))
  random.Random(seed).shuffle(order)
  order.sort(key=lambda d: size[d], reverse=True)            # stable: ties keep the shuffled order
  doc_fold, count = [None] * len(docs), {"A": 0, "B": 0}
  for d in order:
    f = min(count, key=lambda k: (count[k], k))
    doc_fold[d] = f
    count[f] += size[d]
  row_fold = [doc_fold[d] for d in doc_of]

  sents = {f: Counter(norm(t) for t, rf in zip(units["en"], row_fold) if rf == f and norm(t)) for f in "AB"}
  shared = set(sents["A"]) & set(sents["B"])
  report = {"sentences": dict(count), "documents": dict(Counter(doc_fold)),
            "shared_en_sentences": len(shared),
            "shared_en_rows": {f: sum(sents[f][s] for s in shared) for f in "AB"}}
  print("[folds]", report)
  folds = {"seed": seed, "revision": revision, "config": config, "doc_config": doc_config,
           "report": report, "doc_fold": doc_fold, "row_fold": row_fold}
  if path:
    with open(path, "w", encoding="utf-8") as f:
      json.dump(folds, f)
  return folds


def doc_positions(split, revision=AFRIDOC_REVISION, config="health", doc_config="doc_health"):
  """{row_id: (doc_id, position_in_doc)} for a 'health' split, from the same strict realignment as
  the evaluation (map_rows_to_docs): lets Step 4 rebuild documents / numbered chunks in order."""
  from datasets import load_dataset
  from evaluate import map_rows_to_docs
  units = load_dataset(AFRIDOC_DATASET, config, split=split, revision=revision)
  docs = load_dataset(AFRIDOC_DATASET, doc_config, split=split, revision=revision)
  doc_of = map_rows_to_docs(units["en"], docs["en"])
  pos, seen = {}, Counter()
  for row, d in enumerate(doc_of):
    pos[row] = (d, seen[d])
    seen[d] += 1
  return pos


def fold_shared_rows(folds, revision=AFRIDOC_REVISION, config="health"):
  """Train row_ids whose English sentence (norm) also occurs in the OTHER fold: a fold model has
  seen that sentence + reference although it never saw the document (flag, decide in Step 4)."""
  from datasets import load_dataset
  from evaluate import norm
  en = [norm(t) for t in load_dataset(AFRIDOC_DATASET, config, split="train", revision=revision)["en"]]
  by_fold = {f: {t for t, rf in zip(en, folds["row_fold"]) if rf == f and t} for f in "AB"}
  return {i for i, (t, f) in enumerate(zip(en, folds["row_fold"])) if t and t in by_fold["B" if f == "A" else "A"]}


# ----------------------------------------------------------------------------- extra test sets
# Test sets with other translators/references than AFRIDOC-MT (side track). All pinned.
EXTRA_TEST_SETS = {
  "tico19": {
    "repo": "gmnlp/tico19", "revision": "55d70dc0b1d1d0b2151c5e22815d823fedac3f2f", "split": "test",
    "langs": ("am", "ha", "sw", "zu"),
    "license": "translations CC0; English sources CC BY-SA 3.0/2.5, CC BY 4.0 (PubMed) or public (CMU)",
    "groups": "19 source documents (stringID prefix)",
    "notes": "COVID-19/health, 2,100 sentences; no Yoruba. Public since 2020 (also on OPUS), so it may be in "
             "NLLB/TranslatePsy training data (not verifiable); 0 exact English overlap with AFRIDOC-MT health. "
             "References: am 8 translators, ha 1, sw/zu 32.",
  },
  "flores200": {
    "repo": "facebook/flores", "revision": "71abf77d8b7beb5cfef59898d6b24d92ab7654fc", "split": "devtest",
    "langs": ("am", "ha", "sw", "yo", "zu"),
    "license": "CC BY-SA 4.0 (gated on the Hub: accept the terms once)",
    "groups": "source articles (URL)",
    "notes": "General domain (Wikinews/Wikijunior/Wikivoyage), 1,012 sentences. FLORES-200 devtest is "
             "TranslatePsy's main benchmark (its data-mix choices were made on FLORES/BOUQuET/SMOL test "
             "results) and NLLB's standard test set (NLLB used the dev split during development).",
  },
  "openwho": {
    "repo": "raphaelmerx/openwho", "revision": "26d3188a42668115f5fd99a07db2cc2de709a713", "split": "train",
    "langs": (), "license": "CC BY-NC 4.0", "groups": "course/section/subsection",
    "notes": "Dropped: too few sentences for our languages (see openwho_coverage). Claims to be shielded from crawling.",
  },
}
OPENWHO_ISO3 = {"am": "amh", "ha": "hau", "sw": "swa", "yo": "yor", "zu": "zul"}
TICO_SOURCE_TYPES = {"CMU": "conversation (CMU)", "PubMed": "scientific (PubMed)", "Wikinews": "news (Wikinews)",
                     "Wikipedia_handpicked": "Wikipedia", "wiki": "Wikipedia", "Wikisource": "Wikisource"}


def _csv_unquote(s):
  """TICO-19 files mix raw text and CSV-quoted fields (wrapped in double quotes, inner quotes
  doubled): undo the CSV quoting only when the field is a valid quoted CSV field."""
  s = " ".join(str(s).split())
  if len(s) >= 2 and s[0] == '"' and s[-1] == '"' and '"' not in s[1:-1].replace('""', ""):
    s = s[1:-1].replace('""', '"').strip()
  return s


def load_tico19(langs=None, split=None, revision=None):
  """
  TICO-19 test as ONE dataset shaped like the AFRIDOC test units: row_id, en, <lang>..., plus
  doc (source document = stringID prefix), source_type, string_id, url, license.
  The column NAMES differ between TICO files, so columns are read by position. The English
  source is repeated in every language file and differs only by CSV quoting; after unquoting,
  the first language's English is used for all (rows where another file still differs are
  returned in info["english_differs"] and should be listed in the paper).
  Cleaning: clean_row (as for AFRIDOC), no filtering. Returns (dataset, info).
  """
  import csv
  import pandas as pd
  from datasets import Dataset
  from huggingface_hub import hf_hub_download
  meta = EXTRA_TEST_SETS["tico19"]
  langs, split, revision = list(langs or meta["langs"]), split or meta["split"], revision or meta["revision"]
  cols = ["src_lang", "tgt_lang", "en", "tgt", "string_id", "url", "license", "translator"]
  frames = {}
  for lang in langs:
    p = hf_hub_download(meta["repo"], f"{split}/{split}.en-{lang}.tsv", repo_type="dataset", revision=revision)
    df = pd.read_csv(p, sep="\t", quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False)
    assert df.shape[1] == len(cols), f"{lang}: unexpected TICO-19 columns {list(df.columns)}"
    df.columns = cols
    frames[lang] = df
  base = frames[langs[0]]
  for lang, df in frames.items():
    assert (df.string_id.values == base.string_id.values).all(), f"{lang}: rows not aligned with {langs[0]}"
  en = {lang: [_csv_unquote(x) for x in df.en] for lang, df in frames.items()}
  differs = [{"row_id": i, "string_id": base.string_id[i], **{l: en[l][i] for l in langs}}
             for i in range(len(base)) if len({en[l][i] for l in langs}) > 1]
  doc = base.string_id.str.rsplit(":", n=1).str[0]
  data = {"row_id": list(range(len(base))), "en": en[langs[0]], "doc": list(doc),
          "source_type": [TICO_SOURCE_TYPES.get(d.rsplit("_", 1)[0], d) for d in doc],
          "string_id": list(base.string_id), "url": list(base.url), "license": list(base.license)}
  for lang, df in frames.items():
    data[lang] = [_csv_unquote(x) for x in df.tgt]
  ds = Dataset.from_dict(data).map(clean_row, fn_kwargs={"languages": ["en", *langs]})
  info = {"set": "tico19", "split": split, "revision": revision, "n": len(ds), "langs": langs,
          "groups": len(set(doc)), "english_differs": differs,
          "translators": {l: int(frames[l].translator.nunique()) for l in langs},
          "empty_targets": {l: sum(not t for t in ds[l]) for l in langs}}
  print(f"[tico19] {len(ds)} rows, {info['groups']} documents, English differs across files in "
        f"{len(differs)} rows, empty targets {info['empty_targets']}")
  return ds, info


def load_flores(langs=None, split=None, revision=None):
  """
  FLORES-200 (facebook/flores, original release) as ONE dataset shaped like the AFRIDOC test units:
  row_id, en, <lang>..., plus doc (source article URL), domain, topic, flores_id.
  Gated: the Hugging Face account behind HF_TOKEN must have accepted the terms.
  Cleaning: clean_row, no filtering. Returns (dataset, info).
  """
  from datasets import Dataset, load_dataset
  from evaluate import NLLB_CODES
  meta = EXTRA_TEST_SETS["flores200"]
  langs, split, revision = list(langs or meta["langs"]), split or meta["split"], revision or meta["revision"]
  raw = {l: load_dataset(meta["repo"], NLLB_CODES[l], split=split, revision=revision).to_dict()
         for l in ["en", *langs]}
  en = raw["en"]
  for l in langs:
    assert raw[l]["id"] == en["id"] and raw[l]["URL"] == en["URL"], f"{l}: FLORES rows not aligned with English"
  data = {"row_id": list(range(len(en["id"]))), "flores_id": en["id"], "doc": en["URL"], "domain": en["domain"],
          "topic": en["topic"], "en": en["sentence"]} | {l: raw[l]["sentence"] for l in langs}
  ds = Dataset.from_dict(data).map(clean_row, fn_kwargs={"languages": ["en", *langs]})
  info = {"set": "flores200", "split": split, "revision": revision, "n": len(ds), "langs": langs,
          "groups": len(set(en["URL"])), "empty_targets": {l: sum(not t for t in ds[l]) for l in langs},
          "domains": dict(Counter(en["domain"]))}
  print(f"[flores200] {len(ds)} rows, {info['groups']} articles, empty targets {info['empty_targets']}")
  return ds, info


def openwho_coverage(langs=TARGETS, revision=None):
  """Sentences / documents per language in OpenWHO (sentence configs 'sent__<iso3>'), at the pinned revision."""
  import pandas as pd
  from datasets import load_dataset
  from huggingface_hub import HfApi
  meta = EXTRA_TEST_SETS["openwho"]
  revision = revision or meta["revision"]
  files = HfApi().list_repo_files(meta["repo"], repo_type="dataset", revision=revision)
  rows = []
  for lang in langs:
    cfg = f"sent__{OPENWHO_ISO3[lang]}"
    if not any(f.startswith(cfg + "/") for f in files):
      rows.append({"lang": lang, "config": cfg, "sentences": 0, "documents": 0})
      continue
    d = load_dataset(meta["repo"], cfg, split="train", revision=revision).to_pandas()
    rows.append({"lang": lang, "config": cfg, "sentences": len(d),
                 "documents": d.groupby(["course_id", "section_index", "subsection_index"]).ngroups})
  return pd.DataFrame(rows).set_index("lang")


def overlap_report(units, splits=("train", "validation", "test"), config="health", revision=AFRIDOC_REVISION):
  """Exact English overlap (lower-cased, whitespace-normalised) of a test set with AFRIDOC-MT splits."""
  from datasets import load_dataset
  key = lambda s: " ".join(unicodedata.normalize("NFC", s or "").lower().split())
  test = [key(s) for s in units["en"]]
  out = {}
  for split in splits:
    seen = {key(s) for s in load_dataset(AFRIDOC_DATASET, config, split=split, revision=revision)["en"]}
    out[f"in_afridoc_{split}"] = sum(t in seen for t in test)
  return out


def source_overlap(units, others):
  """
  Exact source overlap (English, lower-cased, NFC, whitespace-normalised): {name: sorted row_ids of `units`
  whose English sentence also occurs in others[name]} for others = {name: dataset or list of English strings}.
  Used to exclude TICO-19 dev rows from the M2 selection set (vs TICO-19 test, AFRIDOC train, FLORES devtest).
  """
  key = lambda s: " ".join(unicodedata.normalize("NFC", s or "").lower().split())
  mine = [key(s) for s in units["en"]]
  out = {}
  for name, other in others.items():
    seen = {key(s) for s in (other["en"] if hasattr(other, "column_names") or isinstance(other, dict) else other)}
    out[name] = [i for i, t in enumerate(mine) if t and t in seen]
  return out


def extra_pairs_and_positions(units, langs):
  """
  For a sentence-level test set from load_tico19 / load_flores: ({lang: dataset(row_id, en, lang) with
  non-empty source and reference}, {row_id: (doc, position_in_doc)}) -> the inputs evaluate.draft_records
  needs, so drafts for these sets have the same record format as the AFRIDOC drafts (doc = TICO-19
  document id / FLORES article URL, position = order within it).
  """
  ids = extra_row_ids(units, langs)
  pairs = {l: units.select(ids[l]).select_columns(["row_id", "en", l]) for l in langs}
  pos, seen = {}, Counter()
  for row, doc in zip(units["row_id"], units["doc"]):
    pos[row] = (doc, seen[doc])
    seen[doc] += 1
  return pairs, pos


def m2_report_sets(outputs_dir="outputs", m2_outputs=None):
  """
  Inputs for evaluate.m2_report: AFRIDOC-MT test (sentences; groups = its 61 documents), TICO-19 test
  (groups = 19 documents) and FLORES-200 devtest (groups = articles), with the existing system outputs
  (<outputs_dir>/, /tico19/, /flores200/). m2_outputs = {dataset: {"m2_on_bare": path, "m2_on_ft": path}}
  adds M2 once it exists. comet_dataset = the key the existing COMET caches were built with.
  """
  import os
  import evaluate as ev
  afr_units, afr_docs = ev.load_eval_splits("sent")
  tico, _ = load_tico19()
  flores, _ = load_flores()
  base = ["zs_2b", "m1_mix", "nllb600_zs", "nllb600_ft"]
  paths = lambda sub: {s: os.path.join(outputs_dir, sub, f"{s}_sent.jsonl") for s in base}
  sets = {"afridoc": {"units": afr_units, "langs": list(ev.LANGS), "comet_dataset": None, "outputs": paths(""),
                      "groups": ev.map_rows_to_docs(afr_units["en"], afr_docs["en"])},
          "tico19": {"units": tico, "langs": ["am", "ha", "sw", "zu"], "comet_dataset": "tico19", "outputs": paths("tico19"),
                     "groups": list(tico["doc"])},
          "flores200": {"units": flores, "langs": list(ev.LANGS), "comet_dataset": "flores200", "outputs": paths("flores200"),
                        "groups": list(flores["doc"])}}
  for ds, d in (m2_outputs or {}).items():
    sets[ds]["outputs"].update(d)
  return sets


def number_audit_sets(outputs_dir="outputs", step2_drafts=None):
  """
  Every saved output for evaluate.run_number_audit, with document groups for resampling:
  AFRIDOC sentences (4 systems) and chunks (zero-shot, M1), TICO-19 test, FLORES-200 devtest (4 systems),
  Step 1 validation (bare NLLB, NLLB-ft epoch 5; references restricted to the translated rows).
  step2_drafts = {dataset name: {system: path}} adds the Step 2 drafts once they exist.
  """
  import os
  import evaluate as ev
  base = ["zs_2b", "m1_mix", "nllb600_zs", "nllb600_ft"]
  p = lambda sub, names, suffix="_sent": {s: os.path.join(outputs_dir, sub, f"{s}{suffix}.jsonl") for s in names}
  sent, sent_docs = ev.load_eval_splits("sent")
  chunk, chunk_docs = ev.load_eval_splits("chunk")
  val, val_docs = ev.load_eval_splits("sent", split="validation")
  tico, _ = load_tico19()
  flores, _ = load_flores()
  sets = {
    "afridoc_sent": {"units": sent, "langs": list(ev.LANGS), "outputs": p("", base),
                     "groups": ev.map_rows_to_docs(sent["en"], sent_docs["en"])},
    "afridoc_chunk": {"units": chunk, "langs": list(ev.LANGS), "outputs": p("", ["zs_2b", "m1_mix"], "_chunk"),
                      "groups": ev.map_rows_to_docs(chunk["en"], chunk_docs["en"])},
    "tico19": {"units": tico, "langs": ["am", "ha", "sw", "zu"], "outputs": p("tico19", base), "groups": list(tico["doc"])},
    "flores200": {"units": flores, "langs": list(ev.LANGS), "outputs": p("flores200", base), "groups": list(flores["doc"])},
    "afridoc_validation": {"units": val, "langs": list(ev.LANGS), "reference_rows_from_outputs": True,
                           "outputs": {"nllb600_zs": os.path.join(outputs_dir, "dev_nllb600_zs.jsonl"),
                                       "nllb600_ft": os.path.join(outputs_dir, "dev_nllb600_ft_checkpoint-2750.jsonl")},
                           "groups": ev.map_rows_to_docs(val["en"], val_docs["en"])},
  }
  for name, d in (step2_drafts or {}).items():
    sets[name] = d
  return sets


def extra_row_ids(units, langs):
  """{lang: row_ids with a non-empty source and reference} -> generate only these."""
  return {l: [i for i, (s, t) in enumerate(zip(units["en"], units[l])) if s and t] for l in langs}


def extra_test_records(units, langs, level="sent"):
  """TranslatePsy prompt records (same prompt and id scheme as the AFRIDOC test records)."""
  ids = extra_row_ids(units, langs)
  return [convert_row_to_prompt_translate_psy(units[i], "en", l, level) for l in langs for i in ids[l]]





# ----------------------------------------------------------------------------- M2 Steps 3-4: editor chunks and prompts
# The post-editor sees an English chunk of 3-5 consecutive sentences of one document plus the numbered NLLB draft,
# and writes the numbered target. Step 3 (base screening) and Step 4 (training) use exactly these functions.
EDITOR_PROMPT_VERSION = "editor-prompt-v1"
EDITOR_TEMPLATES = {
  "version": EDITOR_PROMPT_VERSION,
  "chat_system": "You are a professional English-to-{L} medical translator and post-editor.",
  "chat_user_draft": ("Below is an English text and a draft {L} translation, both numbered by sentence. "
                      "Correct the draft so that it is an accurate, fluent {L} translation of the English. "
                      "Keep the numbering: one line per sentence. Output only the corrected {L} text.\n\n"
                      "English:\n{source}\n\nDraft {L}:\n{draft}"),
  "chat_user_nodraft": ("Translate the English text below into {L}. It is numbered by sentence. "
                        "Keep the numbering: one line per sentence. Output only the {L} translation.\n\n"
                        "English:\n{source}"),
  "plain_draft": "English:\n{source}\n\nDraft {L} translation:\n{draft}\n\nCorrected {L} translation:\n",
  "plain_nodraft": "English:\n{source}\n\n{L} translation:\n",
  "chat_options": "apply_chat_template(add_generation_prompt=True, enable_thinking=False); target + end-of-turn",
  "plain_options": "BOS (if the tokenizer has one) + prompt; target + EOS",
}
NOT_FOR_SCREENING = ("test", "devtest")       # splits that must never reach Step 3/4 selection


def _one_line(s):
  return " ".join(unicodedata.normalize("NFC", s or "").split())


def numbered(lines):
  """'1. first\\n2. second' (each sentence NFC-normalised and on one line)."""
  return "\n".join(f"{i}. {_one_line(s)}" for i, s in enumerate(lines, 1))


def chunk_sizes(n, min_n=3, max_n=5):
  """Split n consecutive sentences into as few chunks as possible with min_n..max_n sentences each, sizes as
  equal as possible (larger first). n <= max_n -> one chunk (also when n < min_n: a short document)."""
  if n <= max_n:
    return [n]
  k = -(-n // max_n)
  base, extra = divmod(n, k)
  sizes = [base + 1] * extra + [base] * (k - extra)
  assert min(sizes) >= min_n and max(sizes) <= max_n and sum(sizes) == n
  return sizes


def editor_chunks(records, min_n=3, max_n=5):
  """
  Draft records (evaluate.draft_records; one per sentence) -> chunks of 3-5 consecutive sentences of one document,
  in document order (position_in_doc). Deterministic. Chunk id: {dataset}-{split}-chunk-{doc}-{k}-en-{lang}
  (+ the draft system, so ft and bare drafts of the same text get different ids).
  """
  groups = {}
  for r in records:
    key = (r["dataset"], r["split"], r["draft_system"], r["trg"], str(r["doc_id"]))
    groups.setdefault(key, []).append(r)
  chunks = []
  for (ds, split, system, lang, doc) in sorted(groups):
    rs = sorted(groups[ds, split, system, lang, doc], key=lambda r: r["position_in_doc"])
    i = 0
    for k, n in enumerate(chunk_sizes(len(rs), min_n, max_n)):
      part, i = rs[i:i + n], i + n
      chunks.append({"id": f"{ds}-{split}-chunk-{doc}-{k}-en-{lang}-{system}", "dataset": ds, "split": split,
                     "draft_system": system, "trg": lang, "doc_id": doc, "chunk_index": k, "n_sentences": n,
                     "fold": part[0].get("fold"), "row_ids": [r["row_id"] for r in part],
                     "source": [r["source"] for r in part], "draft": [r["draft"] for r in part],
                     "reference": [r["reference"] for r in part]})
  return chunks


def sample_probe_chunks(chunks, n_per_lang=100, seed=42):
  """
  n_per_lang chunks per (dataset, language), fixed seed, independent of the order of `chunks` (sorted by id first),
  so every model is probed on the same chunks. Refuses test splits (never used for any Step 3/4 decision).
  """
  bad = [c["id"] for c in chunks if c["split"] in NOT_FOR_SCREENING]
  if bad:
    raise ValueError(f"{len(bad)} chunks from a test split (e.g. {bad[0]}): not allowed for screening/selection")
  out = []
  for ds, lang in sorted({(c["dataset"], c["trg"]) for c in chunks}):
    pool = sorted((c for c in chunks if c["dataset"] == ds and c["trg"] == lang), key=lambda c: c["id"])
    out += random.Random(f"{seed}-{ds}-{lang}").sample(pool, min(n_per_lang, len(pool)))
  return out


def editor_prompt(chunk, style, with_draft=True):
  """
  One editor example. style 'chat' (instruct models: system + user messages) or 'plain' (base models: one string).
  with_draft=False drops the draft (the probe's source-only condition). target = numbered reference.
  """
  T, L = EDITOR_TEMPLATES, LANG[chunk["trg"]]
  key = "draft" if with_draft else "nodraft"
  fill = {"L": L, "source": numbered(chunk["source"]), "draft": numbered(chunk["draft"]) if with_draft else None}
  if style == "chat":
    prompt = [{"role": "system", "content": T["chat_system"].format(**fill)},
              {"role": "user", "content": T[f"chat_user_{key}"].format(**fill)}]
  elif style == "plain":
    prompt = T[f"plain_{key}"].format(**fill)
  else:
    raise ValueError(f"style must be 'chat' or 'plain', not {style!r}")
  return {"id": chunk["id"], "dataset": chunk["dataset"], "split": chunk["split"], "trg": chunk["trg"],
          "style": style, "with_draft": with_draft, "n_sentences": len(chunk["source"]),
          "prompt": prompt, "target": numbered(chunk["reference"])}


def tokenize_editor(example, tokenizer, max_len=None):
  """
  Token ids of an editor example, identical for the Step 3 probe and Step 4 training:
  input_ids = prompt + target + end, labels = -100 on the prompt (the model learns target + end).
  chat : prompt = chat template with the generation prompt (thinking off); end = what the template puts after the
         assistant text (e.g. '<|im_end|>\\n').  plain: prompt = BOS + text; end = EOS.
  The target is tokenised on its own (as in finetune.tokenize); roundtrip_ok = it decodes back to exactly the target
  text (the fertility report counts failures; the probe's characters are those of the target text).
  n_prompt / n_target / n_end give the three spans (the probe scores only the n_target tokens).
  """
  tok = getattr(tokenizer, "tokenizer", tokenizer)
  target = example["target"]
  if example["style"] == "chat":
    prompt_text = tok.apply_chat_template(example["prompt"], tokenize=False, add_generation_prompt=True,
                                          enable_thinking=False)
    full = tok.apply_chat_template(example["prompt"] + [{"role": "assistant", "content": target}],
                                   tokenize=False, enable_thinking=False)
    end_text = full[full.rindex(target) + len(target):]
    prompt = tok(prompt_text, add_special_tokens=False)["input_ids"]
    end = tok(end_text, add_special_tokens=False)["input_ids"]
  else:
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    prompt = bos + tok(example["prompt"], add_special_tokens=False)["input_ids"]
    end = [tok.eos_token_id]
  tgt = tok(target, add_special_tokens=False)["input_ids"]
  ids = prompt + tgt + end
  if max_len and len(ids) > max_len:
    raise ValueError(f"{example['id']}: {len(ids)} tokens > max_len={max_len}")
  return {"input_ids": ids, "labels": [-100] * len(prompt) + tgt + end, "attention_mask": [1] * len(ids),
          "n_prompt": len(prompt), "n_target": len(tgt), "n_end": len(end),
          "roundtrip_ok": tok.decode(tgt) == target}


def editor_fertility_report(tokenizers, styles, chunks):
  """
  Per model x dataset x language, on the same chunks:
   ref_tok_per_word / ref_tok_per_char : the numbered reference (what the editor writes);
   input_tok_per_word / input_tok_per_char: the editor input text (numbered English + numbered draft, no template);
   seq_p50 / p95 / p99 / max: full training sequence (template + target + end, with draft) -> max_len;
   roundtrip_fail: targets whose tokens do not decode back to the exact text (should be 0).
  tokenizers: {name: tokenizer}; styles: {name: 'chat' | 'plain'}. Returns (summary DataFrame, {name: lengths}).
  """
  import pandas as pd
  rows, lengths = [], {}
  for name, tk in tokenizers.items():
    tk = getattr(tk, "tokenizer", tk)
    lengths[name] = []
    cells = {}
    for c in chunks:
      ex = editor_prompt(c, styles[name], with_draft=True)
      t = tokenize_editor(ex, tk)
      inp = numbered(c["source"]) + "\n" + numbered(c["draft"])
      n_inp = len(tk(inp, add_special_tokens=False)["input_ids"])
      cell = cells.setdefault((c["dataset"], c["trg"]), {"ref_tok": 0, "ref_w": 0, "ref_c": 0, "inp_tok": 0,
                                                          "inp_w": 0, "inp_c": 0, "seq": [], "bad": 0})
      cell["bad"] += not t["roundtrip_ok"]
      cell["ref_tok"] += t["n_target"]; cell["ref_w"] += len(ex["target"].split()); cell["ref_c"] += len(ex["target"])
      cell["inp_tok"] += n_inp; cell["inp_w"] += len(inp.split()); cell["inp_c"] += len(inp)
      cell["seq"].append(len(t["input_ids"]))
      lengths[name].append(len(t["input_ids"]))
    for (ds, lang), v in sorted(cells.items()):
      s = np.array(v["seq"])
      rows.append({"model": name, "dataset": ds, "lang": lang, "chunks": len(s),
                   "ref_tok_per_word": round(v["ref_tok"] / max(v["ref_w"], 1), 2),
                   "ref_tok_per_char": round(v["ref_tok"] / max(v["ref_c"], 1), 3),
                   "input_tok_per_word": round(v["inp_tok"] / max(v["inp_w"], 1), 2),
                   "input_tok_per_char": round(v["inp_tok"] / max(v["inp_c"], 1), 3),
                   "seq_p50": int(np.percentile(s, 50)), "seq_p95": int(np.percentile(s, 95)),
                   "seq_p99": int(np.percentile(s, 99)), "seq_max": int(s.max()), "roundtrip_fail": v["bad"]})
  return pd.DataFrame(rows), lengths


def build_editor_records(drafts, folds=None, shared=None, min_n=3, max_n=5):
  """
  M2 Step 4 training chunks from the cross-fitted AFRIDOC train drafts (draft_system 'ft_crossfit' only), chunked
  exactly like the Step 3 probe (editor_chunks). Every chunk that contains a shared_across_folds row is dropped
  whole (its draft is in-sample: the fold model saw that sentence + reference), so chunk boundaries stay those of
  Step 3. shared: row_ids to treat as shared (default: the records' shared_across_folds field; if both are given
  they must agree). folds: data/folds_train.json ({"row_fold": [...]}) to check every record's fold.
  Returns (kept chunks, per-language report DataFrame incl. an 'all' row) with rows/chunks removed and the copy
  share of the kept chunks: draft identical to the reference, and chunk chrF++ (sentences joined by spaces,
  NFC/whitespace-normalised) >= 90.
  """
  import pandas as pd
  import sacrebleu
  bad = {(r["draft_system"], r["split"]) for r in drafts} - {("ft_crossfit", "train")}
  if bad:
    raise ValueError(f"build_editor_records takes ft_crossfit train drafts only, got {sorted(bad)}")
  field = {r["row_id"] for r in drafts if r.get("shared_across_folds")}
  if shared is None:
    shared = field
  elif set(shared) != field:
    raise ValueError(f"shared rows given ({len(set(shared))}) differ from the records' flag ({len(field)})")
  shared = set(shared)
  if folds is not None:
    wrong = [r["row_id"] for r in drafts if r.get("fold") != folds["row_fold"][r["row_id"]]]
    if wrong:
      raise ValueError(f"{len(wrong)} records whose fold differs from folds['row_fold'] (e.g. row {wrong[0]})")
  chunks = editor_chunks(drafts, min_n, max_n)
  kept = [c for c in chunks if not shared & set(c["row_ids"])]
  chrf = sacrebleu.metrics.CHRF(word_order=2)
  join = lambda xs: " ".join(_one_line(x) for x in xs)
  copy = {c["id"]: (join(c["draft"]) == join(c["reference"]),
                    chrf.sentence_score(join(c["draft"]), [join(c["reference"])]).score) for c in kept}
  rows = []
  for lang in sorted({c["trg"] for c in chunks}) + ["all"]:
    sel = lambda cs: [c for c in cs if lang == "all" or c["trg"] == lang]
    ca, ck = sel(chunks), sel(kept)
    cp = [copy[c["id"]] for c in ck]
    rows.append({"lang": lang, "rows": sum(c["n_sentences"] for c in ca),
                 "shared_rows": sum(len(shared & set(c["row_ids"])) for c in ca),
                 "chunks": len(ca), "chunks_removed": len(ca) - len(ck),
                 "rows_removed": sum(c["n_sentences"] for c in ca) - sum(c["n_sentences"] for c in ck),
                 "chunks_kept": len(ck), "rows_kept": sum(c["n_sentences"] for c in ck),
                 "draft_identical_%": round(100 * sum(i for i, _ in cp) / max(len(cp), 1), 2),
                 "draft_chrfpp_ge_90_%": round(100 * sum(s >= 90 for _, s in cp) / max(len(cp), 1), 2),
                 "draft_chrfpp_median": round(float(np.median([s for _, s in cp])), 2) if cp else None})
  return kept, pd.DataFrame(rows)


def editor_max_len(lengths, multiple=64):
  """Training max_len = longest sequence over the training chunks, rounded up to a multiple of 64 (no chunk dropped)."""
  return int(-(-max(lengths) // multiple) * multiple)
