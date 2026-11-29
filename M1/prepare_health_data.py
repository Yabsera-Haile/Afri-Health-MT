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



