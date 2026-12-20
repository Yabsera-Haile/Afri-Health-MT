import hashlib, json, os, re, random, shutil, unicodedata
from collections import Counter
from functools import lru_cache

import sacrebleu    # the only non-stdlib import at module level: the COMET worker env imports this file

LANG_NAMES = {"en": "English", "am": "Amharic", "ha": "Hausa",
              "sw": "Swahili", "yo": "Yoruba", "zu": "Zulu"}
NLLB_CODES = {"en": "eng_Latn", "am": "amh_Ethi", "ha": "hau_Latn",
              "sw": "swh_Latn", "yo": "yor_Latn", "zu": "zul_Latn"}
LANGS = ("am", "ha", "sw", "yo", "zu")
GLOTLID_OK = {"en": {"eng_Latn"}, "am": {"amh_Ethi"}, "ha": {"hau_Latn"},
              "sw": {"swh_Latn", "swa_Latn"}, "yo": {"yor_Latn"}, "zu": {"zul_Latn"}}

# max_new_tokens per (level, target language): Amharic needs ~3x more tokens per word.
# yo sent 320 -> 512: some correct Yorùbá sentences (tone marks) were cut off at 320.
# Outputs generated under a lower limit are found with stale_limit_ids() and regenerated.
MAX_NEW = {"sent": {"am": 512, "yo": 512, "default": 320},
           "chunk": {"am": 2048, "default": 1536}}

# SSA-COMET checkpoints (Hugging Face, McGill-NLP). Both names checked on the Hub (Nov 2026):
#   ssa-comet-qe  : QE (source + translation)
#   ssa-comet-mtl : unified model, reference-based when a reference is given (EMNLP 2025 paper)
# The "-final" variants use a newer encoder (afro-xlmr-large-114L); keep the pair above for
# all systems so scores stay comparable.
SSA_COMET_QE = "McGill-NLP/ssa-comet-qe"
SSA_COMET_REF = "McGill-NLP/ssa-comet-mtl"

# AFRIDOC-MT, pinned to the revision used to build data/ (data/manifest.json).
AFRIDOC_DATASET = "masakhane/AfriDocMT"
AFRIDOC_REVISION = "8ae06a3f73aa9194a0d29b32e6c1037b3f9420fb"
UNIT_CONFIG = {"sent": "health", "chunk": "doc_health_5"}
DOC_CONFIG = "doc_health"


# ----------------------------------------------------------------------------- utils
def norm(s):
    """NFC + collapse whitespace (applied to hypotheses and references alike)."""
    return " ".join(unicodedata.normalize("NFC", s or "").split())


def _level_key(level):
    return "sent" if level == "sent" else "chunk"


def max_new_tokens_for(level, lang):
    table = MAX_NEW[_level_key(level)]
    return table.get(lang, table["default"])


def load_eval_splits(level, split="test", revision=AFRIDOC_REVISION):
    """(units_ds, docs_ds) at the pinned revision: the split the outputs came from
    ('health' for sent, 'doc_health_5' for chunks) and the 61 'doc_health' documents."""
    from datasets import load_dataset
    units = load_dataset(AFRIDOC_DATASET, UNIT_CONFIG[_level_key(level)], split=split, revision=revision)
    docs = load_dataset(AFRIDOC_DATASET, DOC_CONFIG, split=split, revision=revision)
    return units, docs


# ----------------------------------------------------------------------------- output files
def _open_text(path, mode):
    """open() for .jsonl and gzip-compressed .jsonl.gz files alike."""
    if path.endswith(".gz"):
        import gzip
        return gzip.open(path, mode + "t", encoding="utf-8")
    return open(path, mode, encoding="utf-8")


def save_outputs(outputs, path, append=False):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with _open_text(path, "a" if append else "w") as f:
        for o in outputs:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")


def load_outputs(path):
    if not os.path.exists(path):
        return []
    with _open_text(path, "r") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_records(path):
    """Test records written by the data-prep code (prompt/completion + row_id, trg, level)."""
    return load_outputs(path)


# ----------------------------------------------------------------------------- generation
_THINK = re.compile(r"<think>.*?</think>", re.S)


def _target(r):
    """Target language of a record: 'trg' if present, else 'lang' (older data files)."""
    t = r.get("trg") or r.get("lang")
    if t is None:
        raise KeyError(f"record {r.get('id')} has neither 'trg' nor 'lang'")
    return t


def _clean_generation(text):
    return _THINK.sub("", text).replace("<think>", "").replace("</think>", "").strip()


def generate_llm(model, tokenizer, records, out_path, batch_size=16, max_new_tokens=None):
    """
    Translate test records with a chat LLM (TranslatePsy). Uses the record's prompt exactly
    as in training: apply_chat_template(..., add_generation_prompt=True, enable_thinking=False).
    Greedy decoding. Appends to out_path after every batch and skips ids already done,
    so it resumes after a disconnect.
    """
    import torch

    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    stop_ids = list({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")} - {None})

    done = {o["id"] for o in load_outputs(out_path)}
    todo = [r for r in records if r["id"] not in done]
    prompts = {r["id"]: tokenizer.apply_chat_template(r["prompt"], tokenize=False,
                                                      add_generation_prompt=True,
                                                      enable_thinking=False) for r in todo}
    # group by target language and level (same max_new_tokens), longest first
    groups = {}
    for r in todo:
        groups.setdefault((_target(r), r["level"]), []).append(r)
    print(f"{len(done)} already done, {len(todo)} to translate")

    model.eval()
    for (lang, level), recs in groups.items():
        mnt = max_new_tokens or max_new_tokens_for(level, lang)
        recs.sort(key=lambda r: len(prompts[r["id"]]), reverse=True)
        for i in range(0, len(recs), batch_size):
            batch = recs[i:i + batch_size]
            enc = tokenizer([prompts[r["id"]] for r in batch], return_tensors="pt",
                            padding=True, add_special_tokens=False).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=mnt, do_sample=False,
                                     eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            out = []
            for r, ids in zip(batch, new):
                ids = ids.tolist()
                n = len(ids)
                while n and ids[n - 1] == tokenizer.pad_token_id:   # trailing pads after stop
                    n -= 1
                ended = any(t in stop_ids for t in ids[:n])
                text = tokenizer.decode(ids[:n], skip_special_tokens=True)
                out.append({"id": r["id"], "row_id": r["row_id"], "trg": lang, "level": level,
                            "hypothesis": _clean_generation(text),
                            "n_gen_tokens": n, "hit_limit": (not ended) and n >= mnt})
            save_outputs(out, out_path, append=True)
            print(f"{lang} {level}: {min(i + batch_size, len(recs))}/{len(recs)}", end="\r")
        print()
    return load_outputs(out_path)


# What generate_nllb does (record it next to every NLLB generation run): identical for all NLLB drafts.
NLLB_DECODING = {"function": "evaluate.generate_nllb", "search": "greedy (num_beams=1, do_sample=False)",
                 "max_new_tokens": "MAX_NEW per level/target language (sent: am/yo 512, others 320)",
                 "batch_size": 32, "batch_order": "per language, source length descending (stable)",
                 "source": "norm() (NFC + whitespace), truncation max_length=512",
                 "forced_bos_token_id": "target language code", "dtype": "bfloat16 (load_model_and_processor)"}


def generate_nllb(model, tokenizer, source_ds, langs, out_path, level="sent",
                  batch_size=32, max_new_tokens=None, row_ids=None):
    """
    NLLB (bare or fine-tuned), sentence level. source_ds = raw HF split with 'en' column
    (test or validation); ids are f"{level}-{row_id}-en-{lang}" with row_id = index in source_ds.
    row_ids: None = all rows; {lang: row ids} or one list for every language = only these rows
    (e.g. the validation pairs used for checkpoint selection). Generation itself is unchanged.
    """
    import torch

    tokenizer.src_lang = NLLB_CODES["en"]
    done = {o["id"] for o in load_outputs(out_path)}
    model.eval()
    en = list(source_ds["en"])
    for lang in langs:
        mnt = max_new_tokens or max_new_tokens_for(level, lang)
        ids = range(len(en)) if row_ids is None else \
            sorted(set(row_ids[lang] if isinstance(row_ids, dict) else row_ids))
        rows = [(i, en[i]) for i in ids if f"{level}-{i}-en-{lang}" not in done]
        rows.sort(key=lambda x: len(x[1]), reverse=True)
        bos = tokenizer.convert_tokens_to_ids(NLLB_CODES[lang])
        for j in range(0, len(rows), batch_size):
            batch = rows[j:j + batch_size]
            enc = tokenizer([norm(t) for _, t in batch], return_tensors="pt", padding=True,
                            truncation=True, max_length=512).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, forced_bos_token_id=bos, max_new_tokens=mnt,
                                     num_beams=1, do_sample=False)
            texts = tokenizer.batch_decode(gen, skip_special_tokens=True)
            out = []
            for (i, _), ids, t in zip(batch, gen, texts):
                new = ids[1:]                          # drop the decoder start token (</s>)
                n = int((new != tokenizer.pad_token_id).sum())
                ended = bool((new[1:] == tokenizer.eos_token_id).any())   # [1:] skips the lang code
                out.append({"id": f"{level}-{i}-en-{lang}", "row_id": i, "trg": lang,
                            "level": level, "hypothesis": t.strip(), "n_gen_tokens": n,
                            "hit_limit": not ended})
            save_outputs(out, out_path, append=True)
            print(f"{lang}: {min(j + batch_size, len(rows))}/{len(rows)}", end="\r")
        print()
    return load_outputs(out_path)


def stale_limit_ids(outputs):
    """ids of outputs that hit a max_new_tokens limit lower than the current MAX_NEW
    (i.e. would get more room if regenerated now). Outputs at the current limit are loops."""
    return {o["id"] for o in outputs
            if o.get("hit_limit") and o.get("n_gen_tokens", 0) < max_new_tokens_for(o["level"], _target(o))}


def drop_outputs(out_path, ids, backup_suffix=".before_regen"):
    """
    Remove rows with these ids from an output file so generate_llm / generate_nllb (which skip
    ids already present) regenerate exactly them. The first call keeps a copy of the original
    file at out_path + backup_suffix (never overwritten). Returns the removed rows.
    """
    ids = set(ids)
    rows = load_outputs(out_path)
    backup = out_path + backup_suffix
    if ids and not os.path.exists(backup):
        shutil.copyfile(out_path, backup)
    removed = [o for o in rows if o["id"] in ids]
    save_outputs([o for o in rows if o["id"] not in ids], out_path)
    print(f"{out_path}: removed {len(removed)} rows (backup: {backup})")
    return removed


# ----------------------------------------------------------------------------- realignment
def map_rows_to_docs(units_en, docs_en, strict=True):
    """
    units_en: English side of the test units in order (sentences or chunks).
    docs_en : English side of the full test documents in order.
    Returns doc index per unit. Any mismatch raises ValueError (strict=False: only warns),
    because a wrong mapping would silently corrupt d-chrF / d-BLEU.
    """
    doc_of, i, problems = [], 0, []
    for d, doc in enumerate(docs_en):
        target, acc = norm(doc), ""
        while i < len(units_en) and len(acc) < len(target):
            acc = (acc + " " + norm(units_en[i])).strip()
            doc_of.append(d)
            i += 1
        if acc != target:
            problems.append(f"document {d} does not match its units (check order/separators)")
    if i != len(units_en):
        problems.append(f"{len(units_en) - i} units left over")
    if problems:
        msg = "[realign] " + "; ".join(problems[:5])
        if strict:
            raise ValueError(msg)
        print(msg)
    else:
        print(f"[realign] OK: {len(units_en)} units -> {len(docs_en)} documents")
    return doc_of


def realign(hyp_by_row, doc_of, n_docs):
    per_doc = [[] for _ in range(n_docs)]
    for r in sorted(hyp_by_row):
        per_doc[doc_of[r]].append(norm(hyp_by_row[r]))
    return [" ".join(x) for x in per_doc]


# ----------------------------------------------------------------------------- string metrics
def _score(metric, hyps, refs, n_bootstrap=0):
    res = metric.corpus_score(hyps, [refs], n_bootstrap=n_bootstrap) if n_bootstrap \
        else metric.corpus_score(hyps, [refs])
    ci = getattr(res, "_ci", None)
    return round(res.score, 2), (round(ci, 2) if ci is not None else None)


def doc_scores(hyp_by_row, doc_of, docs_ref, n_bootstrap=1000):
    """d-chrF and d-BLEU on realigned documents (SacreBLEU defaults, like AFRIDOC-MT)."""
    hyps = realign(hyp_by_row, doc_of, len(docs_ref))
    refs = [norm(r) for r in docs_ref]
    d_chrf, d_chrf_ci = _score(sacrebleu.metrics.CHRF(), hyps, refs, n_bootstrap)
    d_bleu, d_bleu_ci = _score(sacrebleu.metrics.BLEU(), hyps, refs, n_bootstrap)
    return {"d_chrf": d_chrf, "d_chrf_ci95": d_chrf_ci, "d_bleu": d_bleu, "d_bleu_ci95": d_bleu_ci}


def segment_chrfpp(hyps, refs):
    """Corpus chrF++ over segments + per-segment chrF++ (for error analysis)."""
    m = sacrebleu.metrics.CHRF(word_order=2)
    corpus = m.corpus_score([norm(h) for h in hyps], [[norm(r) for r in refs]]).score
    per_seg = [m.sentence_score(norm(h), [norm(r)]).score for h, r in zip(hyps, refs)]
    return round(corpus, 2), per_seg


# ----------------------------------------------------------------------------- numbers / units
# Numbers are compared as digit strings after normalisation (_prep_numbers): Ethiopic and
# other-script digits -> ASCII, "165 000" -> "165000", year ranges "2024-25" -> "2024-2025".
# Number words are not recognised (digits only), so reference rates are reported as baselines.
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_SPACED_THOUSANDS = re.compile(r"(?<![\d.,])\d{1,3}(?:[ \u00a0\u202f\u2009]\d{3})+(?![\d])")
_YEAR_RANGE = re.compile(r"(?<![\d.,])((?:19|20)\d\d)(\s?[-–]\s?)(\d\d)(?!\d|[.,]\d|\s?[-–]\s?\d)")

# Unit symbols directly after a number (optional space). Single-letter units are case-sensitive
# (g, l, L) so that "5G" or "penicillin G" are not read as grams; "T&CM" / "e.g." no longer count
# because a number must precede the unit. Value = canonical unit.
_UNIT_FORMS = {"%": "%", "per cent": "%", "percent": "%",
               "mg": "mg", "milligram": "mg", "milligrams": "mg",
               "mcg": "mcg", "µg": "mcg", "μg": "mcg", "microgram": "mcg", "micrograms": "mcg",
               "kg": "kg", "kilogram": "kg", "kilograms": "kg", "kilo": "kg", "kilos": "kg",
               "gram": "g", "grams": "g", "gramme": "g", "grammes": "g",
               "ml": "ml", "millilitre": "ml", "millilitres": "ml", "milliliter": "ml", "milliliters": "ml",
               "litre": "l", "litres": "l", "liter": "l", "liters": "l",
               "iu": "iu", "°c": "°c", "° c": "°c", "ºc": "°c", "degrees celsius": "°c",
               "mmhg": "mmhg", "mmol": "mmol", "mol": "mol",
               "cm": "cm", "mm": "mm", "km": "km", "kilometre": "km", "kilometres": "km",
               "kilometer": "km", "kilometers": "km", "metre": "m", "metres": "m", "meter": "m",
               "meters": "m", "tonne": "t", "tonnes": "t", "ton": "t", "tons": "t"}
_CASED_UNITS = {"g": "g", "l": "l", "L": "l"}     # no bare "m"/"t": "US$ 100 m" means million
_UNIT_BODY = (r"((?i:" + "|".join(re.escape(u) for u in sorted(_UNIT_FORMS, key=len, reverse=True))
              + r")|" + "|".join(_CASED_UNITS) + r")(?![^\W\d_])")
_UNIT_AFTER = re.compile(r"[ \u00a0\u202f\u2009]?" + _UNIT_BODY)      # right after a number
_UNIT_ANY = re.compile(r"(?<![^\W\d_])" + _UNIT_BODY)                 # anywhere (not inside a word)
UNITS = sorted(set(_UNIT_FORMS.values()) | set(_CASED_UNITS.values()))
NUMBER_CLASSES = ("quantity", "year", "identifier")

# How each target language writes units as words, mined from the AFRIDOC-MT health *train*
# references with mine_unit_words (window 40 chars; counts = train pairs with the word nearby).
# Regexes on lower-case, diacritic-free text (_fold) near the number; Zulu stems match inside
# inflected words (amaphesenti, ngamaphesenti, kumaphesenti). Only words seen >= 3 times are
# listed; other units (mg, kg, ml, °C ...) have <= 2 train examples and rely on the symbol.
UNIT_WORDS = {
    "am": {"%": [r"በመቶ", r"ከመቶ"],                   # 55 + forms በመቶው/በመቶውን; ከመቶ seen in train
           "g": [r"ግራም"],                          # 8/8
           "mm": [r"ሚሊ ?ሜትር"]},                     # 3/4
    "ha": {"%": [r"\bkaso\b", r"\bkashi\b"],         # 137, 121 ("kashi 40 cikin 100/ɗari")
           "g": [r"\bg[i]?ram\b"],                   # gram 4, giram 3
           "m": [r"\bmita\b"]},                      # 3/3
    "sw": {"%": [r"\basilimia\b"],                   # 6 (Swahili refs keep "%" 321/327)
           "g": [r"\bgramu\b"],                      # 7/8
           "m": [r"\bmita\b"]},                      # 3/3
    "yo": {"%": [r"\bida\b", r"ogo+run"],            # ìdá 84, (nínú) ọgọ́ọ̀rún 3
           "g": [r"\bgiramu\b"],                     # 4/6
           "m": [r"\bmita\b"]},                      # 3/3
    "zu": {"%": [r"phesenti"],                       # amaphesenti 9, ngamaphesenti 5, kumaphesenti 2 ...
           "g": [r"gremu"]},                         # namagremu 3/8
}


_ETH_ONES = {chr(0x1369 + i): i + 1 for i in range(9)}      # ፩..፱ = 1..9
_ETH_TENS = {chr(0x1372 + i): (i + 1) * 10 for i in range(9)}  # ፲..፺ = 10..90
_ETH_NUM = re.compile("[\u1369-\u137C]+")


def ethiopic_to_int(s):
    """Ethiopic numerals are additive (no zero): ፲፬=14, ፪፻=200, ፲፪፻፴፬=1234, ፼=10000."""
    total = block = cur = 0
    for ch in s:
        if ch in _ETH_ONES:
            cur += _ETH_ONES[ch]
        elif ch in _ETH_TENS:
            cur += _ETH_TENS[ch]
        elif ch == "\u137B":                     # ፻ hundred
            block += (cur or 1) * 100; cur = 0
        elif ch == "\u137C":                     # ፼ ten thousand
            total += ((block + cur) or 1) * 10000; block = cur = 0
    return total + block + cur


def _ascii_digits(text):
    """Ethiopic numerals -> Arabic digits; any other Unicode decimal digit -> ASCII."""
    text = _ETH_NUM.sub(lambda m: str(ethiopic_to_int(m.group())), text or "")
    return "".join(str(unicodedata.digit(c)) if c.isdigit() and not c.isascii() else c for c in text)


def _expand_year_range(m):
    y, sep, yy = m.groups()
    return y + sep + (y[:2] + yy if int(yy) > int(y[2:]) else yy)


def _prep_numbers(text):
    """Digits to ASCII, '2024-25' -> '2024-2025', '165 000' -> '165000'."""
    text = _YEAR_RANGE.sub(_expand_year_range, _ascii_digits(text))
    return _SPACED_THOUSANDS.sub(lambda m: re.sub(r"[ \u00a0\u202f\u2009]", "", m.group()), text)


def _canon_number(s):
    """'1,000' / '1.000' -> '1000' (thousands separators); '4,7' -> '4.7'."""
    parts = re.split(r"[.,]", s)
    if len(parts) > 1 and all(len(p) == 3 for p in parts[1:]):
        return "".join(parts)
    return s.replace(",", ".")


@lru_cache(maxsize=200_000)
def number_mentions(text):
    """(normalised text, ((value, start, end), ...)) - positions refer to the normalised text."""
    t = _prep_numbers(text or "")
    return t, tuple((_canon_number(m.group()), m.start(), m.end()) for m in _NUM.finditer(t))


def numbers_in(text):
    """Digits only (number words are not checked). '1,000' / '1.000' / '1 000' / '1000' -> '1000'.
    Ethiopic numerals (e.g. ፲፬) and other scripts' digits are converted first."""
    return Counter(v for v, _, _ in number_mentions(text)[1])


def ethiopic_numeral_count(text):
    """How many Ethiopic numerals a text contains (diagnostic)."""
    return len(_ETH_NUM.findall(text or ""))


@lru_cache(maxsize=50_000)
def source_numbers(src):
    """
    Numbers in an English source with a class and an optional unit:
      identifier - part of a name/code: letters attached (COVID-19, R21, SDG3, PM2.5, H5N1, 5G)
      year       - 1900-2099 without a unit (also '1990s')
      quantity   - everything else: counts, percentages, doses, money, ordinals (4th)
    Returns a tuple of dicts {value, cls, unit}; unit is a canonical symbol ('%', 'mg', ...) or None.
    """
    t, ments = number_mentions(src)
    out = []
    for v, s, e in ments:
        m = _UNIT_AFTER.match(t, e)
        unit = _canon_unit(m.group(1)) if m else None
        left = t[s - 1] if s > 0 else ""
        left2 = t[s - 2] if s > 1 else ""
        right = re.match(r"[^\W\d_]+", t[e:])
        right = right.group() if right else ""
        if left.isalpha() or (left in ("-", "‑") and left2.isalpha()) or \
                (right and unit is None and right.lower() not in ("st", "nd", "rd", "th", "s")):
            cls = "identifier"
        elif unit is None and re.fullmatch(r"(19|20)\d\d", v):
            cls = "year"
        else:
            cls = "quantity"
        out.append({"value": v, "cls": cls, "unit": unit})
    return tuple(out)


def _canon_unit(form):
    return _CASED_UNITS.get(form) or _UNIT_FORMS.get(re.sub(r"\s+", " ", form.lower()))


def _covered(need, have):
    return all(have[k] >= c for k, c in need.items())


def numbers_kept(src, hyp, cls=None):
    """None if the source has no numbers (of class cls); else True if every one appears in hyp."""
    need = Counter(n["value"] for n in source_numbers(src) if cls is None or n["cls"] == cls)
    if not need:
        return None
    return _covered(need, numbers_in(hyp))


def numbers_matched(src, hyp):
    """(source numbers found in hyp, source numbers) - for number-level (micro) recall."""
    need, have = Counter(n["value"] for n in source_numbers(src)), numbers_in(hyp)
    return sum(min(c, have[k]) for k, c in need.items()), sum(need.values())


def numbers_added(src, hyp):
    """
    True if hyp contains a number that is not in the source (possible hallucinated value).
    A '100' is allowed once per source percentage ('20%' -> 'kashi 20 cikin 100').
    """
    nums = source_numbers(src)
    extra = numbers_in(hyp) - Counter(n["value"] for n in nums)
    extra["100"] -= sum(n["unit"] == "%" for n in nums)
    return any(c > 0 for c in extra.values())


# ----------------------------------------------------------------------------- numbers written as words
# numbers_kept() only sees digits, so a correct number word (Yoruba mẹ́rin = 4) counts as lost.
# number_forms() classifies every source number as kept as digits, written as words (value checked
# against a lexicon, or only "some number word present"), or absent. Lexicons: M1/number_words.json.
NUMBER_WORDS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "number_words.json")
NUMBER_FORM_LABELS = ("digits", "word_checked", "word_unchecked", "absent")


@lru_cache(maxsize=None)
def _nw_config():
    with open(NUMBER_WORDS_FILE, encoding="utf-8") as f:
        return json.load(f)


# Ethiopic homophone series folded onto one spelling (ሠ->ሰ, ሐ/ኀ->ሀ, ዐ->አ, ፀ->ጸ; 4th order ሃ->ሀ, ኣ->አ)
_ETH_FOLD = {**{chr(0x1220 + i): chr(0x1230 + i) for i in range(8)}, **{chr(0x1210 + i): chr(0x1200 + i) for i in range(8)},
             **{chr(0x1280 + i): chr(0x1200 + i) for i in range(8)}, **{chr(0x12D0 + i): chr(0x12A0 + i) for i in range(8)},
             **{chr(0x1340 + i): chr(0x1338 + i) for i in range(8)}, "ሃ": "ሀ", "ኣ": "አ"}


def _nw_normalize(text, lang):
    """Matching form of a text + index map (normalised position -> original position). NFD, drop the
    configured combining marks (Yoruba tones), lower-case, fold/remove characters, collapse spaces."""
    cfg = _nw_config()[lang].get("normalize", {})
    strip = {chr(int(h, 16)) for h in cfg.get("strip_marks", [])}
    fold, remove, eth = cfg.get("fold", {}), set(cfg.get("remove", [])), cfg.get("ethiopic_fold", False)
    out, idx = [], []
    for i, ch in enumerate(text or ""):
        for c in unicodedata.normalize("NFD", ch):
            if c in strip or c in remove:
                continue
            c = c.lower()
            c = fold.get(c, c)
            if eth:
                c = _ETH_FOLD.get(c, c)
            if c.isspace():
                if not out or out[-1] == " ":
                    continue
                c = " "
            out.append(c); idx.append(i)
    while out and out[-1] == " ":
        out.pop(); idx.pop()
    return "".join(out), idx


def _nw_form(form, lang):
    return _nw_normalize(form, lang)[0]


def _nw_operand(sets, spec, values=None, vmax=None):
    if isinstance(spec, int):
        return {spec: [""]}
    merged = {}
    for name in ([spec] if isinstance(spec, str) else spec):
        for v, forms in sets.get(name, {}).items():
            merged.setdefault(v, []).extend(forms)
    return {v: f for v, f in merged.items() if (values is None or v in values) and (vmax is None or v <= vmax)}


@lru_cache(maxsize=None)
def number_lexicon(lang):
    """{normalised form: (value or None, weak, noprefix)} for a language, expanded from the config's
    sets and composition rules. A form that maps to two different values becomes a marker (None)."""
    cfg = _nw_config()[lang]
    sets = {name: {_num_value(v): list(f) for v, f in d.items()} for name, d in cfg["sets"].items()}
    for r in cfg.get("rules", []):
        A = _nw_operand(sets, r["a"], r.get("a_values"))
        B = _nw_operand(sets, r["b"], r.get("b_values"), r.get("b_max"))
        store = sets.setdefault(r.get("store", "_rules"), {})
        for a, fa in A.items():
            for b, fb in B.items():
                v = {"add": a + b, "sub": a - b, "mul": a * b}[r["op"]]
                store.setdefault(v, []).extend(r["template"].format(a=x, b=y).strip() for x in fa for y in fb)
    if cfg.get("ordinal_k_prefix"):        # Yoruba ordinals: k- for the m- of every cardinal form (kẹrìndínlógún = 16th)
        ords = sets.setdefault("ordinals", {})
        for name, d in list(sets.items()):
            if name in set(cfg.get("helper_sets", [])) or name == "ordinals":
                continue
            for v, forms in d.items():
                ords.setdefault(v, []).extend("k" + f[1:] for f in forms if f.startswith("m"))
    helper, weak_sets = set(cfg.get("helper_sets", [])), set(cfg.get("weak_sets", []))
    weak = {_nw_form(f, lang) for f in cfg.get("weak", [])}
    noprefix = {_nw_form(f, lang) for f in cfg.get("noprefix", [])}
    lex = {}
    for name, d in sets.items():
        if name in helper:
            continue
        for v, forms in d.items():
            for f in forms:
                n = _nw_form(f, lang)
                if not n:
                    continue
                w = name in weak_sets or n in weak
                if n in lex and lex[n][0] != v:
                    lex[n] = (None, lex[n][1] and w, n in noprefix)      # ambiguous -> marker
                elif n not in lex:
                    lex[n] = (v, w, n in noprefix)
    for f in cfg.get("markers", []):
        lex.setdefault(_nw_form(f, lang), (None, False, False))
    return lex


@lru_cache(maxsize=None)
def _nw_patterns(lang):
    cfg = _nw_config()[lang]
    lex = number_lexicon(lang)
    L = r"[^\W\d_]"
    alt = lambda fs: "|".join(re.escape(f) for f in sorted(fs, key=len, reverse=True))
    pre, suf = cfg.get("prefix", ""), cfg.get("suffix", "")
    strict = [f for f, (_, _, np_) in lex.items() if np_ or not pre]
    loose = [f for f, (_, _, np_) in lex.items() if pre and not np_]
    pats = []
    if strict:
        pats.append(re.compile(rf"(?<!{L})()(?=({alt(strict)})(?:{suf})(?!{L}))"))
    if loose:
        pats.append(re.compile(rf"(?<!{L})({pre})(?=({alt(loose)})(?:{suf})(?!{L}))"))
    excl = [(_nw_form(e["form"], lang), [_nw_form(p, lang) for p in e.get("prefix", [])],
             [_nw_form(p, lang) for p in e.get("prev_word", [])]) for e in cfg.get("exclude", [])]
    return pats, excl


def number_words_in(text, lang):
    """Number words in a text: [{value (None = unresolved), weak, span (original text), start, end}],
    longest matches first, non-overlapping, in text order."""
    if lang not in _nw_config():
        return []
    t, idx = _nw_normalize(text, lang)
    pats, excl = _nw_patterns(lang)
    lex = number_lexicon(lang)
    cands = []
    for p in pats:
        for m in p.finditer(t):
            s, form = m.end(1), m.group(2)
            e = s + len(form)
            prev = t[:m.start(1)].rstrip().rsplit(" ", 1)[-1] if m.start(1) else ""
            if any(form == f and (m.group(1) in pre or prev in pw) for f, pre, pw in excl):
                continue
            cands.append((s, e, form))
    out, taken = [], []
    for s, e, form in sorted(cands, key=lambda c: (-(c[1] - c[0]), c[0])):
        if any(s < te and ts < e for ts, te in taken):
            continue
        taken.append((s, e))
        v, w, _ = lex[form]
        out.append({"value": v, "weak": w, "start": idx[s], "end": idx[e - 1] + 1,
                    "span": (text or "")[idx[s]:idx[e - 1] + 1]})
    return sorted(out, key=lambda x: x["start"])


def _num_value(v):
    try:
        x = float(v)
    except ValueError:
        return None
    return int(x) if x.is_integer() else x


def number_forms(src, hyp, lang, cls="quantity"):
    """
    SUPERSEDED by the full number audit (extract_numbers / align_numbers / number_audit_details);
    kept so the S1 outputs stay reproducible.
    Every source number (of class cls; None = all) labelled in hyp as
      digits         - the value appears as digits (as in numbers_kept),
      word_checked   - a number word with exactly this value (lexicon value check),
      word_unchecked - no exact match, but an unused, non-weak number word is present (value not verified),
      absent         - neither.
    Digits are matched first for all numbers, then words with the right value, then unchecked words, so
    one hyp mention is never used twice. Returns [{value, cls, label, span}] in source order.
    """
    need = [n for n in source_numbers(src) if cls is None or n["cls"] == cls]
    if not need:
        return []
    t, ments = number_mentions(hyp)
    digits = {}
    for v, s, e in ments:
        digits.setdefault(v, []).append(t[s:e])
    words = number_words_in(hyp, lang)
    used, res = set(), [None] * len(need)
    for i, n in enumerate(need):
        if digits.get(n["value"]):
            res[i] = ("digits", digits[n["value"]].pop())
    for i, n in enumerate(need):
        val = _num_value(n["value"])
        j = next((j for j, w in enumerate(words) if j not in used and w["value"] is not None and w["value"] == val), None)
        if res[i] is None and j is not None:
            used.add(j); res[i] = ("word_checked", words[j]["span"])
    for i, n in enumerate(need):
        j = next((j for j, w in enumerate(words) if j not in used and not w["weak"]), None)
        if res[i] is None and j is not None:
            used.add(j); res[i] = ("word_unchecked", words[j]["span"])
    return [{"value": n["value"], "cls": n["cls"], "label": r[0] if r else "absent", "span": r[1] if r else ""}
            for n, r in zip(need, res)]


def numbers_by_form_table(systems, units_ds, langs=LANGS, cls="quantity", dataset=None, reference=True):
    """
    SUPERSEDED by the full number audit (extract_numbers / align_numbers / number_audit_details);
    kept so the S1 outputs stay reproducible.
    Number-level shares of source numbers (class cls) per system and language: digits_%, word_checked_%,
    word_unchecked_%, absent_%, plus segment-level kept_digits_% (= numbers_kept) and
    kept_digits_or_words_% (every number as digits or a value-checked word). systems: {name: outputs};
    reference=True adds the references as a baseline row. 'avg' = macro average over languages.
    """
    import pandas as pd
    rows = []
    U = units_ds.to_list() if hasattr(units_ds, "to_list") else list(units_ds)
    entries = ([("reference", None)] if reference else []) + list(systems.items())
    for name, outs in entries:
        for lang in langs:
            if outs is None:
                pairs = [(u["en"], u[lang]) for u in U if u.get(lang)]
            else:
                pairs = [(U[o["row_id"]]["en"], o["hypothesis"]) for o in outs if _target(o) == lang]
            labels, seg_d, seg_w = Counter(), [], []
            for s, h in pairs:
                f = number_forms(s, h, lang, cls)
                if not f:
                    continue
                labels.update(x["label"] for x in f)
                seg_d.append(all(x["label"] == "digits" for x in f))
                seg_w.append(all(x["label"] in ("digits", "word_checked") for x in f))
            n = sum(labels.values())
            rows.append({"dataset": dataset, "system": name, "lang": lang, "numbers": n, "segments": len(seg_d)}
                        | {f"{k}_%": round(100 * labels[k] / max(n, 1), 2) for k in NUMBER_FORM_LABELS}
                        | {"kept_digits_%": round(100 * sum(seg_d) / max(len(seg_d), 1), 2),
                           "kept_digits_or_words_%": round(100 * sum(seg_w) / max(len(seg_w), 1), 2)})
    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c.endswith("_%")]
    avg = df.groupby(["dataset", "system"], sort=False, dropna=False)[num].mean().round(2).reset_index().assign(lang="avg")
    avg["numbers"] = df.groupby(["dataset", "system"], sort=False, dropna=False)["numbers"].sum().values
    return pd.concat([df, avg], ignore_index=True)


def number_audit(sets, n_per_lang=50, seed=42, cls="quantity", a="zs_2b", b="m1_mix"):
    """
    SUPERSEDED by the full number audit (extract_numbers / align_numbers / number_audit_details);
    kept so the S1 outputs stay reproducible.
    Audit sample for number_forms: source numbers where systems a and b get DIFFERENT labels, n_per_lang per
    language, stratified over a's label (digits / word / absent; shortfalls filled from the other strata).
    sets: {set name: (units_ds, {a: outputs, b: outputs}, langs, full_text)}; full_text=False (FLORES, gated)
    -> only ids, the source number and short spans, no sentences. Columns human_value_correct / notes are blank.
    """
    import pandas as pd
    rng = random.Random(seed)
    cands = {}
    for set_name, (units, outs, langs, full_text) in sets.items():
        units = units.to_list() if hasattr(units, "to_list") else list(units)
        A = {(o["trg"], o["row_id"]): o for o in outs[a]}
        B = {(o["trg"], o["row_id"]): o for o in outs[b]}
        for (lang, row), oa in A.items():
            if lang not in langs or (lang, row) not in B:
                continue
            src = units[row]["en"]
            fa, fb = number_forms(src, oa["hypothesis"], lang, cls), number_forms(src, B[lang, row]["hypothesis"], lang, cls)
            for k, (x, y) in enumerate(zip(fa, fb)):
                if x["label"] == y["label"]:
                    continue
                stratum = "word" if x["label"].startswith("word") else x["label"]
                cands.setdefault(lang, {}).setdefault(stratum, []).append({
                    "id": f"{set_name}-sent-{row}-en-{lang}#{k}", "lang": lang, "set": set_name, "row_id": row,
                    "source_number": x["value"], f"{a}_span": x["span"], f"{b}_span": y["span"],
                    f"auto_label_{a}": x["label"], f"auto_label_{b}": y["label"],
                    "source": src if full_text else "", f"{a}_hypothesis": oa["hypothesis"] if full_text else "",
                    f"{b}_hypothesis": B[lang, row]["hypothesis"] if full_text else "",
                    "human_value_correct": "", "notes": ""})
    rows = []
    for lang, strata in sorted(cands.items()):
        for v in strata.values():
            rng.shuffle(v)
        per = n_per_lang // max(len(strata), 1)
        pick = [x for v in strata.values() for x in v[:per]]
        rest = [x for v in strata.values() for x in v[per:]]
        rng.shuffle(rest)
        rows += pick + rest[:n_per_lang - len(pick)]
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- full number audit
# Separates (a) real errors (wrong value, dropped) from (b) valid renderings that the digit-only check
# misses (format variants, Ethiopic numerals, number words, scale words, Ethiopian-calendar years) and
# (c) extractor errors (audit sample + score_number_audit). numbers_kept / quantities_kept_% are unchanged.
AUDIT_STATUSES = ("exact", "format_variant", "ethiopic", "word_form", "scale_variant", "calendar_converted",
                  "calendar_converted_unmarked", "calendar_error", "truncated", "wrong_value", "missing")
PRESERVED_STATUSES = ("exact", "format_variant", "ethiopic", "word_form", "scale_variant", "calendar_converted")
ERROR_STATUSES = ("calendar_error", "truncated", "wrong_value", "missing")
# Amharic year shifted by 7/8 WITHOUT a calendar marker: may be a correct Ethiopian-calendar rendering or a
# misleading one -> its own status, in neither the preserved nor the error totals; every case goes to the audit.
UNCLEAR_STATUSES = ("calendar_converted_unmarked",)
_EC_AFTER = re.compile(r"^\s{0,2}[ዓዐ]\s?[./]?\s?ም")                 # ዓ.ም. / ዓ/ም / ዓም : Ethiopian calendar
_GC_MARK = re.compile(r"እ\s?\.?\s?[ኤአ]\s?\.?\s?አ")                 # እ.ኤ.አ. / እ.አ.አ / እኤአ : Gregorian
_SCALE_VALUES = (100_000, 1_000_000, 1_000_000_000)
_RANGE_GAP = re.compile(r"\s?(?:[-–—]|to)\s?")


class _NumberWords(dict):
    """NUMBER_WORDS[lang] -> {form: {"value", "weak", "verified"}} from M1/number_words.json (lazy)."""
    def __missing__(self, lang):
        cfg = _nw_config()[lang]
        v = bool(cfg.get("verified", False))
        self[lang] = {f: {"value": val, "weak": w, "verified": v} for f, (val, w, _) in number_lexicon(lang).items()}
        return self[lang]


NUMBER_WORDS = _NumberWords()


def _close(a, b):
    return a is not None and b is not None and abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


@lru_cache(maxsize=None)
def _scale_forms(lang):
    sets = _nw_config()[lang]["sets"]
    return {_nw_form(f, lang) for v, fs in sets.get("scales", {}).items() for f in fs}


def extract_numbers(text, lang, source=False):
    """
    Every number mention in a text: [{surface, value, alt (scaled value or None), canon (digit string or None),
    form (digit / ethiopic / word / scale_combo), cls, unit, start, end, weak, range_id}] in text order.
      digits     - '1,000' / '1.000' / '1 000' -> 1000; '2,5' -> 2.5 (decimal comma); other scripts' digits
      ethiopic   - ፲፬ -> 14
      word       - lexicon number words (NUMBER_WORDS[lang]); weak = ambiguous word
      scale_combo- a digit next to a scale word: '2 million', 'milioni 2', '2 ሚሊዮን' (value 2, alt 2e6)
    Ranges ('10-15', '10–15', '10 to 15', '2024-25' -> 2025) give one mention per end with a shared range_id.
    cls: source=True -> identifier / year / quantity as in source_numbers, and source_word for number words;
         outputs -> year (1900-2099 integer without a unit) or quantity.
    """
    raw = text or ""
    # other scripts' digits -> ASCII, one char each (positions unchanged); Ethiopic numerals stay for _ETH_NUM
    t = "".join(str(unicodedata.digit(c)) if c.isdigit() and not c.isascii() and not "፩" <= c <= "፼" else c
                for c in raw)
    ments, taken = [], []

    def add(s, e, value, canon, form):
        if any(s < te and ts < e for ts, te in taken):
            return
        taken.append((s, e))
        ments.append({"surface": raw[s:e], "value": value, "alt": None, "canon": canon, "form": form,
                      "start": s, "end": e, "weak": False, "range_id": None})

    for m in _ETH_NUM.finditer(t):
        add(m.start(), m.end(), float(ethiopic_to_int(m.group())), None, "ethiopic")
    for m in _SPACED_THOUSANDS.finditer(t):
        c = re.sub(r"[    ]", "", m.group())
        add(m.start(), m.end(), float(c), c, "digit")
    for m in _NUM.finditer(t):
        c = _canon_number(m.group())
        try:
            add(m.start(), m.end(), float(c), c, "digit")
        except ValueError:
            pass
    for w in number_words_in(raw, lang) if lang in _nw_config() else []:
        if any(w["start"] < te and ts < w["end"] for ts, te in taken):
            continue
        taken.append((w["start"], w["end"]))
        ments.append({"surface": w["span"], "value": None if w["value"] is None else float(w["value"]), "alt": None,
                      "canon": None, "form": "word", "start": w["start"], "end": w["end"], "weak": w["weak"], "range_id": None})
    ments.sort(key=lambda x: x["start"])
    # scale combos: digit + adjacent scale word (either order, only spaces between)
    scales = _scale_forms(lang) if lang in _nw_config() else set()
    drop = set()
    for i, m_ in enumerate(ments):
        if m_["form"] != "digit":
            continue
        for j in (i + 1, i - 1):
            if 0 <= j < len(ments) and j not in drop and ments[j]["form"] == "word" and ments[j]["value"] in _SCALE_VALUES \
                    and _nw_form(ments[j]["surface"], lang) in scales:
                a, b = sorted((m_, ments[j]), key=lambda x: x["start"])
                if raw[a["end"]:b["start"]].strip() == "":
                    m_.update(alt=m_["value"] * ments[j]["value"], form="scale_combo",
                              start=a["start"], end=b["end"], surface=raw[a["start"]:b["end"]])
                    drop.add(j)
                    break
    ments = [m_ for i, m_ in enumerate(ments) if i not in drop]
    # ranges and year ranges
    rid = 0
    for a, b in zip(ments, ments[1:]):
        if a["form"] in ("digit", "scale_combo") and b["form"] in ("digit", "scale_combo") and \
                _RANGE_GAP.fullmatch(t[a["end"]:b["start"]] or "#"):
            rid += 1
            a["range_id"] = b["range_id"] = rid
            if re.fullmatch(r"(19|20)\d\d", a["canon"] or "") and re.fullmatch(r"\d\d", b["canon"] or "") \
                    and int(b["canon"]) > int(a["canon"][2:]):
                b["value"] = float(a["canon"][:2] + b["canon"])
    # unit and class
    for m_ in ments:
        u = _UNIT_AFTER.match(t, m_["end"]) if m_["form"] != "word" else None
        m_["unit"] = _canon_unit(u.group(1)) if u else None
        v = m_["value"]
        is_year = v is not None and m_["unit"] is None and float(v).is_integer() and 1900 <= v <= 2099 and m_["form"] != "word"
        if source and m_["form"] == "word":
            m_["cls"] = "source_word"
        elif source and m_["form"] in ("digit", "scale_combo"):
            dm = re.match(r"[\d.,]+", t[m_["start"]:])
            s, e = m_["start"], m_["start"] + (len(dm.group()) if dm else 0)
            left = t[s - 1] if s > 0 else ""
            left2 = t[s - 2] if s > 1 else ""
            right = re.match(r"[^\W\d_]+", t[e:])
            right = right.group() if right else ""
            if left.isalpha() or (left in ("-", "‑") and left2.isalpha()) or \
                    (m_["form"] == "digit" and right and m_["unit"] is None and right.lower() not in ("st", "nd", "rd", "th", "s")):
                m_["cls"] = "identifier"
            else:
                m_["cls"] = "year" if is_year else "quantity"
        else:
            m_["cls"] = "year" if is_year else "quantity"
        # Amharic calendar marker: EC = ዓ.ም. right after the number; GC = እ.ኤ.አ. just before or after it
        m_["cal"] = None
        if lang == "am" and v is not None:
            if _EC_AFTER.match(raw[m_["end"]:m_["end"] + 8]):
                m_["cal"] = "EC"
            elif _GC_MARK.search(raw[max(0, m_["start"] - 12):m_["start"]]) or _GC_MARK.match(raw[m_["end"]:m_["end"] + 10].lstrip()):
                m_["cal"] = "GC"
    return ments


def _family(status):
    return {"exact": "digit", "format_variant": "digit"}.get(status, status)


def align_numbers(src, out, lang, hit_limit=False):
    """
    One status per source number (extract_numbers(src, 'en', source=True)), assigned in passes over all
    source numbers so that no output mention is used twice:
      exact (same canonical digits, = the old digit check) > format_variant (same value, other digit format)
      > ethiopic > word_form > scale_variant ('2 million' <-> '2,000,000' / 'milioni 2')
      > calendar_converted (Amharic years: Y-7/Y-8 marked ዓ.ም.) > calendar_converted_unmarked (Y-7/Y-8 without a
      marker: neither preserved nor error) > calendar_error (Y itself marked ዓ.ም., i.e. a Gregorian number labelled
      Ethiopian calendar) > truncated (output hit the length limit and the number
      comes after the last source number found) > wrong_value (an unused output number of the same class)
      > missing.
    Returns (rows, added): rows = [{k, value, cls, unit, src_surface, src_form, status, out_surface, out_form,
    out_weak}], added = unused output mentions (not weak; one '100' per source percentage is not counted).
    """
    S = [m_ for m_ in extract_numbers(src, "en", source=True) if not (m_["form"] == "word" and m_["weak"])]
    O = [o for o in extract_numbers(out, lang) if o["value"] is not None]
    res, used = [None] * len(S), set()

    def take(i, j, status):
        used.add(j)
        res[i] = (status, O[j])

    def first(pred):
        return next((j for j, o in enumerate(O) if j not in used and pred(o)), None)

    am_year = lambda s: lang == "am" and s["cls"] == "year"
    ec = lambda o: o.get("cal") == "EC"
    shifted = lambda s, o: any(_close(o["value"], s["value"] - d) for d in (7, 8))
    passes = [
        ("exact", lambda s, o: o["form"] in ("digit", "scale_combo") and s["canon"] is not None and o["canon"] == s["canon"]
                               and (s["alt"] is None or o["form"] != "scale_combo" or _close(s["alt"], o["alt"]))
                               and not (am_year(s) and ec(o))),
        ("format_variant", lambda s, o: o["form"] in ("digit", "scale_combo") and _close(o["value"], s["value"])
                                        and (o["alt"] is None or s["alt"] is None or _close(o["alt"], s["alt"]))
                                        and not (am_year(s) and ec(o))),
        ("ethiopic", lambda s, o: o["form"] == "ethiopic" and _close(o["value"], s["value"]) and not (am_year(s) and ec(o))),
        ("word_form", lambda s, o: o["form"] == "word" and _close(o["value"], s["value"] if s["alt"] is None else s["alt"])),
        ("scale_variant", lambda s, o: _close(o["value"], s["alt"]) or _close(o["alt"], s["value"]) or _close(o["alt"], s["alt"])),
        ("calendar_converted", lambda s, o: am_year(s) and shifted(s, o) and ec(o)),
        ("calendar_converted_unmarked", lambda s, o: am_year(s) and shifted(s, o) and o.get("cal") is None),
        ("calendar_error", lambda s, o: am_year(s) and _close(o["value"], s["value"]) and ec(o)),
    ]
    order = sorted(range(len(S)), key=lambda i: S[i]["cls"] == "source_word")   # headline classes first
    for status, pred in passes:
        for i in order:
            s = S[i]
            if res[i] is None and s["value"] is not None:
                j = first(lambda o: pred(s, o))
                if j is not None:
                    take(i, j, status)
    found = [S[i]["start"] for i in range(len(S)) if res[i]]
    last = max(found) if found else -1
    for i, s in enumerate(S):
        if res[i] is None and hit_limit and s["start"] > last:
            res[i] = ("truncated", None)
    year = lambda m_: m_["cls"] == "year"
    for i in order:
        s = S[i]
        if res[i] is None:
            j = first(lambda o: not o["weak"] and year(o) == year(s))
            if j is not None:
                take(i, j, "wrong_value")
    rows = []
    for k, (s, r) in enumerate(zip(S, res)):
        st, o = r if r else ("missing", None)
        rows.append({"k": k, "value": s["value"], "cls": s["cls"], "unit": s["unit"], "src_surface": s["surface"],
                     "src_form": s["form"], "status": st, "out_surface": o["surface"] if o else "",
                     "out_form": o["form"] if o else "", "out_weak": bool(o and o["weak"])})
    pct100 = sum(s["unit"] == "%" for s in S)
    added = []
    for j, o in enumerate(O):
        if j in used or o["weak"]:
            continue
        if pct100 and _close(o["value"], 100.0):
            pct100 -= 1
            continue
        added.append(o)
    return rows, added


def number_audit_details(outputs, units_ds, langs, dataset, system, ref_rows=None):
    """
    Per-source-number audit of one system's outputs (or of the references with system="reference" and
    outputs=None), with the reference audit attached for comparison (ref_status / ref_form / style_diff) and
    per-segment added counts: returns (rows, segments). Text fields are kept (private use); strip them with
    public_number_rows before writing public files.
    """
    U = units_ds.to_list() if hasattr(units_ds, "to_list") else list(units_ds)
    if outputs is None:     # the references themselves (ref_rows = {lang: rows} restricts them, e.g. a validation subset)
        items = [{"row_id": i, "trg": l, "hypothesis": U[i][l], "hit_limit": False} for l in langs
                 for i in (ref_rows[l] if ref_rows else range(len(U))) if U[i].get(l)]
    else:
        items = [o for o in outputs if _target(o) in langs]
    rows, segs = [], []
    for o in items:
        lang, r = _target(o), o["row_id"]
        src, ref, hyp = U[r]["en"], U[r][lang], o["hypothesis"]
        a, added = align_numbers(src, hyp, lang, bool(o.get("hit_limit")))
        b, _ = align_numbers(src, ref, lang) if outputs is not None else (a, None)
        ref_vals = [m_ for m_ in extract_numbers(ref, lang) if m_["value"] is not None]
        in_ref = lambda m_: any(_close(m_["value"], x["value"]) or _close(m_["alt"], x["value"]) or _close(m_["value"], x["alt"])
                                for x in ref_vals)
        not_in_ref = [m_ for m_ in added if not in_ref(m_)]
        segs.append({"dataset": dataset, "system": system, "lang": lang, "row_id": r, "n_numbers": len(a),
                     "added": len(added), "added_not_in_ref": len(not_in_ref),
                     "added_not_in_ref_values": ";".join(f"{m_['value']:g}" for m_ in not_in_ref),
                     "source": src, "output": hyp, "reference": ref})
        for x, y in zip(a, b):
            pres = x["status"] in PRESERVED_STATUSES and y["status"] in PRESERVED_STATUSES
            rows.append({"dataset": dataset, "system": system, "lang": lang, "row_id": r} | x |
                        {"ref_status": y["status"], "ref_surface": y["out_surface"], "ref_form": y["out_form"],
                         "style_diff": bool(pres and _family(x["status"]) != _family(y["status"]))})
    return rows, segs


def public_number_rows(rows, blank_datasets=("flores200", "afridoc")):
    """Copy of audit rows/segments safe for the public repo: for datasets whose text may not be published
    (FLORES gated; AFRIDOC until its licence is confirmed) source/reference text and surfaces are blanked;
    system outputs stay (they are ours) except where the 'system' is the reference."""
    out = []
    for r in rows:
        r = dict(r)
        if any(str(r.get("dataset", "")).startswith(b) for b in blank_datasets):
            for k in ("source", "reference", "src_surface", "ref_surface"):
                if k in r:
                    r[k] = ""
            if r.get("system") == "reference":
                for k in ("output", "out_surface"):
                    if k in r:
                        r[k] = ""
        out.append(r)
    return out


def public_number_sample(sample, blank_datasets=("flores200", "afridoc")):
    """Public copy of number_audit_sample output: FLORES (gated) and AFRIDOC (licence unconfirmed) rows keep
    ids, labels and system-output numbers only; TICO-19 (CC0) keeps its text."""
    s = sample.copy()
    m = s.dataset.astype(str).apply(lambda d: any(d.startswith(b) for b in blank_datasets))
    for c in ("source", "reference", "src_numbers", "ref_numbers"):
        s.loc[m, c] = ""
    ref = m & (s.system == "reference")
    for c in ("output", "out_numbers", "out_surface"):
        s.loc[ref, c] = ""
    return s


def number_summary(rows, segs, old_kept=None):
    """
    Headline per dataset x system x language x class (+ 'avg' over languages and 'all' classes):
    n, exact_% (old style), preserved_%, wrong_value_%, missing_%, truncated_%, style_diff_%, each status %,
    and per language (cls 'all') added_not_in_ref_% (= share of segments with an added number the
    reference does not have). old_kept: optional {(dataset, system, lang): old quantities_kept_%}.
    """
    import pandas as pd
    df, sg = pd.DataFrame(rows), pd.DataFrame(segs)
    out = []
    for (ds, sysname, lang), g in df.groupby(["dataset", "system", "lang"], sort=False):
        s = sg[(sg.dataset == ds) & (sg.system == sysname) & (sg.lang == lang)]
        for cls in list(dict.fromkeys(g.cls)) + ["all"]:
            x = g if cls == "all" else g[g.cls == cls]
            pc = lambda mask: round(100 * float(mask.mean()), 2) if len(x) else None
            r = {"dataset": ds, "system": sysname, "lang": lang, "cls": cls, "n": len(x),
                 "exact_%": pc(x.status == "exact"), "preserved_%": pc(x.status.isin(PRESERVED_STATUSES)),
                 "wrong_value_%": pc(x.status == "wrong_value"), "missing_%": pc(x.status == "missing"),
                 "truncated_%": pc(x.status == "truncated"), "style_diff_%": pc(x.style_diff)}
            r |= {f"{st}_%": pc(x.status == st) for st in AUDIT_STATUSES}
            if cls == "all":
                r["added_not_in_ref_%"] = round(100 * float((s.added_not_in_ref > 0).mean()), 2) if len(s) else None
            if old_kept and cls == "quantity":
                r["old_quantities_kept_%"] = old_kept.get((ds, sysname, lang))
            out.append(r)
    res = pd.DataFrame(out)
    num = [c for c in res.columns if c.endswith("_%")]
    avg = res.groupby(["dataset", "system", "cls"], sort=False)[num].mean().round(2).reset_index()
    avg["n"] = res.groupby(["dataset", "system", "cls"], sort=False)["n"].sum().values
    return pd.concat([res, avg.assign(lang="avg")], ignore_index=True)


def number_ratio_bootstrap_langs(rows_a, rows_b, doc_of, metric="preserved", langs=LANGS, cls="quantity", n=1000, seed=42):
    """
    Paired bootstrap of a number-level rate (preserved or wrong_value, in %): per document the numerator and
    the number of source numbers (class cls) are summed and documents are resampled with the shared draws
    (_doc_resamples), so the rate is a ratio of resampled sums. rows_* = number_audit_details rows.
    """
    import numpy as np
    want = PRESERVED_STATUSES if metric == "preserved" else ("wrong_value",)
    n_docs = max(doc_of) + 1
    times = np.stack([np.bincount(r, minlength=n_docs) for r in _doc_resamples(n_docs, n, seed)])
    rows, boot = [], {"a": [], "b": []}
    for lang in langs:
        res = {"lang": lang}
        for side, R in (("a", rows_a), ("b", rows_b)):
            num, den = np.zeros(n_docs), np.zeros(n_docs)
            for r in R:
                if r["lang"] == lang and r["cls"] == cls:
                    den[doc_of[r["row_id"]]] += 1
                    num[doc_of[r["row_id"]]] += r["status"] in want
            res[side] = 100 * num.sum() / max(den.sum(), 1)
            boot[side].append(100 * (times @ num) / np.maximum(times @ den, 1))
        rows.append(res)
    return _bootstrap_table(rows, boot, metric, digits=2)


def number_significance(rows, pairs, doc_of, dataset, langs=LANGS, cls="quantity", n=1000, seed=42):
    """Two-sided paired bootstrap + Holm over languages for preserved_% and wrong_value_%, per pair (A, B)."""
    import pandas as pd
    by = {}
    for r in rows:
        by.setdefault(r["system"], []).append(r)
    frames = []
    for a, b in pairs:
        if a not in by or b not in by:
            continue
        for metric in ("preserved", "wrong_value"):
            t = number_ratio_bootstrap_langs(by[a], by[b], doc_of, metric, langs, cls, n, seed)
            t["p_holm"] = pd.Series(_holm(t.drop(index="avg")["p_two_sided"].to_dict()))
            t.columns = [c.replace(f"_{metric}", "_rate") if c in (f"A_{metric}", f"B_{metric}") else c for c in t.columns]
            frames.append(t.reset_index().assign(dataset=dataset, A=a, B=b, metric=metric, cls=cls, test="two-sided",
                                                 resampling=f"documents ({max(doc_of) + 1})"))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _suggest_label(r):
    """Rule-based first-pass label (suggested_label, reason) for one audit row (not a human judgement)."""
    st, ref = r["auto_status"], r.get("ref_status")
    if st in ("exact", "format_variant", "ethiopic", "scale_variant"):
        return "correct", f"same value written as {st.replace('_', ' ')}"
    if st == "word_form":
        return ("unclear", "matched an ambiguous number word") if r.get("out_weak") else ("correct", "number word with the same value")
    if st == "calendar_converted":
        return "correct", "year minus 7/8 marked as Ethiopian calendar (ዓ.ም.)"
    if st == "calendar_converted_unmarked":
        return "unclear", "year minus 7/8 WITHOUT a calendar marker: correct conversion or misleading? (human decision)"
    if st == "calendar_error":
        return "error", "the Gregorian year itself labelled as Ethiopian calendar (ዓ.ም.)"
    if st == "truncated":
        return "error", "output hit the length limit before this number"
    if st == "wrong_value":
        return ("extractor_bug", "the reference has the same other number: likely source extraction/alignment") \
            if ref == "wrong_value" else ("error", "output has a different number of the same class")
    if st == "missing":
        if ref == "missing":
            return "unclear", "the reference also has no trace: paraphrase or a lexicon gap"
        return "error", "no trace of the number in the output"
    return "unclear", ""


def number_audit_sample(details, segs, n_per_cell=25, n_exact=5, seed=0, manual=None, take_all=UNCLEAR_STATUSES,
                        extra=None):
    """
    Stratified audit sample by dataset x language x status: up to n_per_cell rows of every non-exact status,
    n_exact exact rows per (dataset, language) to catch extractor false positives. Columns: sample_id, dataset,
    system, lang, row_id, value, source, output, reference, src_numbers / out_numbers / ref_numbers (detected),
    auto_status, ref_status, suggested_label, reason, human_label, note. manual: {sample_id: (label, reason)}
    from a reviewer overrides the rule-based suggestion (marked in 'suggested_by').
    """
    import pandas as pd
    rng = random.Random(seed)
    text = {(s["dataset"], s["system"], s["lang"], s["row_id"]): s for s in segs}
    cells = {}
    for r in details:
        cells.setdefault((r["dataset"], r["lang"], r["status"]), []).append(r)
    rows = []
    sid = lambda r: f"{r['dataset']}|{r['system']}|{r['lang']}|{r['row_id']}|{r['k']}"
    forced = {sid(r): r for r in details if manual and sid(r) in manual}       # reviewed rows always stay
    for (ds, lang, st), rs in sorted(cells.items()):
        rs = sorted(rs, key=lambda r: (r["system"], r["row_id"], r["k"]))
        rng.shuffle(rs)
        chosen = rs if st in take_all else rs[:n_exact if st == "exact" else n_per_cell]
        ids = {sid(r) for r in chosen}
        chosen += [r for k, r in forced.items() if k not in ids and r["dataset"] == ds and r["lang"] == lang and r["status"] == st]
        for r in chosen:
            s = text[(ds, r["system"], lang, r["row_id"])]
            fmt = lambda t, l: "; ".join(f"{m_['surface']}={m_['value']:g}" for m_ in extract_numbers(t, l) if m_["value"] is not None)
            row = {"sample_id": f"{ds}|{r['system']}|{lang}|{r['row_id']}|{r['k']}", "dataset": ds, "system": r["system"],
                   "lang": lang, "row_id": r["row_id"], "value": f"{r['value']:g}", "cls": r["cls"],
                   "source": s["source"], "output": s["output"], "reference": s["reference"],
                   "src_numbers": "; ".join(f"{m_['surface']}={m_['value']:g}" for m_ in extract_numbers(s["source"], "en", True) if m_["value"] is not None),
                   "out_numbers": fmt(s["output"], lang), "ref_numbers": fmt(s["reference"], lang),
                   "auto_status": st, "out_surface": r["out_surface"], "ref_status": r["ref_status"], "out_weak": r["out_weak"]}
            lab, why = _suggest_label(row)
            row["suggested_by"] = "rule"
            if manual and row["sample_id"] in manual:
                m_ = manual[row["sample_id"]]
                if m_[2] == st:            # reviewed under the same status
                    lab, why, row["suggested_by"] = m_[0], m_[1], "reviewer (Claude)"
                else:
                    why += f" [reviewer label '{m_[0]}' was for status {m_[2]}: re-review]"
            row |= {"suggested_label": lab, "reason": why, "human_label": "", "note": ""}
            rows.append(row)
    df = pd.DataFrame(rows).assign(sample_source="stratified")
    if extra is not None and len(extra):        # e.g. disagreements with external annotations
        df = pd.concat([df, extra.assign(sample_source=extra.get("sample_source", "extra"))], ignore_index=True)
    return df


def score_number_audit(paths, summary=None):
    """
    Read labelled audit sheets (CSV, one per language; human_label in correct / error / extractor_bug /
    unclear) and report, per dataset x language x auto_status, the precision of the auto status:
    preserved statuses -> share labelled 'correct', error statuses -> share labelled 'error' ('unclear'
    rows excluded). Computed from human labels only, and with suggested_label filling empty human labels
    (reported separately). With a number_summary table, also corrected preserved / error rates per system
    (status rate x share of that status that is really correct / an error).
    """
    import glob as _glob
    import pandas as pd
    files = [f for p in ([paths] if isinstance(paths, str) else paths) for f in sorted(_glob.glob(p))]
    df = pd.concat([pd.read_csv(f, keep_default_na=False, dtype=str) for f in files], ignore_index=True)
    df["label_fallback"] = df.human_label.where(df.human_label.str.strip() != "", df.suggested_label)
    expect = lambda st: "correct" if st in PRESERVED_STATUSES else ("error" if st in ERROR_STATUSES else None)
    out = []
    for (ds, lang, st), g in df.groupby(["dataset", "lang", "auto_status"]):
        r = {"dataset": ds, "lang": lang, "auto_status": st, "n": len(g)}
        for name, col in (("human", "human_label"), ("with_suggested", "label_fallback")):
            lab = g[col].str.strip()
            lab = lab[(lab != "") & (lab != "unclear")]
            r[f"n_labelled_{name}"] = len(lab)
            r[f"precision_{name}"] = round(float((lab == expect(st)).mean()), 3) if len(lab) and expect(st) else None
            r[f"share_correct_{name}"] = round(float((lab == "correct").mean()), 3) if len(lab) else None
        out.append(r)
    prec = pd.DataFrame(out)
    if summary is None:
        return prec, None
    corr = []
    s = summary[(summary.cls == "quantity") & (summary.lang != "avg")]
    for _, x in s.iterrows():
        p = prec[(prec.dataset == x.dataset) & (prec.lang == x.lang)].set_index("auto_status")
        for name in ("human", "with_suggested"):
            col = f"share_correct_{name}"
            ok = sum((x[f"{st}_%"] or 0) * (p.loc[st, col] if st in p.index and p.loc[st, col] is not None else (1.0 if st in PRESERVED_STATUSES else 0.0))
                     for st in AUDIT_STATUSES)
            corr.append({"dataset": x.dataset, "system": x.system, "lang": x.lang, "labels": name,
                         "preserved_%": x["preserved_%"], "corrected_preserved_%": round(ok, 2),
                         "corrected_error_%": round(100 - ok, 2)})
    return prec, pd.DataFrame(corr)


NUMBER_AUDIT_PAIRS = [("m1_mix", "zs_2b"), ("nllb600_ft", "nllb600_zs"), ("m1_mix", "nllb600_ft")]


def run_number_audit(sets, out_dir, private_dir, pairs=NUMBER_AUDIT_PAIRS, manual_path=None, n=1000, seed=42):
    """
    The full number audit over every dataset in `sets` (pdata.number_audit_sets()):
      out_dir/<dataset>_<system>.jsonl.gz  per source number (public: FLORES/AFRIDOC text blanked)
      out_dir/number_summary.csv        number_summary (+ old quantities_kept_% for comparison)
      out_dir/number_significance.csv   preserved_% and wrong_value_% (quantities), two-sided, Holm, documents
      out_dir/sample_public.csv         audit sample with FLORES/AFRIDOC text blanked
      private_dir/sample.csv            the full-text audit sample (Drive only -> annotators' sheets)
    manual_path: CSV (sample_id, reviewed_status, label, reason) of reviewed rows (override the rule-based
    suggestion while the row keeps the reviewed status; reviewed rows are always in the sample).
    """
    import pandas as pd
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(private_dir, exist_ok=True)
    rows, segs, sig, old = [], [], [], {}
    for ds, S in sets.items():
        units, langs = S["units"], S["langs"]
        U = units.to_list() if hasattr(units, "to_list") else list(units)
        outs = {s: load_outputs(p) for s, p in S["outputs"].items() if p and os.path.exists(p)}
        ref_rows = None
        if S.get("reference_rows_from_outputs") and outs:
            first = next(iter(outs.values()))
            ref_rows = {l: sorted({o["row_id"] for o in first if _target(o) == l}) for l in langs}
        ds_rows = []
        for s, o in [("reference", None)] + list(outs.items()):
            r, g = number_audit_details(o, units, langs, ds, s, ref_rows=ref_rows)
            ds_rows += r; segs += g
            save_outputs(public_number_rows(r), os.path.join(out_dir, f"{ds}_{s}.jsonl.gz"))
            items = [{"trg": l, "row_id": i, "hypothesis": U[i][l]} for l in langs
                     for i in (ref_rows[l] if ref_rows else range(len(U))) if U[i].get(l)] if o is None else o
            for l in langs:
                k = [numbers_kept(U[x["row_id"]]["en"], x["hypothesis"], "quantity") for x in items if _target(x) == l]
                k = [x for x in k if x is not None]
                old[(ds, s, l)] = round(100 * sum(k) / max(len(k), 1), 2)
        rows += ds_rows
        sig.append(number_significance(ds_rows, pairs, _group_index(list(S["groups"]), len(U)), ds, langs, n=n, seed=seed))
    summary = number_summary(rows, segs, old_kept=old)
    summary.to_csv(os.path.join(out_dir, "number_summary.csv"), index=False)
    sig = pd.concat(sig, ignore_index=True)
    sig.to_csv(os.path.join(out_dir, "number_significance.csv"), index=False)
    manual = None
    if manual_path and os.path.exists(manual_path):
        m = pd.read_csv(manual_path, keep_default_na=False)
        manual = {r.sample_id: (r.label, r.reason, r.reviewed_status) for r in m.itertuples()}
    sample = number_audit_sample(rows, segs, manual=manual)
    sample.to_csv(os.path.join(private_dir, "sample.csv"), index=False)
    public_number_sample(sample).to_csv(os.path.join(out_dir, "sample_public.csv"), index=False)
    return {"rows": rows, "segs": segs, "summary": summary, "significance": sig, "sample": sample}


def mine_number_words(pairs, lang, top=8, min_count=3):
    """
    Candidate number words from training pairs: where the English source has exactly one quantity and the
    reference has no digit, count the reference tokens per source value; rank by count and lift (share of
    the value's references containing the token / share of all references containing it). Candidates for a
    human to verify - never added to the lexicon automatically. pairs: [(source, reference)].
    """
    import pandas as pd
    tok = lambda t: set(re.findall(r"[^\W\d_]+(?:['’-][^\W\d_]+)*", _nw_normalize(t, lang)[0] if lang in _nw_config() else (t or "").lower()))
    by_val, df_all, n_all = {}, Counter(), 0
    for s, r in pairs:
        toks = tok(r)
        df_all.update(toks); n_all += 1
        q = [m_ for m_ in extract_numbers(s, "en", source=True) if m_["cls"] == "quantity" and m_["form"] == "digit"]
        if len(q) != 1 or _NUM.search(_prep_numbers(r)):
            continue
        by_val.setdefault(q[0]["value"], []).append(toks)
    rows = []
    for v, docs in by_val.items():
        c = Counter(t for d in docs for t in d)
        for t, k in c.items():
            if k < min_count:
                continue
            lift = (k / len(docs)) / (df_all[t] / max(n_all, 1))
            rows.append({"lang": lang, "value": v, "n_pairs": len(docs), "token": t, "count": k, "lift": round(lift, 2)})
    df = pd.DataFrame(rows, columns=["lang", "value", "n_pairs", "token", "count", "lift"])
    if df.empty:
        return df
    df = df.sort_values(["value", "lift", "count"], ascending=[True, False, False])
    return df.groupby("value").head(top).reset_index(drop=True)


def _fold(text):
    """Lower-case, no diacritics (Yorùbá tone marks etc.) - for unit-word matching."""
    d = unicodedata.normalize("NFD", (text or "").lower())
    return unicodedata.normalize("NFC", "".join(c for c in d if unicodedata.category(c) != "Mn"))


def _unit_near(text, start, end, unit, lang, window, words):
    w = text[max(0, start - window): end + window]
    if any(_canon_unit(m.group(1)) == unit for m in _UNIT_ANY.finditer(w)):
        return True
    return words and any(re.search(p, _fold(w)) for p in UNIT_WORDS.get(lang, {}).get(unit, ()))


def unit_pairs_kept(src, hyp, lang=None, window=40, words=True):
    """
    None if the source has no number+unit pair; else True if, for every pair (e.g. '30 mg',
    '20%'), the number appears in hyp with the unit within `window` characters - written as a
    symbol, or (words=True) as a unit word of `lang` from UNIT_WORDS.
    """
    pairs = [(n["value"], n["unit"]) for n in source_numbers(src) if n["unit"]]
    if not pairs:
        return None
    t, ments = number_mentions(hyp)
    return all(any(v == hv and _unit_near(t, s, e, u, lang, window, words) for hv, s, e in ments)
               for v, u in pairs)


def mine_unit_words(train_ds, langs=("am", "ha", "sw", "yo", "zu"), window=40, min_count=3,
                    min_share=0.15, min_lift=4.0, top=12):
    """
    Candidate unit words per (language, unit) from a TRAIN split (en + target columns): words
    found near the number in the reference when the English source has 'number + unit', compared
    with words near plain numbers.
    Returns {lang: {unit: {"n": pairs found, "candidates": [(word, count, share, lift), ...]}}}.
    Candidates are reviewed by hand and copied into UNIT_WORDS (never mine the test split).
    """
    words = lambda s: set(re.findall(r"[^\W\d_]+", _fold(s)))
    res = {}
    for lang in langs:
        near, bg, n_unit, n_bg = {}, Counter(), Counter(), 0
        for src, ref in zip(train_ds["en"], train_ds[lang]):
            t, ments = number_mentions(ref)
            for n in source_numbers(src):
                hits = [(s, e) for v, s, e in ments if v == n["value"]]
                if not hits or n["cls"] == "identifier":
                    continue
                s, e = hits[0]
                ws = words(t[max(0, s - window): e + window])
                if n["unit"]:
                    near.setdefault(n["unit"], Counter()).update(ws)
                    n_unit[n["unit"]] += 1
                else:
                    bg.update(ws)
                    n_bg += 1
        res[lang] = {}
        for unit, cnt in near.items():
            cands = []
            for w, c in cnt.items():
                share = c / n_unit[unit]
                lift = share / ((bg[w] + 1) / max(n_bg, 1))
                if c >= min_count and share >= min_share and lift >= min_lift:
                    cands.append((w, c, round(share, 2), round(lift, 1)))
            res[lang][unit] = {"n": n_unit[unit],
                               "candidates": sorted(cands, key=lambda x: (-x[1], -x[3]))[:top]}
    return res


# ----------------------------------------------------------------------------- coverage
def max_ngram_repeat(text, n=4):
    w = (text or "").split()
    if len(w) < n:
        return 0
    return max(Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1)).values())


_LOOP = re.compile(r"(.{1,30}?)\1{9,}", re.S)      # a 1-30 char unit repeated 10+ times in a row


def is_degenerate(text, ngram_threshold=8):
    """Decoding loop: a short string repeated 10+ times in a row ('ግግግ...', 'ṣíṣe-ṣíṣe-...')
    or one 4-word sequence 8+ times. Stricter than 'repetition', which also fires on references."""
    t = norm(text)
    return bool(_LOOP.search(t)) or max_ngram_repeat(t) >= ngram_threshold


def coverage_flags(hyp, ref, hit_limit=None, ratio_range=(0.5, 2.0), repeat_threshold=3):
    h, r = norm(hyp), norm(ref)
    ratio = len(h) / max(len(r), 1)
    return {"empty": len(h) == 0,
            "hit_limit": bool(hit_limit),
            "length_ratio": round(ratio, 3),
            "bad_length": not (ratio_range[0] <= ratio <= ratio_range[1]),
            "repetition": max_ngram_repeat(h) >= repeat_threshold,
            "degenerate": is_degenerate(h)}


# ----------------------------------------------------------------------------- language ID
# Pinned: the repo's default "model.bin" switched from v3 to v4 on 2026-11-05.
GLOTLID_FILE = "model_v4.bin"
GLOTLID_REVISION = "e9592e0a9bc3b6f2a946de94faaa188d1dd6f522"


def load_glotlid(filename=GLOTLID_FILE, revision=GLOTLID_REVISION):
    """GlotLID fastText model from Hugging Face (cis-lmu/glotlid), pinned version."""
    import fasttext
    from huggingface_hub import hf_hub_download
    return fasttext.load_model(hf_hub_download("cis-lmu/glotlid", filename, revision=revision))


def glotlid_predict(model, text):
    text = norm(text).replace("\n", " ")
    if not text:
        return None, 0.0
    try:
        labels, probs = model.predict(text, k=1)
        return labels[0].replace("__label__", ""), float(probs[0])
    except ValueError:                        # fastText + numpy 2 bug in .predict
        prob, label = model.f.predict(text, 1, 0.0, "strict")[0]
        return label.replace("__label__", ""), float(prob)


# ----------------------------------------------------------------------------- SSA-COMET
# unbabel-comet needs Transformers 4 and clashes with the training stack (Transformers 5,
# Colab's TensorFlow/protobuf). So COMET runs in a private Python env that this module
# creates and calls by itself; the notebook only calls the functions below.
COMET_ENV = "/content/comet-env"


def _comet_python(env_dir=COMET_ENV):
    return os.path.join(env_dir, "bin", "python")


def setup_comet_env(env_dir=COMET_ENV, python_version="3.11"):
    """Create the private COMET environment once per runtime (a few minutes)."""
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    if not os.path.exists(_comet_python(env_dir)):
        subprocess.run([sys.executable, "-m", "uv", "venv", env_dir, "--python", python_version], check=True)
    # setuptools<81 provides pkg_resources, which COMET's torchmetrics still imports;
    # uv-created envs don't include setuptools. Re-running is quick and repairs an existing env.
    subprocess.run([sys.executable, "-m", "uv", "pip", "install", "--python", _comet_python(env_dir),
                    "unbabel-comet", "sacrebleu", "setuptools<81"], check=True)
    print("COMET env ready:", env_dir)
    return env_dir


def _comet_predict_inprocess(data, model_name, batch_size, gpus):
    from comet import download_model, load_from_checkpoint
    model = load_from_checkpoint(download_model(model_name))
    out = model.predict(data, batch_size=batch_size, gpus=gpus, progress_bar=False)
    return {"system": float(out.system_score), "segments": [float(x) for x in out.scores]}


def comet_scores(srcs, hyps, refs=None, model_name=SSA_COMET_QE, batch_size=32, gpus=1,
                 env_dir=COMET_ENV):
    """
    SSA-COMET for one list of segments. refs=None -> QE model (source + translation only).
    Runs inside the private env (setup_comet_env) if it exists, otherwise in this process.
    COMET reads at most ~512 tokens, so use it on sentence-level outputs.
    """
    import subprocess, tempfile
    data = [{"src": norm(s), "mt": norm(h)} | ({"ref": norm(r)} if refs is not None else {})
            for s, h, r in zip(srcs, hyps, refs if refs is not None else [None] * len(hyps))]
    if not os.path.exists(_comet_python(env_dir)):
        return _comet_predict_inprocess(data, model_name, batch_size, gpus)

    with tempfile.TemporaryDirectory() as tmp:
        fin, fout = os.path.join(tmp, "in.json"), os.path.join(tmp, "out.json")
        with open(fin, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        env = os.environ | {"USE_TF": "0", "TRANSFORMERS_NO_TF": "1"}
        proc = subprocess.run([_comet_python(env_dir), os.path.abspath(__file__), "--comet-worker",
                               fin, fout, model_name, str(batch_size), str(gpus)],
                              env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError("COMET worker failed:\n" + proc.stderr[-3000:])
        with open(fout, encoding="utf-8") as f:
            return json.load(f)


# ----------------------------------------------------------------------------- MetricX-24 (report only)
# CIRCULARITY CAVEAT: TranslatePsy-AfriSLM's synthetic training data was filtered with a z-score average of
# AfriCOMET-QE, SSA-COMET (ssa-comet-mtl) and MetricX-24 (google/metricx-24-hybrid-xl-v2p6 WITHOUT reference,
# i.e. QE mode) - TranslatePsy paper, arXiv 2608.18655, sec. 3.2 and footnote 5; MetricX-24 hybrid XL WITH
# reference was also one of its evaluation metrics (footnote 12) and data-mix choices were made on benchmark
# results. We run the LARGE hybrid checkpoint (same family and training data, smaller) in REFERENCE mode, so
# scores may favour zero-shot TranslatePsy. Report-only; never a selection or success criterion.
METRICX_MODEL = "google/metricx-24-hybrid-large-v2p6"   # canonical float32 checkpoint (the -bfloat16 copy shifts segment scores up to ~0.5)
METRICX_TOKENIZER = "google/mt5-large"        # mT5 sizes share one SentencePiece vocabulary
METRICX_REPO = "https://github.com/google-research/metricx.git"
METRICX_COMMIT = "fc4978eb064670f7cc33e93ea4f52d38396b8ae6"
METRICX_ENV = "/content/metricx-env"


def _env_python(env_dir):
    for p in (os.path.join(env_dir, "bin", "python"), os.path.join(env_dir, "Scripts", "python.exe")):
        if os.path.exists(p):
            return p
    return os.path.join(env_dir, "bin", "python")


def setup_metricx_env(env_dir=METRICX_ENV, python_version="3.11"):
    """Private env for MetricX-24 (pins transformers 4.30.2) + the metricx code at METRICX_COMMIT."""
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    if not os.path.exists(_env_python(env_dir)):
        subprocess.run([sys.executable, "-m", "uv", "venv", env_dir, "--python", python_version], check=True)
    subprocess.run([sys.executable, "-m", "uv", "pip", "install", "--python", _env_python(env_dir), "transformers==4.30.2",
                    "sentencepiece==0.1.99", "numpy<2", "protobuf==3.20.3", "sacrebleu", "torch"], check=True)   # transformers 4.30 tokenizers need protobuf 3.20
    repo = os.path.join(env_dir, "metricx")
    if not os.path.exists(repo):
        subprocess.run(["git", "clone", "-q", METRICX_REPO, repo], check=True)
    subprocess.run(["git", "-C", repo, "checkout", "-q", METRICX_COMMIT], check=True)
    print("MetricX env ready:", env_dir)
    return env_dir


def _metricx_predict_inprocess(data, model_name, tokenizer_name, repo_dir, batch_size, max_len, qe):
    """Batched version of metricx24/predict.py: same input string, same truncation + EOS removal, padded batches."""
    import sys
    import torch
    import transformers
    sys.path.insert(0, repo_dir)
    from metricx24 import models
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = transformers.AutoTokenizer.from_pretrained(tokenizer_name)
    # float32 compute (bf16 weights upcast losslessly): in bf16, padded batches change scores by up to ~0.16
    model = models.MT5ForRegression.from_pretrained(model_name, torch_dtype=torch.float32).to(dev).eval()
    texts = [f"source: {d['src']} candidate: {d['mt']}" + ("" if qe else f" reference: {d['ref']}") for d in data]
    ids = [x[:-1] for x in tok(texts, max_length=max_len, truncation=True, padding=False)["input_ids"]]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]), reverse=True)
    out = [None] * len(ids)
    for k in range(0, len(order), batch_size):
        b = order[k:k + batch_size]
        L = max(len(ids[i]) for i in b)
        x = torch.tensor([ids[i] + [tok.pad_token_id] * (L - len(ids[i])) for i in b], device=dev)
        m = torch.tensor([[1] * len(ids[i]) + [0] * (L - len(ids[i])) for i in b], device=dev)
        with torch.no_grad():
            pred = model(input_ids=x, attention_mask=m).predictions.float().tolist()
        for i, p in zip(b, pred):
            out[i] = float(p)
    return {"system": sum(out) / max(len(out), 1), "segments": out}


def metricx_scores(srcs, hyps, refs=None, model_name=METRICX_MODEL, tokenizer=METRICX_TOKENIZER, batch_size=16,
                   max_len=1536, env_dir=METRICX_ENV):
    """MetricX-24 scores (0-25, LOWER = better) in the private env; refs=None -> QE mode."""
    import subprocess, tempfile
    qe = refs is None
    data = [{"src": norm(s), "mt": norm(h), "ref": "" if qe else norm(r)}
            for s, h, r in zip(srcs, hyps, refs if refs is not None else [None] * len(hyps))]
    with tempfile.TemporaryDirectory() as tmp:
        fin, fout = os.path.join(tmp, "in.json"), os.path.join(tmp, "out.json")
        with open(fin, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        proc = subprocess.run([_env_python(env_dir), os.path.abspath(__file__), "--metricx-worker", fin, fout, model_name,
                               tokenizer, os.path.join(env_dir, "metricx"), str(batch_size), str(max_len), str(int(qe))],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError("MetricX worker failed:\n" + proc.stderr[-3000:])
        with open(fout, encoding="utf-8") as f:
            return json.load(f)


def metricx_for_system(outputs, units_ds, langs, cache_path=None, dataset=None, qe=False, **kw):
    """MetricX per language for one system (segments in row_id order), cached like comet_for_system:
    one entry per language, keyed on model, mode, dataset and the exact (id, hypothesis) list."""
    cache = {}
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            cache = json.load(f)
    U = units_ds.to_list() if hasattr(units_ds, "to_list") else list(units_ds)
    res = {}
    for lang in langs:
        o = sorted([x for x in outputs if _target(x) == lang], key=lambda x: x["row_id"])
        if not o:
            continue
        key = _fingerprint({"model": kw.get("model_name", METRICX_MODEL), "qe": qe, "dataset": dataset,
                            "outputs": [(x["id"], x["hypothesis"]) for x in o]})
        if cache.get(lang, {}).get("key") != key:
            cache[lang] = {"key": key, "scores": metricx_scores(
                [U[x["row_id"]]["en"] for x in o], [x["hypothesis"] for x in o],
                None if qe else [U[x["row_id"]][lang] for x in o], **kw)}
            if cache_path:
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(cache, f)
        res[lang] = cache[lang]["scores"]
    return res


def metricx_report(sets, out_path, cache_dir, systems=("zs_2b", "m1_mix", "nllb600_zs", "nllb600_ft"), **kw):
    """Mean MetricX-24 (reference mode; lower = better) per dataset x system x language (+ avg, avg4) for the
    sets of pdata.m2_report_sets(); report-only (see the circularity caveat above). Writes out_path (CSV)."""
    import pandas as pd
    rows = []
    for ds, S in sets.items():
        for s in systems:
            p = S["outputs"].get(s)
            if not p or not os.path.exists(p):
                continue
            res = metricx_for_system(load_outputs(p), S["units"], S["langs"],
                                     cache_path=os.path.join(cache_dir, f"metricx_{ds}_{s}.json"), dataset=ds, **kw)
            per = {l: sum(v["segments"]) / len(v["segments"]) for l, v in res.items()}
            for l, v in per.items():
                rows.append({"dataset": ds, "system": s, "lang": l, "metricx": round(v, 3), "n": len(res[l]["segments"])})
            rows.append({"dataset": ds, "system": s, "lang": "avg", "metricx": round(sum(per.values()) / len(per), 3)})
            l4 = [per[l] for l in REPORT_L4 if l in per]
            rows.append({"dataset": ds, "system": s, "lang": "avg4", "metricx": round(sum(l4) / len(l4), 3)})
    df = pd.DataFrame(rows).assign(model=kw.get("model_name", METRICX_MODEL), mode="reference", note="lower is better; report only")
    df.to_csv(out_path, index=False)
    return df


def _fingerprint(obj):
    return hashlib.sha1(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def comet_for_system(outputs, units_ds, langs=("am", "ha", "sw", "yo", "zu"),
                     models=None, cache_path=None, dataset=None, **kw):
    """
    SSA-COMET (+QE) for one system's sentence-level outputs, per language.
    Returns {lang: {metric: {"system", "segments"}}} -> pass as comet_by_lang to evaluate_system.
    Segments follow row_id order (same as evaluate_language).
    Cache (cache_path): one entry per (lang, metric), keyed by the model name and the exact
    (id, hypothesis) list, so regenerated outputs or a new metric are recomputed and nothing
    else is. Cache files in the old format (no keys) are treated as stale.
    dataset: test-set name, added to the cache key (ids like 'sent-5-en-am' exist in every test set);
             None keeps the AFRIDOC keys, so existing caches stay valid.
    """
    models = models or {"ssa_comet_qe": SSA_COMET_QE}
    cache = {}
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            cache = json.load(f)
        if cache.get("_format") != 2:
            print(f"{cache_path}: old cache format, recomputing")
            cache = {}
    cache["_format"] = 2
    res = {}
    for lang in langs:
        o = sorted([x for x in outputs if _target(x) == lang], key=lambda x: x["row_id"])
        if not o:
            continue
        srcs = [units_ds[x["row_id"]]["en"] for x in o]
        refs = [units_ds[x["row_id"]][lang] for x in o]
        hyps = [x["hypothesis"] for x in o]
        res[lang] = {}
        for k, m in models.items():
            entry = f"{lang}|{k}"
            key = _fingerprint({"model": m, "outputs": [(x["id"], x["hypothesis"]) for x in o]} |
                               ({"dataset": dataset} if dataset else {}))
            if cache.get(entry, {}).get("key") != key:
                cache[entry] = {"key": key, "scores": comet_scores(
                    srcs, hyps, None if k.endswith("_qe") else refs, model_name=m, **kw)}
                if cache_path:                                     # save after every entry
                    with open(cache_path, "w", encoding="utf-8") as f:
                        json.dump(cache, f)
            res[lang][k] = cache[entry]["scores"]
        print(lang, {k: round(v["system"], 4) for k, v in res[lang].items()})
    return res


# ----------------------------------------------------------------------------- evaluation
def evaluate_language(outputs, lang, units_ds, docs_ds, doc_of=None, glotlid=None,
                      comet=None, n_bootstrap=1000, details_path=None):
    """
    outputs : list of output records for ONE level (all languages allowed; filtered by lang)
    units_ds: raw HF test split the outputs came from ("health" or "doc_health_5"), has en + lang
    docs_ds : raw HF "doc_health" test split (61 documents) -> references for d-chrF/d-BLEU.
              None (test sets without documents, e.g. TICO-19, FLORES): no d-chrF/d-BLEU; corpus
              chrF and BLEU over the sentences instead (columns 'chrf', 'bleu'). With documents the
              output is unchanged (no new columns).
    doc_of  : precomputed map_rows_to_docs result (computed if None)
    glotlid : loaded GlotLID model or None (skip)
    comet   : optional dict {"ssa_comet": {...}, "ssa_comet_qe": {...}} from comet_scores,
              segments in the same order as this language's outputs sorted by row_id
    """
    outs = sorted([o for o in outputs if _target(o) == lang], key=lambda o: o["row_id"])
    if not outs:
        return None
    if doc_of is None and docs_ds is not None:
        doc_of = map_rows_to_docs(units_ds["en"], docs_ds["en"])

    hyp_by_row = {o["row_id"]: o["hypothesis"] for o in outs}
    srcs = [units_ds[o["row_id"]]["en"] for o in outs]
    refs = [units_ds[o["row_id"]][lang] for o in outs]
    hyps = [o["hypothesis"] for o in outs]

    res = {"lang": lang, "n": len(outs), "complete": len(outs) == len(units_ds)}
    if docs_ds is None:          # sentence-level test set: corpus scores over sentences
        h, r = [norm(x) for x in hyps], [norm(x) for x in refs]
        res["chrf"], _ = _score(sacrebleu.metrics.CHRF(), h, r)
        res["bleu"], _ = _score(sacrebleu.metrics.BLEU(), h, r)
    else:
        res |= doc_scores(hyp_by_row, doc_of, docs_ds[lang], n_bootstrap) if res["complete"] else \
            {"d_chrf": None, "d_chrf_ci95": None, "d_bleu": None, "d_bleu_ci95": None}
    res["chrfpp"], seg_chrf = segment_chrfpp(hyps, refs)

    # numbers and units: every metric also on the references (*_ref_%) as a baseline, since
    # references paraphrase ("1 in 3" -> "one in three") and contain their own errors
    rate = lambda xs: round(100 * sum(x for x in xs if x is not None) /
                            max(sum(x is not None for x in xs), 1), 2)
    pct = lambda xs: round(100 * sum(map(bool, xs)) / max(len(xs), 1), 2)
    seg = {}
    for side, texts in (("hyp", hyps), ("ref", refs)):
        seg[side] = {"num": [numbers_kept(s, t) for s, t in zip(srcs, texts)],
                     "added": [numbers_added(s, t) for s, t in zip(srcs, texts)],
                     "units": [unit_pairs_kept(s, t, lang) for s, t in zip(srcs, texts)],
                     "units_sym": [unit_pairs_kept(s, t, lang, words=False) for s, t in zip(srcs, texts)]}
        for c in NUMBER_CLASSES:
            seg[side][c] = [numbers_kept(s, t, c) for s, t in zip(srcs, texts)]
        matched = [numbers_matched(s, t) for s, t in zip(srcs, texts)]
        seg[side]["recall"] = round(100 * sum(m for m, _ in matched) / max(sum(n for _, n in matched), 1), 2)
    for side, sfx in (("hyp", ""), ("ref", "_ref")):
        S = seg[side]
        res[f"numbers_kept{sfx}_%"] = rate(S["num"])                 # overall, segment level
        for c in NUMBER_CLASSES:
            res[f"numbers_kept_{c}{sfx}_%"] = rate(S[c])
        res[f"numbers_recall{sfx}_%"] = S["recall"]                  # number level (micro)
        res[f"numbers_added{sfx}_%"] = pct(S["added"])               # % of all segments
        res[f"unit_pairs_kept{sfx}_%"] = rate(S["units"])            # symbol or unit word
        res[f"unit_pairs_symbol_kept{sfx}_%"] = rate(S["units_sym"])  # symbol only
    res["segments_with_numbers"] = sum(x is not None for x in seg["hyp"]["num"])
    for c in NUMBER_CLASSES:
        res[f"segments_with_{c}"] = sum(x is not None for x in seg["hyp"][c])
    res["segments_with_unit_pairs"] = sum(x is not None for x in seg["hyp"]["units"])
    res["eth_numerals_%"] = round(100 * sum(ethiopic_numeral_count(h) > 0 for h in hyps) / len(hyps), 2)
    res["eth_numerals_ref_%"] = round(100 * sum(ethiopic_numeral_count(r) > 0 for r in refs) / len(refs), 2)

    cov = [coverage_flags(h, r, o.get("hit_limit")) for h, r, o in zip(hyps, refs, outs)]
    for k in ["empty", "hit_limit", "bad_length", "repetition", "degenerate"]:
        res[f"{k}_%"] = round(100 * sum(c[k] for c in cov) / len(cov), 2)
    if all(o.get("hit_limit") is None for o in outs):      # external outputs: generation length limit unknown
        res["hit_limit_%"] = None
    res["repetition_ref_%"] = round(100 * sum(max_ngram_repeat(norm(r)) >= 3 for r in refs) / len(refs), 2)
    res["degenerate_ref_%"] = pct([is_degenerate(r) for r in refs])

    lid = [glotlid_predict(glotlid, h) for h in hyps] if glotlid is not None else None
    if lid is not None:
        lid_ref = [glotlid_predict(glotlid, r) for r in refs]
        for sfx, preds in (("", lid), ("_ref", lid_ref)):
            wrong = Counter(l for l, _ in preds if l is not None and l not in GLOTLID_OK[lang])
            res[f"wrong_lang{sfx}_%"] = round(100 * sum(wrong.values()) / len(preds), 2)
            res[f"wrong_lang{sfx}_labels"] = ", ".join(f"{l}:{c}" for l, c in wrong.most_common(4))

    if comet:
        for k, v in comet.items():
            res[k] = v["system"]

    if details_path:      # per-segment file for error analysis
        rows = []
        H = seg["hyp"]
        for i, (o, s, r, h, c) in enumerate(zip(outs, srcs, refs, hyps, cov)):
            row = {"id": o["id"], "row_id": o["row_id"], "lang": lang, "source": s,
                   "reference": r, "hypothesis": h, "chrfpp": round(seg_chrf[i], 2),
                   "numbers_kept": H["num"][i], "numbers_kept_ref": seg["ref"]["num"][i],
                   "numbers_added": H["added"][i], "unit_pairs_kept": H["units"][i]} | \
                  {f"numbers_kept_{k}": H[k][i] for k in NUMBER_CLASSES} | c
            if lid is not None:
                row["lid"], row["lid_prob"] = lid[i][0], round(lid[i][1], 3)
                row["lid_ref"] = lid_ref[i][0]
            if comet:
                for k, v in comet.items():
                    row[k] = round(float(v["segments"][i]), 4)
            rows.append(row)
        save_outputs(rows, details_path, append=True)
    return res


def evaluate_system(outputs, units_ds, docs_ds=None, langs=("am", "ha", "sw", "yo", "zu"),
                    glotlid=None, comet_by_lang=None, n_bootstrap=1000, details_path=None):
    """All languages for one system and one level -> pandas DataFrame (+ 'avg' row).
    docs_ds=None: sentence-level test set (corpus chrF/BLEU instead of d-chrF/d-BLEU)."""
    import pandas as pd

    if details_path and os.path.exists(details_path):
        os.remove(details_path)
    doc_of = map_rows_to_docs(units_ds["en"], docs_ds["en"]) if docs_ds is not None else None
    rows = []
    for lang in langs:
        r = evaluate_language(outputs, lang, units_ds, docs_ds, doc_of, glotlid,
                              (comet_by_lang or {}).get(lang), n_bootstrap, details_path)
        if r:
            rows.append(r)
    df = pd.DataFrame(rows).set_index("lang")
    # macro average over languages; counts (n, segments_with_*) and CIs are not averaged
    num_cols = [c for c in df.columns if df[c].dtype.kind in "fi" and not c.endswith("ci95")
                and c != "n" and not c.startswith("segments_with")]
    # COMET is on a 0-1 scale: 2 decimals would hide differences that matter (0.6096 vs 0.6045)
    df.loc["avg", num_cols] = [round(v, 4 if "comet" in c else 2) for c, v in df[num_cols].mean().items()]
    return df


# Columns for the paper tables (all are in the full evaluate_system output).
QUALITY_COLUMNS = ["d_chrf", "d_chrf_ci95", "d_bleu", "chrfpp", "ssa_comet", "ssa_comet_qe"]
SAFETY_COLUMNS = ["numbers_kept_%", "numbers_kept_ref_%",
                  "numbers_kept_quantity_%", "numbers_kept_quantity_ref_%",
                  "numbers_kept_year_%", "numbers_kept_identifier_%",
                  "numbers_added_%", "numbers_added_ref_%",
                  "unit_pairs_kept_%", "unit_pairs_kept_ref_%",
                  "degenerate_%", "hit_limit_%", "wrong_lang_%", "wrong_lang_ref_%"]


def select_columns(df, cols):
    return df[[c for c in cols if c in df.columns]]


# AFRIDOC-MT paper (arXiv 2501.06374 v2, EMNLP 2025), health domain, eng->X, d-chrF on
# sentence-level translations realigned to documents (= our d_chrf). Checked against the paper text:
#   Table 5 : NLLB-SFT 1.3B (jointly fine-tuned: 30 directions, health + tech, sentence level) and
#             bare NLLB-200 1.3B. Avg = the paper's eng->X average.
#   Table 15: NLLB-200 0.6B (bare; chrF of merged documents); no per-direction average in the paper.
# Their fine-tuning hyperparameters (steps, LR, checkpoint selection) could not be confirmed from the
# paper text: quote them only after checking Appendix B.2 of the PDF.
AFRIDOC_PAPER_D_CHRF = {
    "AfriDocMT NLLB-SFT 1.3B (30 dir, 2 domains)": {"am": 55.9, "ha": 67.4, "sw": 81.3, "yo": 61.5, "zu": 73.7, "avg": 68.0},
    "AfriDocMT NLLB-200 1.3B (bare)":              {"am": 49.8, "ha": 64.7, "sw": 75.5, "yo": 45.1, "zu": 69.0, "avg": 60.8},
    "AfriDocMT NLLB-200 0.6B (bare)":              {"am": 48.8, "ha": 62.7, "sw": 74.0, "yo": 42.6, "zu": 68.1, "avg": None},
}


def paper_comparison(ours, langs=LANGS, paper=AFRIDOC_PAPER_D_CHRF):
    """
    d-chrF table: our systems ({label: evaluate_system DataFrame}) next to the AFRIDOC-MT paper's
    numbers. An average the paper does not give is computed here and marked in 'note'.
    """
    import pandas as pd
    rows = {}
    for label, v in paper.items():
        r = {l: v[l] for l in langs}
        r["avg"], r["note"] = (v["avg"], "paper") if v.get("avg") is not None else \
            (round(sum(r[l] for l in langs) / len(langs), 2), "paper; avg computed here")
        rows[label] = r
    for label, df in ours.items():
        rows[label] = {l: df.loc[l, "d_chrf"] for l in langs} | {"avg": df.loc["avg", "d_chrf"], "note": "ours"}
    return pd.DataFrame(rows).T[list(langs) + ["avg", "note"]]


# ----------------------------------------------------------------------------- significance


def _complete_docs(outputs, lang, units_ds, doc_of, n_docs):
    hyp = {o["row_id"]: o["hypothesis"] for o in outputs if _target(o) == lang}
    if len(hyp) != len(units_ds):
        raise ValueError(f"{lang}: {len(hyp)} of {len(units_ds)} rows - document scores need complete outputs")
    return realign(hyp, doc_of, n_docs)


def paired_bootstrap_langs(outputs_a, outputs_b, units_ds, docs_ds, langs=LANGS, doc_of=None,
                           n=1000, seed=42, metric="chrf", digits=2):
    """
    Document-level paired bootstrap of system A vs B on d-chrF (metric="bleu": d-BLEU).
    The 61 test documents are resampled with replacement; the same resamples are used for both
    systems and for every language (documents are shared across languages), so the extra 'avg'
    row tests the macro average over languages. Uses per-document sufficient statistics, as
    SacreBLEU's own paired bootstrap does.
    Returns a DataFrame: delta (A - B, full test set), 95% CI of the delta, one-sided p = share of
    resamples with A <= B (0.0 means p < 1/n), and both systems' scores.
    """
    import numpy as np

    if metric not in ("chrf", "bleu"):
        raise ValueError(f"paired_bootstrap_langs scores realigned documents with chrf or bleu, not {metric!r} "
                         "(corpus chrF++ over sentences: sentence_bootstrap_langs)")
    if doc_of is None:
        doc_of = map_rows_to_docs(units_ds["en"], docs_ds["en"])
    m = sacrebleu.metrics.CHRF() if metric == "chrf" else sacrebleu.metrics.BLEU()
    k = len(docs_ds)
    idx = _doc_resamples(k, n, seed)
    score = lambda st: m._compute_score_from_stats(list(st)).score
    rows, boot = [], {"a": [], "b": []}
    for lang in langs:
        refs = [norm(r) for r in docs_ds[lang]]
        res = {"lang": lang}
        for side, outs in (("a", outputs_a), ("b", outputs_b)):
            st = np.array(m._extract_corpus_statistics(_complete_docs(outs, lang, units_ds, doc_of, k), [refs]))
            res[side] = score(st.sum(0))
            boot[side].append(np.array([score(st[i].sum(0)) for i in idx]))
        rows.append(res)
    return _bootstrap_table(rows, boot, f"d_{metric}", digits=digits)


def _doc_resamples(n_docs, n=1000, seed=42):
    """The (n, n_docs) document draws shared by all paired bootstraps (same seed -> same draws)."""
    import numpy as np
    return np.random.default_rng(seed).integers(0, n_docs, size=(n, n_docs))


def _bootstrap_table(rows, boot, name, digits):
    """
    rows: [{"lang", "a", "b"}] full-test-set scores; boot: {"a": [...], "b": [...]} one array of
    resampled scores per language. Adds the macro 'avg' row. One-sided p-values for both
    directions (p_A_not_better = share of resamples with A <= B; 0.0 means p < 1/n) and two-sided.
    digits=None keeps full precision (round once, when formatting a paper table).
    """
    import numpy as np
    import pandas as pd
    round_ = (lambda x, d: float(x)) if digits is None else round
    diffs = [a - b for a, b in zip(boot["a"], boot["b"])]
    rows = rows + [{"lang": "avg", "a": np.mean([r["a"] for r in rows]), "b": np.mean([r["b"] for r in rows])}]
    diffs.append(np.mean(boot["a"], axis=0) - np.mean(boot["b"], axis=0))
    out = []
    for r, d in zip(rows, diffs):
        lo, hi = np.percentile(d, [2.5, 97.5])
        p_nb, p_nw = float(np.mean(d <= 0)), float(np.mean(d >= 0))
        out.append({"lang": r["lang"], f"A_{name}": round_(r["a"], digits), f"B_{name}": round_(r["b"], digits),
                    "delta": round_(r["a"] - r["b"], digits), "ci95_low": round_(lo, digits),
                    "ci95_high": round_(hi, digits), "p_A_not_better": round(p_nb, 4),
                    "p_A_not_worse": round(p_nw, 4), "p_two_sided": round(min(1.0, 2 * min(p_nb, p_nw)), 4)})
    return pd.DataFrame(out).set_index("lang")


def segment_bootstrap_langs(details_a, details_b, doc_of, metric="ssa_comet", langs=LANGS,
                            n=1000, seed=42, digits=4):
    """
    Paired bootstrap of A vs B on a segment-level metric whose system score is the mean over
    segments (SSA-COMET, SSA-COMET-QE). details_a/b: rows of evaluate_system's details files
    (they carry per-segment scores). Resamples the test DOCUMENTS (all sentences of a drawn
    document together, since sentences of one document are not independent), with the same
    draws as paired_bootstrap_langs -> directly comparable with the d-chrF tests; the 'avg' row
    tests the macro average over languages.
    """
    import numpy as np
    n_docs = max(doc_of) + 1
    idx = _doc_resamples(n_docs, n, seed)
    times = np.stack([np.bincount(r, minlength=n_docs) for r in idx])     # how often each doc is drawn
    rows, boot = [], {"a": [], "b": []}
    for lang in langs:
        res = {"lang": lang}
        for side, det in (("a", details_a), ("b", details_b)):
            seg = {d["row_id"]: d[metric] for d in det if d["lang"] == lang}
            if len(seg) != len(doc_of) or any(v is None for v in seg.values()):
                raise ValueError(f"{lang}: {metric} missing for some of the {len(doc_of)} segments")
            total, count = np.zeros(n_docs), np.zeros(n_docs)
            for r, v in seg.items():
                total[doc_of[r]] += v
                count[doc_of[r]] += 1
            res[side] = total.sum() / count.sum()
            boot[side].append(times @ total / (times @ count))
        rows.append(res)
    return _bootstrap_table(rows, boot, metric, digits=digits)


def _group_index(groups, n_rows):
    """Cluster index per row: groups=None -> every sentence its own cluster; else one cluster per
    distinct label (e.g. TICO-19 documents, FLORES articles), numbered in order of appearance."""
    if groups is None:
        return list(range(n_rows))
    ids = {}
    return [ids.setdefault(g, len(ids)) for g in groups]


def sentence_bootstrap_langs(outputs_a, outputs_b, units_ds, groups=None, langs=LANGS,
                             n=1000, seed=42, metric="chrfpp", digits=2):
    """
    Paired bootstrap of A vs B on a CORPUS metric over sentences (test sets without documents):
    metric = "chrfpp" (default), "chrf" or "bleu". Per-sentence SacreBLEU sufficient statistics
    are summed over resampled clusters: groups=None resamples sentences (less conservative),
    groups = one label per units_ds row (documents/articles) resamples whole groups. Same draws for
    every language, so the 'avg' row tests the macro average. A and B must cover the same rows.
    """
    import numpy as np
    m = {"chrfpp": sacrebleu.metrics.CHRF(word_order=2), "chrf": sacrebleu.metrics.CHRF(),
         "bleu": sacrebleu.metrics.BLEU()}[metric]
    cluster = _group_index(groups, len(units_ds))
    k = max(cluster) + 1
    times = np.stack([np.bincount(r, minlength=k) for r in _doc_resamples(k, n, seed)])
    score = lambda st: m._compute_score_from_stats(list(st)).score
    rows, boot = [], {"a": [], "b": []}
    for lang in langs:
        res = {"lang": lang}
        hyp = {side: {o["row_id"]: o["hypothesis"] for o in outs if _target(o) == lang}
               for side, outs in (("a", outputs_a), ("b", outputs_b))}
        ids = sorted(hyp["a"])
        if not ids or ids != sorted(hyp["b"]):
            raise ValueError(f"{lang}: A and B cover different rows ({len(hyp['a'])} vs {len(hyp['b'])})")
        refs = [[norm(units_ds[i][lang]) for i in ids]]
        for side in ("a", "b"):
            st = np.array(m._extract_corpus_statistics([norm(hyp[side][i]) for i in ids], refs), dtype=float)
            per_cluster = np.zeros((k, st.shape[1]))
            np.add.at(per_cluster, [cluster[i] for i in ids], st)
            res[side] = score(st.sum(0))
            boot[side].append(np.array([score(s) for s in times @ per_cluster]))
        rows.append(res)
    return _bootstrap_table(rows, boot, metric, digits=digits)


def paired_bootstrap(outputs_a, outputs_b, lang, units_ds, docs_ds, doc_of=None,
                     n=1000, seed=42):
    """One language (kept for older notebooks): {'lang', 'delta_d_chrf', 'p_A_not_better'}."""
    r = paired_bootstrap_langs(outputs_a, outputs_b, units_ds, docs_ds, [lang], doc_of, n, seed).loc[lang]
    return {"lang": lang, "delta_d_chrf": float(r["delta"]), "p_A_not_better": float(r["p_A_not_better"])}


def _holm(pvals):
    """Holm-adjusted p-values for {name: p}."""
    out, running = {}, 0.0
    ordered = sorted(pvals.items(), key=lambda x: x[1])
    for j, (k, p) in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - j) * p))
        out[k] = round(running, 4)
    return out


def significance_table(systems, pairs, units_ds, docs_ds=None, langs=LANGS, n=1000, seed=42,
                       metric="chrf", test="two-sided", groups=None, sentence_p=False):
    """
    systems: {name: outputs}; pairs: [(A, B), ...] e.g. [("m1_mix", "zs_2b"), ("m1_mix", "nllb600_zs")].
    metric : "chrf"/"bleu" -> with docs_ds: document-level d-chrF/d-BLEU (paired_bootstrap_langs);
             without docs_ds: corpus chrF/BLEU over sentences, and "chrfpp" for corpus chrF++
             (sentence_bootstrap_langs);
             "ssa_comet"/"ssa_comet_qe" (or any per-segment score) -> mean segment score;
             then systems = {name: details rows}.
    test   : which p-value is Holm-corrected (p_holm): "two-sided" (default, used for every
             comparison in the paper) or "one-sided" (A better than B).
    docs_ds=None (sentence-level test sets): resample `groups` (one label per units_ds row, e.g.
             documents/articles) or, if groups is None, sentences. sentence_p=True additionally
             reports the sentence-resampled CI and p-values (less conservative) next to the group ones.
    One row per (pair, language) + 'avg'. Holm over the languages of each pair (not on 'avg').
    Column 'resampling' states the resampled unit.
    """
    import pandas as pd
    p_col = {"one-sided": "p_A_not_better", "two-sided": "p_two_sided"}[test]
    lexical = metric in ("chrf", "chrfpp", "bleu")
    if docs_ds is not None:
        doc_of = map_rows_to_docs(units_ds["en"], docs_ds["en"])
        unit = f"documents ({len(docs_ds)})"
    else:
        doc_of = _group_index(groups, len(units_ds))
        unit = f"groups ({max(doc_of) + 1})" if groups is not None else f"sentences ({len(units_ds)})"

    def one(a, b, grp):
        if docs_ds is not None:
            if lexical:
                return paired_bootstrap_langs(systems[a], systems[b], units_ds, docs_ds, langs, doc_of, n, seed, metric)
            return segment_bootstrap_langs(systems[a], systems[b], doc_of, metric, langs, n, seed)
        if lexical:
            return sentence_bootstrap_langs(systems[a], systems[b], units_ds, grp, langs, n, seed, metric)
        return segment_bootstrap_langs(systems[a], systems[b], _group_index(grp, len(units_ds)), metric, langs, n, seed)

    frames = []
    for a, b in pairs:
        df = one(a, b, groups)
        df["p_holm"] = pd.Series(_holm(df.drop(index="avg")[p_col].to_dict()))
        if sentence_p and docs_ds is None and groups is not None:
            s = one(a, b, None)
            df["ci95_low_sentences"], df["ci95_high_sentences"] = s["ci95_low"], s["ci95_high"]
            df["p_two_sided_sentences"] = s["p_two_sided"]
            df["p_holm_sentences"] = pd.Series(_holm(s.drop(index="avg")[p_col].to_dict()))
        df.insert(0, "resampling", unit); df.insert(0, "test", test); df.insert(0, "B", b); df.insert(0, "A", a)
        frames.append(df.reset_index())
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------- metric disagreement
def tone_marks(text):
    """Combining marks per 100 letters (NFD). For Yoruba = density of tone marks / underdots."""
    d = unicodedata.normalize("NFD", text)
    return round(100 * sum(unicodedata.combining(c) > 0 for c in d) / max(sum(c.isalpha() for c in d), 1), 1)


def metric_disagreement(details_a, details_b, x="chrfpp", y="ssa_comet", langs=LANGS,
                        eps_x=1.0, eps_y=0.01):
    """
    Where do two metrics disagree about A vs B (e.g. chrF++ says M1 is better, COMET says worse)?
    Per segment dx = x_A - x_B and dy = y_A - y_B; "up"/"down" need |dx| > eps_x, |dy| > eps_y.
    Returns (summary, segments):
      summary : per language (+ all) the share of segments in each direction pattern, the rank
                correlation of dx and dy, and mean dy on the segments where x clearly prefers A.
      segments: one row per segment with source, reference, both hypotheses, scores, deltas and
                simple features (length ratio, tone-mark density, number flags), sorted so the
                strongest disagreements (x prefers A, y prefers B) come first -> read the top rows.
    """
    import pandas as pd
    B = {(d["lang"], d["row_id"]): d for d in details_b}
    rows = []
    for a in details_a:
        if a["lang"] not in langs:
            continue
        b = B[(a["lang"], a["row_id"])]
        rows.append({"lang": a["lang"], "row_id": a["row_id"], "source": a["source"],
                     "reference": a["reference"], "hyp_a": a["hypothesis"], "hyp_b": b["hypothesis"],
                     f"{x}_a": a[x], f"{x}_b": b[x], "dx": a[x] - b[x],
                     f"{y}_a": a[y], f"{y}_b": b[y], "dy": a[y] - b[y],
                     "identical": norm(a["hypothesis"]) == norm(b["hypothesis"]),
                     "len_ratio_a": round(len(a["hypothesis"]) / max(len(a["reference"]), 1), 2),
                     "len_ratio_b": round(len(b["hypothesis"]) / max(len(b["reference"]), 1), 2),
                     "marks_a": tone_marks(a["hypothesis"]), "marks_b": tone_marks(b["hypothesis"]),
                     "marks_ref": tone_marks(a["reference"]),
                     "numbers_kept_a": a.get("numbers_kept"), "numbers_kept_b": b.get("numbers_kept")})
    seg = pd.DataFrame(rows)
    up_x, down_x = seg.dx > eps_x, seg.dx < -eps_x
    up_y, down_y = seg.dy > eps_y, seg.dy < -eps_y
    seg["pattern"] = "unclear"
    for name, mask in {"both_prefer_A": up_x & up_y, "both_prefer_B": down_x & down_y,
                       f"{x}_A_{y}_B": up_x & down_y, f"{x}_B_{y}_A": down_x & up_y}.items():
        seg.loc[mask, "pattern"] = name
    seg.loc[seg.identical, "pattern"] = "identical"
    # strongest disagreement first: high rank on dx and low rank on dy (within language)
    seg["disagreement"] = (seg.groupby("lang").dx.rank(pct=True) - seg.groupby("lang").dy.rank(pct=True)).round(3)
    seg = seg.sort_values("disagreement", ascending=False).reset_index(drop=True)

    def summarise(g):
        share = (g.pattern.value_counts(normalize=True) * 100).round(1)
        clear_x = g[g.dx > eps_x]
        return pd.Series({"n": len(g), **{f"{p}_%": share.get(p, 0.0) for p in
                          ["identical", "both_prefer_A", "both_prefer_B", f"{x}_A_{y}_B", f"{x}_B_{y}_A", "unclear"]},
                          "rank_corr_dx_dy": round(g.dx.rank().corr(g.dy.rank()), 3),
                          "mean_dx": round(g.dx.mean(), 2), "mean_dy": round(g.dy.mean(), 4),
                          f"mean_dy_when_{x}_prefers_A": round(clear_x.dy.mean(), 4)})
    summary = pd.DataFrame({lang: summarise(g) for lang, g in seg.groupby("lang")}).T
    summary.loc["all"] = summarise(seg)
    return summary, seg


def metric_deltas(results, pairs, metrics=("chrfpp", "ssa_comet"), langs=None):
    """
    Side-by-side deltas across test sets: results = long DataFrame with columns dataset, system,
    lang and metric columns (evaluate_system frames concatenated, 'avg' rows included).
    Returns one row per (dataset, A, B, lang) with A - B for each metric.
    """
    import pandas as pd
    rows = []
    for (ds, lang), g in results.groupby(["dataset", "lang"], sort=False):
        if langs is not None and lang not in langs:
            continue
        by = g.set_index("system")
        for a, b in pairs:
            if a in by.index and b in by.index:
                rows.append({"dataset": ds, "A": a, "B": b, "lang": lang} |
                            {f"d_{m}": round(by.loc[a, m] - by.loc[b, m], 4 if "comet" in m else 2) for m in metrics})
    return pd.DataFrame(rows)


def scores_by_group(details, group_of, metrics=("ssa_comet",), langs=LANGS):
    """
    Breakdown of one system by a row attribute (e.g. TICO-19 source_type): corpus chrF++ over the
    group's sentences, mean of each per-segment metric, and n. details = evaluate_system details rows;
    group_of = {row_id: label}. Returns a long DataFrame (lang, group, n, chrfpp, metrics...).
    """
    import pandas as pd
    m = sacrebleu.metrics.CHRF(word_order=2)
    df = pd.DataFrame([d for d in details if d["lang"] in langs])
    df["group"] = df.row_id.map(group_of)
    rows = []
    for (lang, grp), g in df.groupby(["lang", "group"]):
        rows.append({"lang": lang, "group": grp, "n": len(g),
                     "chrfpp": round(m.corpus_score([norm(h) for h in g.hypothesis],
                                                    [[norm(r) for r in g.reference]]).score, 2)}
                    | {k: round(g[k].mean(), 4) for k in metrics if k in g})
    return pd.DataFrame(rows)


def grep_metrics_file(path, patterns):
    """Lines of a (possibly zipped) published metrics file that contain every pattern, e.g.
    ["eng_Latn-amh_Ethi", "devtest"] -> [(member, line)]. For checking published NLLB numbers."""
    import zipfile
    def lines_of(name, raw):
        for line in raw.decode("utf-8", errors="replace").splitlines():
            if all(p in line for p in patterns):
                yield name, line.strip()
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            return [x for name in z.namelist() if not name.endswith("/") for x in lines_of(name, z.read(name))]
    with open(path, "rb") as f:
        return list(lines_of(os.path.basename(path), f.read()))


# ----------------------------------------------------------------------------- dev curve
def dev_scores(dev_outputs, dev_records):
    """
    chrF++ on the dev subset for one checkpoint, overall and per language (same score as the
    checkpoint selection: corpus chrF++ against the dev records' reference completions).
    dev_records: records from data/val.jsonl (or the subset), matched to outputs by id.
    """
    # norm() (NFC + whitespace) on both sides, as in the test evaluation: bare NLLB writes Yoruba in
    # decomposed Unicode, which without NFC lowered its dev chrF++ (47.16 vs 47.75 on full validation);
    # outputs already in NFC (all fine-tuned checkpoints, M1) score exactly as before.
    ref = {r["id"]: norm(r["completion"][0]["content"]) for r in dev_records}
    o = [x for x in dev_outputs if x["id"] in ref]
    m = sacrebleu.metrics.CHRF(word_order=2)
    res = {"all": round(m.corpus_score([norm(x["hypothesis"]) for x in o], [[ref[x["id"]] for x in o]]).score, 2)}
    for lang in sorted({_target(x) for x in o}):
        ol = [x for x in o if _target(x) == lang]
        res[lang] = round(m.corpus_score([norm(x["hypothesis"]) for x in ol], [[ref[x["id"]] for x in ol]]).score, 2)
    res["n"] = len(o)
    return res


def dev_curve(dev_paths, dev_records, steps=None):
    """
    dev_paths: {name: path to dev outputs}, e.g. {"zero_shot": ..., "checkpoint-800": ...}.
    Step = number in 'checkpoint-<step>', 0 for zero-shot (steps={name: step} overrides).
    Returns a DataFrame indexed by step with chrF++ overall and per language.
    """
    import pandas as pd
    rows = [{"name": name, "step": _step_of(name, steps)} | dev_scores(load_outputs(path), dev_records)
            for name, path in dev_paths.items()]
    return pd.DataFrame(rows).sort_values("step", na_position="last").set_index("step")


def _step_of(name, steps=None):
    """Step = number in 'checkpoint-<step>', 0 for zero-shot; steps={name: step} overrides."""
    if (steps or {}).get(name) is not None:
        return steps[name]
    mt = re.search(r"checkpoint-(\d+)", name)
    return int(mt.group(1)) if mt else (0 if "zero" in name else None)


def dev_comet_curve(dev_paths, units_ds, models=None, cache_path=None, steps=None, ids=None, **kw):
    """
    SSA-COMET (+QE) of each checkpoint's dev outputs, overall (mean over all dev segments) and per
    language: one row per (metric, step), next to dev_curve's chrF++.
    units_ds: the raw split the dev outputs come from (row_id -> en / lang), i.e.
              load_dataset(AFRIDOC_DATASET, "health", split="validation", revision=AFRIDOC_REVISION).
    All checkpoints are scored in ONE COMET call per metric (model loading dominates run time).
    Cache (cache_path): per metric, keyed on the model and every (name, id, hypothesis).
    ids: average only over these output ids (e.g. M1's 300-sentence dev subset). Scores are still
         computed and cached for ALL outputs, so a subset call after a full call reuses the cache.
    """
    import pandas as pd
    models = models or {"ssa_comet": SSA_COMET_REF, "ssa_comet_qe": SSA_COMET_QE}
    flat = [(name, x) for name, p in dev_paths.items()
            for x in sorted(load_outputs(p), key=lambda x: (_target(x), x["row_id"]))]
    srcs = [units_ds[x["row_id"]]["en"] for _, x in flat]
    refs = [units_ds[x["row_id"]][_target(x)] for _, x in flat]
    hyps = [x["hypothesis"] for _, x in flat]
    cache = {}
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            cache = json.load(f)
    rows = []
    for k, m in models.items():
        key = _fingerprint({"model": m, "outputs": [(name, x["id"], x["hypothesis"]) for name, x in flat]})
        if cache.get(k, {}).get("key") != key:
            cache[k] = {"key": key, "segments": comet_scores(
                srcs, hyps, None if k.endswith("_qe") else refs, model_name=m, **kw)["segments"]}
            if cache_path:
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(cache, f)
        df = pd.DataFrame({"name": [n for n, _ in flat], "lang": [_target(x) for _, x in flat],
                           "id": [x["id"] for _, x in flat], "score": cache[k]["segments"]})
        if ids is not None:
            df = df[df["id"].isin(set(ids))]
        for name, g in df.groupby("name", sort=False):
            rows.append({"metric": k, "step": _step_of(name, steps), "name": name, "all": round(g.score.mean(), 4)}
                        | {lang: round(v, 4) for lang, v in g.groupby("lang").score.mean().items()} | {"n": len(g)})
    return pd.DataFrame(rows).sort_values(["metric", "step"]).set_index(["metric", "step"])


M2_SELECTION_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "m2_selection.json")


def load_m2_selection_rule(path=M2_SELECTION_FILE):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def tico_dev_scores(outputs, units_ds, split, langs=("am", "ha", "sw", "zu"), exclude_rows=()):
    """
    Dev chrF++ on TICO-19 DEV, mirroring dev_scores: corpus chrF++ per language with norm() (NFC +
    whitespace) on hypotheses and references; 'avg' = macro average over langs (the M2 gate metric).
    units_ds = pdata.load_tico19(split="dev")[0]. split must be "dev": the TICO-19 test split is never
    used for selection (raises otherwise). exclude_rows: TICO-19 dev row_ids left out of the selection set
    (exact source overlap with TICO-19 test, AFRIDOC train or FLORES devtest; see m2_selection.json).
    """
    if split != "dev":
        raise ValueError("TICO-19 test must never be used for selection: tico_dev_scores needs split='dev'")
    m = sacrebleu.metrics.CHRF(word_order=2)
    U = units_ds.to_list() if hasattr(units_ds, "to_list") else list(units_ds)
    res = {}
    for lang in langs:
        excl = set(exclude_rows)
        o = sorted([x for x in outputs if _target(x) == lang and x["row_id"] not in excl], key=lambda x: x["row_id"])
        if not o:
            raise ValueError(f"no {lang} outputs")
        res[lang] = round(m.corpus_score([norm(x["hypothesis"]) for x in o],
                                         [[norm(U[x["row_id"]][lang]) for x in o]]).score, 2)
    res["avg"] = round(sum(res[l] for l in langs) / len(langs), 2)
    res["n"] = sum(1 for x in outputs if _target(x) in langs and x["row_id"] not in set(exclude_rows))
    res["excluded_rows"] = len(set(exclude_rows))
    return res


def select_m2_checkpoint(checkpoints, draft_gate_score, rule=None):
    """
    M2 checkpoint selection (rule in M1/m2_selection.json, fixed before any M2 training).
    checkpoints: [{"name", "gate" (TICO-19 dev chrF++ avg), "chrfpp" (AFRIDOC validation),
                   "ssa_comet" (AFRIDOC validation)}]; draft_gate_score: the edited NLLB-ft draft's gate score.
    Returns (chosen name, flagged, table): flagged=True when no checkpoint passed the gate (fallback).
    """
    import pandas as pd
    rule = rule or load_m2_selection_rule()
    tol = rule["primary"]["comet_tol"]
    t = pd.DataFrame(checkpoints).set_index("name")
    t["passes_gate"] = t["gate"] >= draft_gate_score
    t["gate_minus_draft"] = (t["gate"] - draft_gate_score).round(2)
    ok = t[t.passes_gate]
    t["eligible"] = False
    if len(ok):
        best = ok["ssa_comet"].max()
        elig = ok[ok["ssa_comet"] >= best - tol - 1e-12]
        t.loc[elig.index, "eligible"] = True
        chosen = elig.sort_values(["chrfpp", "ssa_comet"], ascending=False, kind="stable").index[0]
        flagged = False
    else:
        chosen = t.sort_values(["gate", "chrfpp"], ascending=False, kind="stable").index[0]
        flagged = True
    t["chosen"] = t.index == chosen
    # the checkpoint the AFRIDOC criterion alone would pick (no TICO gate) - reported, never picked silently
    best_all = t["ssa_comet"].max()
    afr = t[t["ssa_comet"] >= best_all - tol - 1e-12].sort_values(["chrfpp", "ssa_comet"], ascending=False, kind="stable").index[0]
    t["afridoc_only_choice"] = t.index == afr
    if afr != chosen:
        print(f"[selection] AFRIDOC-only winner {afr} is NOT chosen: TICO-19 dev gate "
              f"{'failed' if not t.loc[afr, 'passes_gate'] else 'passed'} (gate {t.loc[afr, 'gate']} vs draft {draft_gate_score})")
    return chosen, flagged, t.reset_index()


def generation_flags(dev_paths, steps=None, langs=LANGS):
    """
    Per checkpoint (row = step) and language: number of outputs that hit max_new_tokens and
    number that are degenerate loops (is_degenerate). Same limits as every other system (MAX_NEW).
    """
    import pandas as pd
    rows = []
    for name, p in dev_paths.items():
        o = load_outputs(p)
        r = {"name": name, "step": _step_of(name, steps), "n": len(o)}
        for lang in langs:
            ol = [x for x in o if _target(x) == lang]
            r[f"{lang}_hit_limit"] = sum(bool(x.get("hit_limit")) for x in ol)
            r[f"{lang}_degenerate"] = sum(is_degenerate(x["hypothesis"]) for x in ol)
        r["hit_limit"] = sum(r[f"{l}_hit_limit"] for l in langs)
        r["degenerate"] = sum(r[f"{l}_degenerate"] for l in langs)
        rows.append(r)
    return pd.DataFrame(rows).sort_values("step").set_index("step")


def select_checkpoint(chrf_curve, comet_curve, tol=0.005, metric="ssa_comet", exclude_steps=(0,)):
    """
    Checkpoint selection on dev (never test): among the checkpoints whose dev SSA-COMET (reference,
    `metric`) is within `tol` of the best checkpoint's, take the one with the highest dev chrF++.
    chrf_curve = dev_curve(...), comet_curve = dev_comet_curve(...) on the SAME outputs.
    exclude_steps: not candidates (0 = the bare / zero-shot model; still shown in the table).
    Returns (chosen step, table with chrF++, COMET, gap to the best COMET, eligible, chosen).
    """
    c = comet_curve.xs(metric, level="metric")
    t = chrf_curve[["name", "all"]].rename(columns={"all": "chrfpp"}).join(
        c["all"].rename(metric), how="inner")
    assert len(t) == len(chrf_curve) == len(c), "chrF++ and COMET curves cover different checkpoints"
    cand = t[~t.index.isin(exclude_steps)]
    best = cand[metric].max()
    t[f"{metric}_gap"] = (t[metric] - best).round(4)
    t["eligible"] = ~t.index.isin(exclude_steps) & (t[metric] >= best - tol - 1e-12)
    chosen = t[t.eligible]["chrfpp"].idxmax()
    t["chosen"] = t.index == chosen
    return chosen, t


def plot_dev_curve(curve, path=None, langs=LANGS, ylabel="dev chrF++"):
    """Line plot of a dev metric over training steps (overall bold, languages thin).
    For COMET pass comet_curve.xs("ssa_comet", level="metric") and ylabel="dev SSA-COMET"."""
    import matplotlib.pyplot as plt
    c = curve[curve.index.notna()]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for lang in langs:
        if lang in c:
            ax.plot(c.index, c[lang], marker=".", linewidth=1, label=lang)
    ax.plot(c.index, c["all"], marker="o", linewidth=2.5, color="black", label="all")
    ax.set_xlabel("training step (0 = zero-shot)"); ax.set_ylabel(ylabel)
    ax.legend(ncol=3, fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    return fig


# ----------------------------------------------------------------------------- system combination (M2 pre-checks)
# Plausible target/source character-length ratios for one sentence: 0.5th-99.5th percentile of
# reference/source ratios in the AFRIDOC-MT health TRAIN split (length_ratio_bounds);
# ~1% of test references fall outside, as intended.
LENGTH_RATIO_BOUNDS = {"am": (0.38, 1.40), "ha": (0.60, 2.22), "sw": (0.69, 1.64),
                       "yo": (0.58, 1.77), "zu": (0.77, 1.94)}
GATE_CHECKS = ("empty", "degenerate", "numbers_missing", "numbers_added", "units_missing",
               "bad_length", "wrong_lang")


def length_ratio_bounds(train_ds, langs=LANGS, q=(0.5, 99.5)):
    """Percentile bounds of len(reference) / len(source) per language, from a TRAIN split."""
    import numpy as np
    out = {}
    for lang in langs:
        r = [len(norm(t)) / max(len(norm(s)), 1) for s, t in zip(train_ds["en"], train_ds[lang]) if s and t]
        lo, hi = np.percentile(r, q)
        out[lang] = (round(float(lo), 2), round(float(hi), 2))
    return out


def safety_checks(src, hyp, lang, glotlid=None, checks=GATE_CHECKS, bounds=LENGTH_RATIO_BOUNDS):
    """
    Reference-free checks a safety gate can run on one translation. Returns the list of failed
    check names (empty list = passes). 'wrong_lang' only runs when a GlotLID model is given.
    Note: GlotLID labels some correct Swahili/Zulu as swc/xho/nde (see wrong_lang_ref_%).
    """
    failed = []
    h = norm(hyp)
    if "empty" in checks and not h:
        return ["empty"]
    if "degenerate" in checks and is_degenerate(h):
        failed.append("degenerate")
    if "numbers_missing" in checks and numbers_kept(src, h) is False:
        failed.append("numbers_missing")
    if "numbers_added" in checks and numbers_added(src, h):
        failed.append("numbers_added")
    if "units_missing" in checks and unit_pairs_kept(src, h, lang) is False:
        failed.append("units_missing")
    if "bad_length" in checks and lang in bounds:
        lo, hi = bounds[lang]
        if not lo <= len(h) / max(len(norm(src)), 1) <= hi:
            failed.append("bad_length")
    if "wrong_lang" in checks and glotlid is not None:
        label, _ = glotlid_predict(glotlid, h)
        if label not in GLOTLID_OK[lang]:
            failed.append("wrong_lang")
    return failed


def _by_key(outputs):
    return {(_target(o), o["row_id"]): o for o in outputs}


def gate_select(primary, fallback, units_ds, glotlid=None, checks=GATE_CHECKS):
    """
    Simulated rule-only gate (no references): keep the primary translation if it passes all
    checks; else use the fallback if IT passes all checks; else keep the primary and flag the
    segment for human review. Returns (combined outputs, decisions DataFrame).
    Each combined output gets 'gate' (keep / fallback / flag), 'failed' and 'source_system'.
    """
    import pandas as pd
    fb = _by_key(fallback)
    out, rows = [], []
    for o in primary:
        key = (_target(o), o["row_id"])
        src = units_ds[o["row_id"]]["en"]
        fp = safety_checks(src, o["hypothesis"], key[0], glotlid, checks)
        if not fp:
            pick, decision, ff = o, "keep", []
        else:
            ff = safety_checks(src, fb[key]["hypothesis"], key[0], glotlid, checks)
            pick, decision = (fb[key], "fallback") if not ff else (o, "flag")
        out.append(dict(pick, gate=decision, failed=fp,
                        source_system="fallback" if decision == "fallback" else "primary"))
        rows.append({"lang": key[0], "row_id": key[1], "gate": decision,
                     "failed_primary": ",".join(fp), "failed_fallback": ",".join(ff)})
    return out, pd.DataFrame(rows)


def gate_summary(decisions):
    """% of segments kept / sent to fallback / flagged per language, and which checks fired."""
    import pandas as pd
    share = pd.crosstab(decisions["lang"], decisions["gate"], normalize="index").mul(100).round(2)
    fired = (decisions[decisions.failed_primary != ""].assign(check=lambda d: d.failed_primary.str.split(","))
             .explode("check").groupby(["lang", "check"]).size().unstack(fill_value=0))
    return share, fired


def oracle_select(systems, units_ds):
    """
    UPPER BOUND, ANALYSIS ONLY - uses the test references, never use for selection/tuning:
    for every segment pick the system output with the highest sentence chrF++.
    systems: {name: outputs}. Returns combined outputs with 'source_system'.
    """
    m = sacrebleu.metrics.CHRF(word_order=2)
    names = list(systems)
    by = {n: _by_key(o) for n, o in systems.items()}
    out = []
    for key in by[names[0]]:
        ref = norm(units_ds[key[1]][key[0]])
        best = max(names, key=lambda n: m.sentence_score(norm(by[n][key]["hypothesis"]), [ref]).score)
        out.append(dict(by[best][key], source_system=best))
    return out


# ----------------------------------------------------------------------------- M2 drafts
def first_batches(source_ds, row_ids_by_lang, n_batches, batch_size=32):
    """
    {lang: row ids of the first n_batches[lang] batches} in generate_nllb's order (rows sorted by
    source length, longest first, stable). Regenerating exactly these rows reproduces the original
    batches (same padding), so bf16 outputs must be identical -> reproducibility checks.
    row_ids_by_lang: {lang: rows the original run translated} (None = all rows); n_batches: {lang: k}.
    """
    en = list(source_ds["en"])
    out = {}
    for lang, k in n_batches.items():
        ids = range(len(en)) if row_ids_by_lang is None or row_ids_by_lang.get(lang) is None \
            else sorted(set(row_ids_by_lang[lang]))
        rows = sorted(ids, key=lambda i: len(en[i]), reverse=True)
        out[lang] = rows[:k * batch_size]
    return out


def diff_outputs(new, ref):
    """Rows of `new` whose hypothesis differs from the same id in `ref` (DataFrame; empty = identical)."""
    import pandas as pd
    r = {o["id"]: o["hypothesis"] for o in ref}
    missing = [o["id"] for o in new if o["id"] not in r]
    assert not missing, f"{len(missing)} ids not in the reference outputs, e.g. {missing[:3]}"
    return pd.DataFrame([{"id": o["id"], "new": o["hypothesis"], "ref": r[o["id"]]}
                         for o in new if o["hypothesis"] != r[o["id"]]])


DRAFT_CHECKS = tuple(c for c in GATE_CHECKS if c != "wrong_lang")     # rule checks without LID


def draft_records(outputs, pairs, split, draft_system, positions, draft_model, draft_model_fold=None,
                  folds=None, shared=None, dataset="afridoc"):
    """
    Draft records for the post-editor (one per sentence x target language x draft system):
    id ({dataset}-{split}-sent-{row_id}-en-{lang}), dataset, row_id, doc_id, position_in_doc, split, fold, trg,
    source, draft, reference, draft_system,
    draft_model, draft_model_fold, hit_limit, degenerate, checks_failed (rule checks, no LID),
    quantities_missing, chrfpp (sentence chrF++), identical, shared_across_folds.
    outputs  : generate_nllb outputs (row_id = index in the raw split)
    pairs    : prepare_health_data.load_nllb_pairs(split) -> cleaned source/reference (the training text)
    positions: prepare_health_data.doc_positions(split); folds: document_folds() (train only)
    draft_model_fold: fold the DRAFTING model was trained on ("A"/"B"), None for bare / NLLB-full.
    """
    m = sacrebleu.metrics.CHRF(word_order=2)
    out_by = {(_target(o), o["row_id"]): o for o in outputs}
    recs = []
    for lang, ds in pairs.items():
        for row, src, ref in zip(ds["row_id"], ds["en"], ds[lang]):
            o = out_by.get((lang, row))
            if o is None:
                continue
            d, h = o["hypothesis"], norm(o["hypothesis"])
            doc, pos = positions[row]
            recs.append({"id": f"{dataset}-{split}-sent-{row}-en-{lang}", "dataset": dataset, "row_id": row,
                         "doc_id": doc, "position_in_doc": pos,
                         "split": split, "fold": folds["row_fold"][row] if folds else None, "trg": lang,
                         "source": src, "draft": d, "reference": ref, "draft_system": draft_system,
                         "draft_model": draft_model, "draft_model_fold": draft_model_fold,
                         "hit_limit": bool(o.get("hit_limit")), "degenerate": is_degenerate(d),
                         "checks_failed": safety_checks(src, d, lang, checks=DRAFT_CHECKS),
                         "quantities_missing": numbers_kept(src, h, "quantity") is False,
                         "chrfpp": round(m.sentence_score(h, [norm(ref)]).score, 2),
                         "identical": h == norm(ref),
                         "shared_across_folds": (row in shared) if shared is not None else None})
    return recs


def check_crossfit(crossfit, bare, folds, pairs):
    """
    Asserts for the training drafts: every (lang, row) of the cleaned training pairs has exactly one
    ft_crossfit draft and one bare draft; every ft_crossfit draft comes from the model trained on the
    OTHER fold (so no sentence was drafted by a model that trained on it).
    """
    want = {(l, r) for l, ds in pairs.items() for r in ds["row_id"]}
    for name, recs in (("ft_crossfit", crossfit), ("bare", bare)):
        keys = [(x["trg"], x["row_id"]) for x in recs]
        assert len(keys) == len(set(keys)), f"{name}: duplicate drafts"
        assert set(keys) == want, f"{name}: {len(want - set(keys))} missing, {len(set(keys) - want)} unexpected"
    bad = [x["id"] for x in crossfit
           if x["fold"] != folds["row_fold"][x["row_id"]] or x["draft_model_fold"] not in ("A", "B")
           or x["draft_model_fold"] == x["fold"]]
    assert not bad, f"{len(bad)} cross-fit drafts from a model trained on their own fold, e.g. {bad[:3]}"
    print(f"cross-fit OK: {len(crossfit)} ft_crossfit + {len(bare)} bare drafts, every row drafted by the other fold's model")


def add_comet(records, units_ds, cache_path=None, dataset=None, model=SSA_COMET_REF, **kw):
    """Adds per-record 'ssa_comet' (reference-based) via comet_for_system (one call per language,
    cached). units_ds = the raw split (row_id -> en / lang), as for every other COMET score."""
    outs = [{"id": r["id"], "row_id": r["row_id"], "trg": r["trg"], "hypothesis": r["draft"]} for r in records]
    langs = sorted({r["trg"] for r in records})
    res = comet_for_system(outs, units_ds, langs=langs, models={"ssa_comet": model},
                           cache_path=cache_path, dataset=dataset, **kw)
    for lang in langs:
        rows = sorted([r for r in records if r["trg"] == lang], key=lambda r: r["row_id"])
        for r, s in zip(rows, res[lang]["ssa_comet"]["segments"]):
            r["ssa_comet"] = round(float(s), 4)
    return records


def edit_metrics(drafts, outputs, langs=LANGS, dataset=None, rewrite_below=50.0):
    """
    How much a post-editor changed its drafts, per language (+ 'all'), from (draft, output) pairs matched on
    (target language, row_id): unchanged_% (identical after norm()), TER of the output against the draft
    (mean / median; 0 = unchanged), chrF++ of the output against the draft (mean / median; 100 = unchanged),
    large_rewrite_% (output-vs-draft chrF++ < rewrite_below). drafts/outputs: lists with trg/lang,
    row_id and hypothesis (or draft) - generation outputs and draft records both work.
    """
    import numpy as np
    import pandas as pd
    text = lambda r: r.get("hypothesis", r.get("draft"))
    D = {(_target(d), d["row_id"]): text(d) for d in drafts}
    chrf, ter = sacrebleu.metrics.CHRF(word_order=2), sacrebleu.metrics.TER()
    seg = []
    for o in outputs:
        k = (_target(o), o["row_id"])
        if k not in D or k[0] not in langs:
            continue
        d, h = norm(D[k]), norm(text(o))
        seg.append({"lang": k[0], "unchanged": d == h,
                    "ter": 0.0 if d == h else ter.sentence_score(h, [d]).score,
                    "chrf": 100.0 if d == h else chrf.sentence_score(h, [d]).score})
    df = pd.DataFrame(seg)
    rows = []
    for lang in [l for l in langs if l in set(df.lang)] + ["all"]:
        x = df if lang == "all" else df[df.lang == lang]
        rows.append({"dataset": dataset, "lang": lang, "n": len(x), "unchanged_%": round(100 * x.unchanged.mean(), 2),
                     "ter_mean": round(x.ter.mean(), 2), "ter_median": round(float(np.median(x.ter)), 2),
                     "chrfpp_vs_draft_mean": round(x.chrf.mean(), 2), "chrfpp_vs_draft_median": round(float(np.median(x.chrf)), 2),
                     "large_rewrite_%": round(100 * (x.chrf < rewrite_below).mean(), 2)})
    return pd.DataFrame(rows)


def draft_reference_closeness(records, threshold=80.0, langs=LANGS):
    """
    Training-pair diagnostic: share of (draft, reference) pairs where the draft already matches the reference
    closely (sentence chrF++ >= threshold; the record's 'chrfpp' field), and identical, per split / draft
    system / language (+ 'all'). These are pairs where the editor should learn to leave the draft alone.
    """
    import pandas as pd
    df = pd.DataFrame(records)
    rows = []
    for (split, system), g in df.groupby(["split", "draft_system"]):
        for lang in [l for l in langs if l in set(g.trg)] + ["all"]:
            x = g if lang == "all" else g[g.trg == lang]
            rows.append({"split": split, "draft_system": system, "lang": lang, "n": len(x),
                         f"draft_ref_chrfpp_ge_{int(threshold)}_%": round(100 * (x.chrfpp >= threshold).mean(), 2),
                         "identical_%": round(100 * x.identical.mean(), 2),
                         "draft_ref_chrfpp_median": round(float(x.chrfpp.median()), 2)})
    return pd.DataFrame(rows)


def draft_number_audit(records_by_file, cls="quantity", langs=LANGS):
    """
    Number audit of draft sets (report; train / AFRIDOC-validation / TICO-dev drafts may inform Step 4 data and
    gate design, test-set drafts are report-only): per file and language preserved_%, wrong_value_%,
    missing_%, truncated_% of source quantities in the drafts, and the same for the references (baseline).
    """
    import pandas as pd
    rows = []
    for name, recs in records_by_file.items():
        for lang in [l for l in langs if any(r["trg"] == l for r in recs)] + ["all"]:
            x = [r for r in recs if lang == "all" or r["trg"] == lang]
            st, ref = Counter(), Counter()
            for r in x:
                st.update(a["status"] for a in align_numbers(r["source"], r["draft"], r["trg"], r["hit_limit"])[0] if a["cls"] == cls)
                ref.update(a["status"] for a in align_numbers(r["source"], r["reference"], r["trg"])[0] if a["cls"] == cls)
            n, nr = max(sum(st.values()), 1), max(sum(ref.values()), 1)
            pc = lambda c, k, d: round(100 * sum(c[s] for s in k) / d, 2)
            rows.append({"file": name, "lang": lang, "numbers": sum(st.values()),
                         "preserved_%": pc(st, PRESERVED_STATUSES, n), "wrong_value_%": pc(st, ("wrong_value",), n),
                         "missing_%": pc(st, ("missing",), n), "truncated_%": pc(st, ("truncated",), n),
                         "ref_preserved_%": pc(ref, PRESERVED_STATUSES, nr), "ref_wrong_value_%": pc(ref, ("wrong_value",), nr),
                         "ref_missing_%": pc(ref, ("missing",), nr)})
    return pd.DataFrame(rows)


def identical_output_rate(new, ref, langs=LANGS):
    """Share of outputs identical (exact string) between two generation runs of the same model and settings,
    per language (+ all) - e.g. A100 vs L4 GPU non-determinism, for the appendix. Outputs are matched on
    (target language, row_id), so id naming differences between runs do not matter; n = matched pairs."""
    import pandas as pd
    key = lambda o: (_target(o), o["row_id"])
    R = {key(o): o["hypothesis"] for o in ref}
    present = {_target(o) for o in new}
    rows = []
    for lang in [l for l in langs if l in present] + ["all"]:
        x = [o for o in new if (lang == "all" or _target(o) == lang) and key(o) in R]
        same = sum(o["hypothesis"] == R[key(o)] for o in x)
        rows.append({"lang": lang, "n": len(x), "identical": same, "identical_%": round(100 * same / max(len(x), 1), 2)})
    if rows[-1]["n"] == 0:
        raise ValueError("no outputs matched between the two runs (check the files are the same set and split)")
    return pd.DataFrame(rows)


def draft_file_summary(records_by_file, langs=LANGS):
    """Per draft file and language: n, hit_limit_%, degenerate_%, any_check_failed_% (aggregates only)."""
    import pandas as pd
    rows = []
    for name, recs in records_by_file.items():
        for lang in [l for l in langs if any(r["trg"] == l for r in recs)] + ["all"]:
            x = [r for r in recs if lang == "all" or r["trg"] == lang]
            n = max(len(x), 1)
            rows.append({"file": name, "lang": lang, "n": len(x),
                         "hit_limit_%": round(100 * sum(r["hit_limit"] for r in x) / n, 2),
                         "degenerate_%": round(100 * sum(r["degenerate"] for r in x) / n, 2),
                         "any_check_failed_%": round(100 * sum(bool(r["checks_failed"]) for r in x) / n, 2)})
    return pd.DataFrame(rows)


def draft_report(records, langs=LANGS):
    """
    The editor's workload per (split, draft_system, language) + 'all': corpus chrF++, mean SSA-COMET,
    % identical / chrF++ >= 90 (drafts to leave alone), hit_limit, degenerate, each rule check and
    quantities missing; the same rule checks on the REFERENCES (`*_ref_%`) as a baseline.
    """
    import pandas as pd
    m = sacrebleu.metrics.CHRF(word_order=2)
    df = pd.DataFrame(records)
    pct = lambda s: round(100 * float(s.mean()), 2)
    ref_failed, ref_qty = {}, {}                      # once per reference (same id = same reference)
    for r in records:
        if r["id"] not in ref_failed:
            ref_failed[r["id"]] = safety_checks(r["source"], r["reference"], r["trg"], checks=DRAFT_CHECKS)
            ref_qty[r["id"]] = numbers_kept(r["source"], norm(r["reference"]), "quantity") is False
    df["ref_failed"], df["ref_quantities_missing"] = df.id.map(ref_failed), df.id.map(ref_qty)
    rows = []
    for (split, system), g in df.groupby(["split", "draft_system"]):
        for lang in [l for l in langs if l in set(g.trg)] + ["all"]:
            x = g if lang == "all" else g[g.trg == lang]
            row = {"split": split, "draft_system": system, "lang": lang, "n": len(x),
                   "chrfpp": round(m.corpus_score([norm(h) for h in x.draft], [[norm(r) for r in x.reference]]).score, 2),
                   "ssa_comet": round(x.ssa_comet.mean(), 4) if "ssa_comet" in x else None,
                   "identical_%": pct(x.identical), "chrfpp_ge_90_%": pct(x.chrfpp >= 90),
                   "hit_limit_%": pct(x.hit_limit), "degenerate_%": pct(x.degenerate),
                   "quantities_missing_%": pct(x.quantities_missing),
                   "quantities_missing_ref_%": pct(x.ref_quantities_missing),
                   "any_check_failed_%": pct(x.checks_failed.map(bool)),
                   "any_check_failed_ref_%": pct(x.ref_failed.map(bool))}
            for c in DRAFT_CHECKS:
                row[f"{c}_%"] = pct(x.checks_failed.map(lambda f: c in f))
                row[f"{c}_ref_%"] = pct(x.ref_failed.map(lambda f: c in f))
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- M2 evaluation report
M2_REPORT_SYSTEMS = ["zs_2b", "m1_mix", "nllb600_zs", "nllb600_ft", "m2_on_bare", "m2_on_ft", "m2_gated"]
M2_DRAFT_OF = {"m2_on_bare": "nllb600_zs", "m2_on_ft": "nllb600_ft", "m2_gated": "nllb600_ft"}
M2_PAIRS = ([(m, b) for m in M2_DRAFT_OF for b in ("zs_2b", "m1_mix")] + [(m, d) for m, d in M2_DRAFT_OF.items()])
CONTEXT_PAIRS = [("m1_mix", "zs_2b"), ("nllb600_ft", "zs_2b"), ("nllb600_ft", "nllb600_zs")]
REPORT_L4 = ("am", "ha", "sw", "zu")       # languages every test set has (TICO-19 has no Yoruba)


def _md_table(df, floatfmt=None):
    """Markdown table; floats with floatfmt, or by default 4 decimals in COMET columns and 2 elsewhere."""
    cols = list(df.columns)
    def fmt(v, c):
        if v is None or (isinstance(v, float) and v != v):
            return ""
        if isinstance(v, float):
            return (floatfmt or ("{:.4f}" if "comet" in str(c).lower() else "{:.2f}")).format(v)
        return str(v)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v, c) for v, c in zip(row, cols)) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def m2_report(sets, out_dir, comet=False, comet_cache=None, n=1000, seed=42, gate_checks=DRAFT_CHECKS):
    """
    One call -> the M2 evaluation tables for every test set in `sets` (pdata.m2_report_sets()):
      m2_report_scores.csv  - per dataset x system x language (+ avg, avg4 = am/ha/sw/zu): chrF++, SSA-COMET,
                              degenerate_%, hit_limit_%, number audit of source quantities (qty_exact_% old style,
                              qty_preserved_%, qty_wrong_value_%, qty_missing_%), status (ok/MISSING)
      m2_report_deltas.csv  - M2 vs zero-shot, vs M1, vs its own draft (+ context pairs), chrF++ and SSA-COMET,
                              two-sided paired bootstrap resampling documents/articles, Holm over languages;
                              avg4 rows from a separate run over am/ha/sw/zu
      m2_report_edits.csv   - S4 edit metrics of each M2 system against its draft, and the gate's fallback share
      m2_report.md          - summary; TICO-19 chrF++ (avg4) is the headline general-health number.
    Systems whose outputs do not exist are reported as MISSING. comet=True scores SSA-COMET (reference;
    needs the COMET env / GPU; comet_cache(dataset, system) -> cache path reuses earlier scores); with
    comet=False the COMET columns stay empty. The M2 gate = gate_select(m2_on_ft, its NLLB-ft draft).
    """
    import pandas as pd
    os.makedirs(out_dir, exist_ok=True)
    scores, deltas, edits = [], [], []
    m = sacrebleu.metrics.CHRF(word_order=2)
    for ds, S in sets.items():
        units, langs, groups = S["units"], list(S["langs"]), list(S["groups"])
        U = units.to_list() if hasattr(units, "to_list") else list(units)
        outs = {s: load_outputs(p) for s, p in S["outputs"].items() if p and os.path.exists(p)}
        gate_share = {}
        if "m2_on_ft" in outs and "nllb600_ft" in outs:
            outs["m2_gated"], dec = gate_select(outs["m2_on_ft"], outs["nllb600_ft"], units, checks=gate_checks)
            gate_share = (dec.assign(fb=dec.gate == "fallback").groupby("lang").fb.mean() * 100).round(2).to_dict()
            gate_share["all"] = round(100 * float((dec.gate == "fallback").mean()), 2)
        seg = {}
        if comet:
            for s, o in outs.items():
                res = comet_for_system(o, units, langs=langs, models={"ssa_comet": SSA_COMET_REF},
                                       cache_path=comet_cache(ds, s) if comet_cache else None, dataset=S.get("comet_dataset"))
                seg[s] = {l: res[l]["ssa_comet"]["segments"] for l in res}
        nums, years = None, None
        if outs:        # full number audit (quantities): exact_% kept beside preserved / wrong_value / missing
            det = [r for s_, o in outs.items() for r in number_audit_details(o, units, langs, ds, s_)[0]]
            nums = number_summary(det, [{"dataset": ds, "system": r["system"], "lang": r["lang"], "added_not_in_ref": 0}
                                        for r in det])
            years = nums[nums.cls == "year"]
            nums = nums[nums.cls == "quantity"]
        for s in M2_REPORT_SYSTEMS:
            if s not in outs:
                scores += [{"dataset": ds, "system": s, "lang": l, "status": "MISSING"} for l in langs + ["avg", "avg4"]]
                continue
            per = []
            for l in langs:
                o = sorted([x for x in outs[s] if _target(x) == l], key=lambda x: x["row_id"])
                r = {"dataset": ds, "system": s, "lang": l, "status": "ok", "n": len(o),
                     "chrfpp": round(m.corpus_score([norm(x["hypothesis"]) for x in o], [[norm(U[x["row_id"]][l]) for x in o]]).score, 2),
                     "ssa_comet": round(sum(seg[s][l]) / len(seg[s][l]), 4) if s in seg else None,
                     "degenerate_%": round(100 * sum(is_degenerate(x["hypothesis"]) for x in o) / max(len(o), 1), 2),
                     "hit_limit_%": round(100 * sum(bool(x.get("hit_limit")) for x in o) / max(len(o), 1), 2)}
                if nums is not None:
                    nr = nums[(nums.system == s) & (nums.lang == l)]
                    r |= {f"qty_{k}_%": (nr[f"{k}_%"].iloc[0] if len(nr) else None)
                          for k in ("exact", "preserved", "wrong_value", "missing")}
                    yr = years[(years.system == s) & (years.lang == l)]
                    r |= {f"year_{k}_%": (yr[f"{k}_%"].iloc[0] if len(yr) else None)
                          for k in ("calendar_error", "calendar_converted_unmarked")}
                if s == "m2_gated":
                    r["gate_fallback_%"] = gate_share.get(l)
                per.append(r)
            df = pd.DataFrame(per)
            num = [c for c in df.columns if c not in ("dataset", "system", "lang", "status", "n")]
            for name, sub in (("avg", df), ("avg4", df[df.lang.isin(REPORT_L4)])):
                if len(sub):
                    per.append({"dataset": ds, "system": s, "lang": name, "status": "ok", "n": int(sub.n.sum())}
                               | {c: (round(sub[c].mean(), 4 if c == "ssa_comet" else 2) if sub[c].notna().any() else None) for c in num})
            if s == "m2_gated":
                per[-2]["gate_fallback_%"] = gate_share.get("all")
            scores += per
        # significance: two-sided, resampling documents/articles, Holm over languages; avg4 = separate run
        for pairs, kind in ((M2_PAIRS, "M2"), (CONTEXT_PAIRS, "context")):
            for a, b in pairs:
                if a not in outs or b not in outs:
                    deltas += [{"dataset": ds, "kind": kind, "A": a, "B": b, "metric": mt, "lang": "all", "status": "MISSING"}
                               for mt in ("chrfpp", "ssa_comet")]
                    continue
                for mt in ("chrfpp", "ssa_comet"):
                    if mt == "ssa_comet" and not (a in seg and b in seg):
                        deltas.append({"dataset": ds, "kind": kind, "A": a, "B": b, "metric": mt, "lang": "all",
                                       "status": "not computed (comet=False)"})
                        continue
                    if mt == "chrfpp":
                        syst = {a: outs[a], b: outs[b]}
                    else:
                        syst = {x: [{"lang": l, "row_id": o["row_id"], "ssa_comet": v} for l in seg[x]
                                    for o, v in zip(sorted([o for o in outs[x] if _target(o) == l], key=lambda o: o["row_id"]), seg[x][l])]
                                for x in (a, b)}
                    for lang_set, tag in ((langs, None), ([l for l in langs if l in REPORT_L4], "avg4")):
                        t = significance_table(syst, [(a, b)], units, None, langs=tuple(lang_set), n=n, seed=seed,
                                               metric=mt, groups=groups)
                        if tag:
                            t = t[t.lang == "avg"].assign(lang="avg4")
                        t.columns = [c.replace(f"_{mt}", "_score") if c in (f"A_{mt}", f"B_{mt}") else c for c in t.columns]
                        deltas += t.assign(dataset=ds, kind=kind, metric=mt, status="ok").to_dict("records")
        for s, d in M2_DRAFT_OF.items():
            if s in outs and d in outs:
                e = edit_metrics(outs[d], outs[s], langs=langs, dataset=ds).assign(system=s, draft=d, status="ok")
                e["gate_fallback_%"] = e.lang.map(gate_share) if s == "m2_gated" else None
                edits += e.to_dict("records")
            else:
                edits.append({"dataset": ds, "system": s, "draft": d, "lang": "all", "status": "MISSING"})
    scores, deltas, edits = pd.DataFrame(scores), pd.DataFrame(deltas), pd.DataFrame(edits)
    scores.to_csv(os.path.join(out_dir, "m2_report_scores.csv"), index=False)
    deltas.to_csv(os.path.join(out_dir, "m2_report_deltas.csv"), index=False)
    edits.to_csv(os.path.join(out_dir, "m2_report_edits.csv"), index=False)

    # markdown summary
    md = ["# M2 evaluation report", "",
          "Two-sided paired bootstrap (resampling documents/articles), Holm over languages; avg4 = am/ha/sw/zu "
          "(the languages all three test sets share). SSA-COMET reference-based (McGill-NLP/ssa-comet-mtl). "
          "MISSING = outputs not produced yet.", ""]
    head = scores[(scores.dataset == "tico19") & (scores.lang == "avg4")][["system", "status", "chrfpp", "ssa_comet"]] \
        if "tico19" in sets else None
    if head is not None:
        md += ["## Headline: TICO-19 test chrF++ (avg4, independent health references)", "", _md_table(head), ""]
    for ds in sets:
        sub = scores[(scores.dataset == ds) & scores.lang.isin(["avg4", "avg"])]
        cols = [c for c in ["system", "lang", "status", "chrfpp", "ssa_comet", "degenerate_%", "qty_exact_%",
                            "qty_preserved_%", "qty_wrong_value_%", "qty_missing_%", "gate_fallback_%"] if c in sub.columns]
        md += [f"## {ds}: scores", "", _md_table(sub[cols]), ""]
        d = deltas[(deltas.dataset == ds) & (deltas.lang.isin(["avg4", "all"]))]
        dcols = [c for c in ["kind", "A", "B", "metric", "lang", "status", "delta", "ci95_low", "ci95_high", "p_two_sided"] if c in d.columns]
        md += [f"## {ds}: deltas (avg4)", "", _md_table(d[dcols], "{:.4f}"), ""]
    if len(edits):
        e = edits[edits.lang == "all"]
        ecols = [c for c in ["dataset", "system", "draft", "status", "unchanged_%", "ter_median", "chrfpp_vs_draft_median",
                             "large_rewrite_%", "gate_fallback_%"] if c in e.columns]
        md += ["## Edits against the draft", "", _md_table(e[ecols]), ""]
    with open(os.path.join(out_dir, "m2_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    return {"scores": scores, "deltas": deltas, "edits": edits}


# ----------------------------------------------------------------------------- external baselines (collaborator)
# Third-party outputs on the AFRIDOC-MT health test (am, sw): kept on Drive only until the collaborator agrees.
EXTERNAL_PROMPT_INFO = {"prompt_name": "WMT24++", "prompt_text": None, "decoding": None, "reasoning_settings": None,
                        "model_versions": None, "dates": None, "refusal_handling": None, "post_processing": None,
                        "status": "requested from the collaborator (2026-12-02)"}
NUMBER_ERROR_TAGS = ("NUMBER_CHANGED", "NUMBER_MERGE", "NUMBER_SWAP", "MAGNITUDE_ERROR", "UNIT_SWAP", "NUMBER_FORMAT",
                     "NUMBER_INVENTED", "CALENDAR_CONFUSION", "DOSE_ERROR")
NUMBER_ERROR_TYPES = ("quantity or unit", "time or date")
_ZW_CTRL = re.compile(r"[​‌‍⁠﻿\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _clean_cmp(t):
    """Comparison form: our data cleaning (zero-width / control chars removed) + norm()."""
    return norm(_ZW_CTRL.sub("", str(t or "")))


def _sys_key(name):
    return re.sub(r"[^0-9a-z]+", "", str(name).lower())


def ext_system_name(name):
    """'gemini-2.5-pro' / 'Gemini 2.5 Pro' -> 'ext_gemini_2_5_pro'."""
    return "ext_" + re.sub(r"[^0-9a-z]+", "_", str(name).lower()).strip("_")


def _find_col(cols, *keys, exclude=()):
    for c in cols:
        n = str(c).strip().lower()
        if any(k(n) if callable(k) else k == n for k in keys) and c not in exclude:
            return c
    return None


def load_external_outputs(xlsx_path, units_ds, docs_ds, langs=("am", "sw"), systems=None, out_dir=None):
    """
    Collaborator's output workbook (sheets '{lang}_{system}', 1,982 rows: id t00000.., doc d0.., English source,
    reference, output) -> our output records per system ('ext_<system>'), matched by language and position.
      - asserts the English source equals ours after norm() (raises, listing the rows);
      - reports rows whose doc id differs from our document mapping (ours is verified against the AFRIDOC
        document texts and is the one d-chrF and the bootstrap use; theirs is metadata only);
      - reports every row where their reference differs from our cleaned reference (we score against OURS);
      - line breaks inside an output -> space; empty outputs stay empty and are flagged (empty_output);
      - hit_limit = None (unknown).
    Returns ({system: outputs}, report {"ref_mismatches", "doc_mismatches", "empty_outputs", "sheets"}).
    out_dir: writes <out_dir>/<system>_sent.jsonl (Drive only: third-party outputs + AFRIDOC text).
    """
    import pandas as pd
    U = units_ds.to_list() if hasattr(units_ds, "to_list") else list(units_ds)
    doc_of = map_rows_to_docs([u["en"] for u in U], docs_ds["en"])
    xl = pd.ExcelFile(xlsx_path)
    res, ref_mm, empties, src_mm, doc_mm, sheets = {}, [], [], [], [], []
    for sheet in xl.sheet_names:
        m = re.match(r"^\s*(am|ha|sw|yo|zu)_(.+?)\s*$", sheet, re.IGNORECASE)
        if not m or m.group(1).lower() not in langs or (systems and m.group(2) not in systems):
            continue
        lang, system = m.group(1).lower(), m.group(2)
        key = ext_system_name(system)
        df = xl.parse(sheet, dtype=str, keep_default_na=False)
        cols = list(df.columns)
        c_id = _find_col(cols, "id")
        c_doc = _find_col(cols, lambda n: n.startswith("doc"))
        c_src = _find_col(cols, lambda n: "source" in n or "english" in n or n in ("en", "src"))
        c_ref = _find_col(cols, lambda n: "ref" in n)
        c_out = _find_col(cols, lambda n: any(k in n for k in ("output", "translation", "hypothesis", "mt")), exclude=(c_src, c_ref))
        if None in (c_id, c_doc, c_src, c_ref, c_out):
            raise ValueError(f"{sheet}: could not identify columns in {cols}")
        if len(df) != len(U):
            raise ValueError(f"{sheet}: {len(df)} rows, expected {len(U)}")
        outs = res.setdefault(key, [])
        for i, r in enumerate(df.to_dict("records")):
            row = int(re.sub(r"\D", "", r[c_id]))
            if row != i:
                raise ValueError(f"{sheet}: row {i} has id {r[c_id]}")
            if _clean_cmp(r[c_src]) != _clean_cmp(U[row]["en"]):
                src_mm.append({"sheet": sheet, "row_id": row, "theirs": r[c_src], "ours": U[row]["en"]})
            if int(re.sub(r"\D", "", r[c_doc]) or -1) != doc_of[row]:
                doc_mm.append({"sheet": sheet, "row_id": row, "theirs": r[c_doc], "ours": doc_of[row]})
            if _clean_cmp(r[c_ref]) != _clean_cmp(U[row][lang]):
                ref_mm.append({"sheet": sheet, "lang": lang, "row_id": row, "theirs": r[c_ref], "ours": U[row][lang]})
            hyp = re.sub(r"[\r\n  ]+", " ", str(r[c_out]))
            empty = hyp.strip() == ""
            if empty:
                empties.append({"system": key, "lang": lang, "row_id": row, "source": U[row]["en"]})
            outs.append({"id": f"sent-{row}-en-{lang}", "row_id": row, "trg": lang, "level": "sent", "hypothesis": hyp,
                         "n_gen_tokens": None, "hit_limit": None, "empty_output": empty, "system": key})
        sheets.append({"sheet": sheet, "lang": lang, "system": key, "rows": len(df),
                       "columns": {"id": c_id, "doc": c_doc, "source": c_src, "reference": c_ref, "output": c_out}})
    if not sheets:
        raise ValueError(f"no '<lang>_<system>' sheets for {langs} in {xl.sheet_names}")
    if src_mm:
        raise ValueError(f"{len(src_mm)} source mismatches, e.g. {src_mm[:3]}")
    doc_df = pd.DataFrame(doc_mm, columns=["sheet", "row_id", "theirs", "ours"])
    n_sheets = doc_df.groupby("row_id").sheet.nunique().to_dict() if len(doc_df) else {}
    doc_df = doc_df.drop_duplicates("row_id").drop(columns="sheet").assign(
        n_sheets=lambda d: d.row_id.map(n_sheets), source=lambda d: d.row_id.map(lambda r: U[r]["en"])).reset_index(drop=True)
    ref_df = pd.DataFrame(ref_mm, columns=["sheet", "lang", "row_id", "theirs", "ours"])
    # one row per (lang, row_id): the reference differences are the same in every system's sheet
    ref_df = ref_df.drop_duplicates(["lang", "row_id"]).drop(columns="sheet").reset_index(drop=True)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        for key, outs in res.items():
            save_outputs(outs, os.path.join(out_dir, f"{key}_sent.jsonl"))
    return res, {"ref_mismatches": ref_df, "doc_mismatches": doc_df, "empty_outputs": pd.DataFrame(empties), "sheets": sheets}


def holm_within(table, by=("lang", "metric"), p_col="p_two_sided", out_col="p_holm_within", skip_lang="avg"):
    """Holm correction across the rows of each group (e.g. M1 vs each of 8 systems within language x metric)."""
    t = table.copy()
    t[out_col] = None
    for _, g in t[t.lang != skip_lang].groupby(list(by)):
        for i, v in _holm(g[p_col].to_dict()).items():
            t.loc[i, out_col] = v
    return t


def sentence_means(details, ids=None, cols=("ssa_comet", "chrfpp")):
    """Means of SENTENCE scores per language (as in the collaborator's SystemMetrics), optionally on a subset
    of row_ids per language ({lang: ids}). Our tables keep corpus-level chrF++."""
    import pandas as pd
    df = pd.DataFrame(details)
    if ids is not None:
        df = df[df.apply(lambda r: r["row_id"] in ids.get(r["lang"], ()), axis=1)]
    return df.groupby("lang")[[c for c in cols if c in df]].mean().round(4).assign(n=df.groupby("lang").size())


FAILURE_TYPES = ("empty", "degenerate", "wrong_lang") + ERROR_STATUSES + UNCLEAR_STATUSES + ("number_added",)


def failure_cases(details, number_rows, number_segs):
    """
    Which sentences each system failed on, one row per (system, lang, row_id, failure):
      - output-level: empty, degenerate (decoding loop), wrong_lang (GlotLID label not the target language);
      - per source number: calendar_error / truncated / wrong_value / missing / calendar_converted_unmarked
        (detail = 'source surface -> output surface');
      - number_added: a number in the output that is in neither the source nor the reference.
    details: {system: per-segment details (evaluate_system details_path)}; number_rows / number_segs: from
    number_audit_details (any mix of systems). Adds n_systems_failing (how many systems fail that sentence the
    same way: high = a hard sentence or a reference problem) and the segment's chrF++ / SSA-COMET.
    Returns (cases with source/output/reference text -> Drive only, counts per system x lang x failure -> no text).
    """
    import pandas as pd
    D = {(s, d["lang"], d["row_id"]): d for s, rows in details.items() for d in rows}
    seg_text = {(g["system"], g["lang"], g["row_id"]): g for g in number_segs}
    cases = []
    for (s, lang, r), d in D.items():
        for f in ("empty", "degenerate"):
            if d.get(f):
                cases.append({"system": s, "lang": lang, "row_id": r, "failure": f, "detail": ""})
        lid = d.get("lid")
        if lid is not None and lid not in GLOTLID_OK[lang] and not d.get("empty"):
            cases.append({"system": s, "lang": lang, "row_id": r, "failure": "wrong_lang",
                          "detail": f"{lid} ({d.get('lid_prob')})"})
    for x in number_rows:
        if x["status"] in ERROR_STATUSES + UNCLEAR_STATUSES:
            cases.append({"system": x["system"], "lang": x["lang"], "row_id": x["row_id"], "failure": x["status"],
                          "detail": f"{x['src_surface']} -> {x['out_surface'] or '(none)'}"})
    for g in number_segs:
        if g["added_not_in_ref"]:
            cases.append({"system": g["system"], "lang": g["lang"], "row_id": g["row_id"], "failure": "number_added",
                          "detail": g["added_not_in_ref_values"]})
    cols = ["system", "lang", "row_id", "failure", "detail"]
    df = pd.DataFrame(cases, columns=cols)
    if df.empty:
        return df, df
    n_sys = df.drop_duplicates(["system", "lang", "row_id", "failure"]).groupby(["lang", "row_id", "failure"]).system.nunique()
    df["n_systems_failing"] = [n_sys[(l, r, f)] for l, r, f in zip(df.lang, df.row_id, df.failure)]
    def text(s, l, r, k):
        d, g = D.get((s, l, r)), seg_text.get((s, l, r))
        return (d or {}).get({"output": "hypothesis"}.get(k, k)) if d else (g or {}).get(k)
    for k in ("source", "output", "reference"):
        df[k] = [text(s, l, r, k) for s, l, r in zip(df.system, df.lang, df.row_id)]
    for k in ("chrfpp", "ssa_comet"):
        df[k] = [D.get((s, l, r), {}).get(k) for s, l, r in zip(df.system, df.lang, df.row_id)]
    order = {f: i for i, f in enumerate(FAILURE_TYPES)}
    df = df.sort_values(["lang", "system", "failure", "row_id"], key=lambda c: c.map(order) if c.name == "failure" else c)
    counts = df.drop_duplicates(["system", "lang", "row_id", "failure"]).pivot_table(
        index=["system", "lang"], columns="failure", values="row_id", aggfunc="count", fill_value=0)
    counts = counts[[f for f in FAILURE_TYPES if f in counts.columns]].reset_index()
    counts.columns.name = None
    return df.reset_index(drop=True), counts


def crosscheck_number_annotations(sheet_df, details, segs, lang, error_statuses=ERROR_STATUSES):
    """
    Our number audit vs the collaborator's (LLM) error annotations on the same outputs, per segment:
    ours positive = a source number with an error status (wrong_value / missing / calendar_error / truncated) or an
    added number not in the reference; theirs positive = error type 'Quantity or unit' / 'Time or date' or a
    number tag (NUMBER_ERROR_TAGS). Returns (summary with precision/recall, confusion table, disagreements).
    The annotations come from one LLM annotator: a cross-check, not ground truth.
    """
    import pandas as pd
    cols = list(sheet_df.columns)
    c_id = _find_col(cols, "id")
    c_sys = _find_col(cols, lambda n: "system" in n or "model" in n)
    c_types = _find_col(cols, lambda n: "error type" in n)
    c_tags = _find_col(cols, lambda n: "tag" in n)
    if None in (c_id, c_sys, c_types, c_tags):
        raise ValueError(f"annotation sheet: could not identify id/system/error types/tags in {cols}")
    D = {}
    for r in details:
        if r["lang"] == lang and r["cls"] in ("quantity", "year", "identifier"):
            D.setdefault((_sys_key(r["system"]), r["row_id"]), []).append(r["status"])
    A = {(_sys_key(s["system"]), s["row_id"]): s for s in segs if s["lang"] == lang}
    rows, conf = [], Counter()
    for r in sheet_df.to_dict("records"):
        k2 = (_sys_key(ext_system_name(r[c_sys])), int(re.sub(r"\D", "", str(r[c_id]))))     # 'GPT 6 Sol' -> ext_gpt_6_sol
        st = D.get(k2, [])
        seg = A.get(k2)
        ours_cats = sorted({s for s in st if s in error_statuses} | ({"added"} if seg and seg["added_not_in_ref"] else set()))
        types = str(r[c_types]).lower()
        tags = sorted({t for t in NUMBER_ERROR_TAGS if t in str(r[c_tags]).upper()})
        theirs = bool(tags) or any(t in types for t in NUMBER_ERROR_TYPES)
        for a in (ours_cats or ["none"]):
            for b in (tags or (["type_only"] if theirs else ["none"])):
                conf[a, b] += 1
        rows.append({"system": r[c_sys], "row_id": k2[1], "lang": lang, "ours": bool(ours_cats), "theirs": theirs,
                     "ours_statuses": ",".join(ours_cats), "their_tags": ",".join(tags), "their_types": r[c_types],
                     "found_in_audit": k2 in D or k2 in A})
    df = pd.DataFrame(rows)
    tp = int((df.ours & df.theirs).sum())
    summary = pd.DataFrame([{"lang": lang, "n": len(df), "audit_positive": int(df.ours.sum()), "sheet_positive": int(df.theirs.sum()),
                             "both": tp, "precision_vs_sheet": round(tp / max(int(df.ours.sum()), 1), 3),
                             "recall_vs_sheet": round(tp / max(int(df.theirs.sum()), 1), 3),
                             "not_found_in_audit": int((~df.found_in_audit).sum())}])
    confusion = pd.Series(conf).rename_axis(["audit", "sheet"]).unstack(fill_value=0)
    return summary, confusion, df[df.ours != df.theirs].reset_index(drop=True)


def export_for_annotation(template_df, system_outputs, units_ds, ids, lang, comet_segments=None, doc_of=None):
    """
    Our systems' outputs for the annotated ids in the collaborator's AllOutputs layout (same columns, same order):
    id / doc / source / reference / output / system filled, a clearly identical metric (SSA-COMET) filled when
    given, every annotation and other metric column left empty. system_outputs = {display name: outputs};
    comet_segments = {display name: {row_id: score}}. For Drive only.
    """
    import pandas as pd
    U = units_ds.to_list() if hasattr(units_ds, "to_list") else list(units_ds)
    cols = list(template_df.columns)
    c = {"id": _find_col(cols, "id"), "doc": _find_col(cols, lambda n: n.startswith("doc")),
         "src": _find_col(cols, lambda n: "source" in n or "english" in n),
         "ref": _find_col(cols, lambda n: "ref" in n and "error" not in n),
         "sys": _find_col(cols, lambda n: "system" in n or "model" in n)}
    c["out"] = _find_col(cols, lambda n: any(k in n for k in ("output", "translation", "hypothesis")), exclude=(c["src"], c["ref"]))
    c_comet = _find_col(cols, lambda n: "ssa" in n and "comet" in n and "qe" not in n)
    doc_of = dict(enumerate(doc_of or []))
    rows = []
    for name, outs in system_outputs.items():
        O = {o["row_id"]: o["hypothesis"] for o in outs if _target(o) == lang}
        for i in ids:
            r = {k: "" for k in cols}
            r[c["id"]] = f"t{i:05d}"
            if c["doc"]:
                r[c["doc"]] = f"d{doc_of[i]}" if i in doc_of else ""
            r[c["src"]], r[c["ref"]], r[c["out"]] = U[i]["en"], U[i][lang], O.get(i, "")
            if c["sys"]:
                r[c["sys"]] = name
            if c_comet and comet_segments and name in comet_segments:
                r[c_comet] = comet_segments[name].get(i, "")
            rows.append(r)
    return pd.DataFrame(rows, columns=cols)


# ----------------------------------------------------------------------------- M2 Step 3: editor-base screening
# Decided before running (2026-12-11): bits per character (bpc) of the numbered reference given the editor prompt;
# pooled within (dataset, language), macro-averaged over languages within a dataset, then the mean of AFRIDOC
# validation and TICO-19 dev. A model whose draft lowers bpc by < 10% (relative) is FLAGGED (not excluded).
STEP3_GAP_FLAG = 0.10
STEP3_TIE_BPC = 0.02
STEP3_MAX_STEP4_UNITS = 30
A100_UNITS_PER_HOUR = 8.8


def editor_nll_probe(model, tokenizer, examples, model_name, out_path=None, save_every=25):
    """
    Teacher-forced loss of the numbered reference given the editor prompt (prepare_health_data.editor_prompt ->
    tokenize_editor, the Step 4 format). Batch size 1 (no padding), no generation; logits only for the target
    positions (logits_to_keep), log-softmax in float32. One row per example: nll_nats summed over the TARGET tokens
    (end-of-turn / EOS excluded, so all models score the same characters), chars = characters of the target text,
    bpc = nll / ln 2 / chars. Rows hold ids and numbers only (no text). Resumes from out_path.
    """
    import math, torch
    from prepare_health_data import tokenize_editor
    done = {(r["model"], r["id"], r["with_draft"]) for r in load_outputs(out_path)} if out_path else set()
    model.eval()
    rows, buf = [], []
    for ex in examples:
        if (model_name, ex["id"], ex["with_draft"]) in done:
            continue
        t = tokenize_editor(ex, tokenizer)
        n_p, n_t = t["n_prompt"], t["n_target"]
        ids = torch.tensor([t["input_ids"]], device=model.device)
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                           logits_to_keep=n_t + t["n_end"] + 1).logits[0, :n_t].float()
            gold = ids[0, n_p:n_p + n_t]
            nll = float(-torch.log_softmax(logits, -1).gather(1, gold[:, None]).sum())
        chars = len(ex["target"])
        row = {"model": model_name, "id": ex["id"], "dataset": ex["dataset"], "lang": ex["trg"],
               "with_draft": ex["with_draft"], "style": ex["style"], "n_sentences": ex["n_sentences"],
               "n_prompt": n_p, "n_target": n_t, "chars": chars, "nll_nats": round(nll, 4),
               "bpc": round(nll / math.log(2) / chars, 5), "roundtrip_ok": t["roundtrip_ok"]}
        rows.append(row); buf.append(row)
        if out_path and len(buf) >= save_every:
            save_outputs(buf, out_path, append=True); buf = []
    if out_path:
        if buf:
            save_outputs(buf, out_path, append=True)
        return [r for r in load_outputs(out_path) if r["model"] == model_name]
    return rows


def _pooled_bpc(df):
    import math
    return df["nll_nats"].sum() / math.log(2) / df["chars"].sum()


def probe_summary(rows, gap_flag=STEP3_GAP_FLAG):
    """
    (per_language, headline) tables from editor_nll_probe rows.
    per_language: model x dataset x lang: bpc with / without draft (pooled: summed NLL / ln 2 / summed characters),
      tokens per character, gap_rel = (without - with) / without, flag_ignores_draft = gap_rel < gap_flag.
    headline: per model, bpc per dataset (macro over that dataset's languages) and the mean of the datasets,
      with and without draft, gap_rel and the flag (a flag, never an exclusion).
    """
    import pandas as pd
    df = pd.DataFrame(rows)
    out = []
    for (m, ds, lang), g in df.groupby(["model", "dataset", "lang"]):
        w, wo = g[g.with_draft], g[~g.with_draft]
        r = {"model": m, "dataset": ds, "lang": lang, "chunks": len(w),
             "bpc_with_draft": round(_pooled_bpc(w), 4) if len(w) else None,
             "bpc_without_draft": round(_pooled_bpc(wo), 4) if len(wo) else None,
             "tok_per_char": round(w["n_target"].sum() / w["chars"].sum(), 3) if len(w) else None}
        if len(w) and len(wo):
            r["gap_rel"] = round((r["bpc_without_draft"] - r["bpc_with_draft"]) / r["bpc_without_draft"], 4)
            r["flag_ignores_draft"] = r["gap_rel"] < gap_flag
        out.append(r)
    per_lang = pd.DataFrame(out)
    head = []
    for m, g in per_lang.groupby("model"):
        r = {"model": m}
        for cond in ("with_draft", "without_draft"):
            by_ds = g.groupby("dataset")[f"bpc_{cond}"].mean()
            for ds, v in by_ds.items():
                r[f"bpc_{cond}_{ds}"] = round(v, 4)
            r[f"bpc_{cond}"] = round(by_ds.mean(), 4)
        r["gap_rel"] = round((r["bpc_without_draft"] - r["bpc_with_draft"]) / r["bpc_without_draft"], 4)
        r["flag_ignores_draft"] = r["gap_rel"] < gap_flag
        r["roundtrip_fail"] = int((~df[df.model == m]["roundtrip_ok"]).sum())
        head.append(r)
    return per_lang, pd.DataFrame(head).sort_values("bpc_with_draft").reset_index(drop=True)


def editor_dev_bpc(rows):
    """
    M2 Step 4 dev bits per character (with draft) per checkpoint, averaged as in Step 3 (rule m2-selection-v3):
    pooled within (dataset, language) -> macro over languages per dataset -> mean of the datasets.
    rows: editor_nll_probe rows (model = checkpoint name, e.g. 'step40'; with_draft rows only are used).
    Returns (per_language, headline sorted by bpc).
    """
    import pandas as pd
    df = pd.DataFrame(rows)
    df = df[df.with_draft]
    per = pd.DataFrame([{"model": m, "dataset": ds, "lang": lang, "chunks": len(g), "bpc": round(_pooled_bpc(g), 4)}
                        for (m, ds, lang), g in df.groupby(["model", "dataset", "lang"])])
    head = []
    for m, g in per.groupby("model"):
        by_ds = g.groupby("dataset")["bpc"].mean()
        head.append({"model": m, **{f"bpc_{ds}": round(v, 4) for ds, v in by_ds.items()}, "bpc": round(by_ds.mean(), 4),
                     "chunks": int(g.chunks.sum())})
    return per, pd.DataFrame(head).sort_values(["bpc", "model"]).reset_index(drop=True)


def shortlist_checkpoints(headline, final_name):
    """Rule m2-selection-v3: the lowest-bpc checkpoint, plus the final checkpoint if different (at most 2)."""
    best = headline.sort_values(["bpc", "model"], kind="stable").iloc[0]["model"]
    if final_name not in set(headline["model"]):
        raise ValueError(f"final checkpoint {final_name} has no dev bpc")
    return [best] + ([final_name] if final_name != best else [])


def probe_bootstrap(rows, a, b, with_draft=True, n=1000, seed=42):
    """
    Paired bootstrap of the headline bpc difference a - b (same chunks for both models): chunks are resampled within
    each (dataset, language) cell, bpc pooled per cell, macro over languages, mean over datasets.
    Returns delta, 95% CI and a two-sided p-value. Negative delta = a has lower (better) bpc.
    """
    import numpy as np
    import pandas as pd
    df = pd.DataFrame(rows)
    df = df[df.with_draft == with_draft]
    A = df[df.model == a].set_index("id")
    B = df[df.model == b].set_index("id")
    if set(A.index) != set(B.index):
        raise ValueError(f"{a} and {b} were probed on different chunks")
    rng = np.random.default_rng(seed)
    ln2 = np.log(2)
    per_ds = {}
    obs = {}
    for (ds, lang), g in A.groupby(["dataset", "lang"]):
        ids = g.index.to_numpy()
        na, nb, ch = A.loc[ids, "nll_nats"].to_numpy(), B.loc[ids, "nll_nats"].to_numpy(), A.loc[ids, "chars"].to_numpy()
        idx = rng.integers(0, len(ids), size=(n, len(ids)))
        cs = ch[idx].sum(1)
        diff = (na[idx].sum(1) - nb[idx].sum(1)) / ln2 / cs
        per_ds.setdefault(ds, []).append(diff)
        obs.setdefault(ds, []).append((na.sum() - nb.sum()) / ln2 / ch.sum())
    boot = np.mean([np.mean(v, axis=0) for v in per_ds.values()], axis=0)
    delta = float(np.mean([np.mean(v) for v in obs.values()]))
    p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    return {"a": a, "b": b, "with_draft": with_draft, "delta_bpc": round(delta, 4),
            "ci95_low": round(float(np.percentile(boot, 2.5)), 4), "ci95_high": round(float(np.percentile(boot, 97.5)), 4),
            "p_two_sided": round(float(min(p, 1.0)), 4), "n_boot": n}


def editor_generate_check(model, tokenizer, examples, max_new_tokens=None):
    """
    Template sanity check (not scored): greedy decoding of all examples in ONE left-padded batch from the same
    prompt ids as the probe/training (tokenize_editor). Returns (outputs, throughput) where outputs hold the text
    (Drive only: it contains model translations of AFRIDOC text) and throughput = generated tokens, seconds,
    seconds per generated token at this batch size (used only for rough cost projections).
    """
    import time, torch
    from prepare_health_data import tokenize_editor
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    stop = editor_stop_ids(tok)
    prompts = []
    for ex in examples:
        t = tokenize_editor(ex, tok)
        prompts.append(t["input_ids"][:t["n_prompt"]])
    width = max(map(len, prompts))
    ids = torch.tensor([[tok.pad_token_id] * (width - len(p)) + p for p in prompts], device=model.device)
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=model.device)
    mnt = max_new_tokens or max(max_new_tokens_for("chunk", ex["trg"]) for ex in examples)
    model.eval()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=mnt, do_sample=False,
                             eos_token_id=stop, pad_token_id=tok.pad_token_id)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    sec = time.time() - t0
    outs, total = [], 0
    for ex, g in zip(examples, gen[:, width:].tolist()):
        n = len(g)
        while n and g[n - 1] == tok.pad_token_id:
            n -= 1
        ended = any(t in stop for t in g[:n])
        total += n
        outs.append({"id": ex["id"], "trg": ex["trg"], "with_draft": ex["with_draft"],
                     "output": _clean_generation(tok.decode(g[:n], skip_special_tokens=True)),
                     "n_gen_tokens": n, "hit_limit": (not ended) and n >= mnt})
    return outs, {"batch": len(examples), "gen_tokens": total, "seconds": round(sec, 1),
                  "sec_per_gen_token": round(sec / max(total, 1), 5), "max_new_tokens": mnt}


def project_step4_cost(n_train_chunks, sec_per_step, eff_batch=64, epochs=1, overhead_h=0.25,
                       sel_target_tokens=None, sec_per_gen_token=None, comet_h_per_checkpoint=0.08,
                       units_per_hour=A100_UNITS_PER_HOUR, checkpoints=(1, 2, 3), gpu="A100"):
    """
    Projected Step 4 hours/units on `gpu` (the GPU the timings were measured on, charged at units_per_hour).
    training = optimizer steps x measured seconds/step + overhead (load, save,
    tokenise). Checkpoint selection (reported separately; NOT part of the <= 30-unit training rule): generating the
    selection sets (sel_target_tokens = expected target tokens) at the measured seconds per generated token, plus
    SSA-COMET (~0.08 h per checkpoint for ~8.8k sentences, from Step 2's timing).
    """
    import math
    import pandas as pd
    steps = math.ceil(n_train_chunks / eff_batch) * epochs
    train_h = steps * sec_per_step / 3600 + overhead_h
    rows = [{"item": f"training ({epochs} epoch, {steps} steps)", "gpu": gpu, "hours": round(train_h, 2),
             "units": round(train_h * units_per_hour, 1)}]
    if sel_target_tokens and sec_per_gen_token:
        per = sel_target_tokens * sec_per_gen_token / 3600 + comet_h_per_checkpoint
        for k in checkpoints:
            rows.append({"item": f"selection: {k} checkpoint(s), generation + SSA-COMET", "gpu": gpu,
                         "hours": round(k * per, 2), "units": round(k * per * units_per_hour, 1)})
    return pd.DataFrame(rows)


def project_step5_cost(n_sentences, tokens_per_sentence, sec_per_gen_token, l4_slowdown=(2.5, 5.0),
                       l4_rates=(2.0, 4.0), units_per_hour=A100_UNITS_PER_HOUR, gpu="A100"):
    """
    Projected Step 5 generation cost from sentence COUNTS only (no test text is read): n_sentences {(set, lang): n}
    x tokens_per_sentence {(set, lang): mean target tokens per sentence measured on the matching dev/validation
    chunks} x seconds per generated token measured on `gpu`. If measured on an A100, L4 hours are A100 hours x an
    assumed slowdown range (2.5x = compute ratio, 5x = memory-bandwidth ratio; not measured); if measured on the L4,
    the measured hours are used as they are. Either way, priced at each L4 rate.
    """
    import pandas as pd
    toks = sum(n * tokens_per_sentence[k] for k, n in n_sentences.items())
    h = toks * sec_per_gen_token / 3600
    rows = [{"gpu": f"{gpu} at {units_per_hour:g} units/h (measured)", "hours": round(h, 2),
             "units": round(h * units_per_hour, 1)}]
    if gpu == "L4":
        for rate in l4_rates:
            rows.append({"gpu": f"L4 at {rate:g} units/h (measured)", "hours": round(h, 2), "units": round(h * rate, 1)})
        return pd.DataFrame(rows), round(toks)
    a100_h = h
    for rate in l4_rates:
        lo, hi = a100_h * l4_slowdown[0], a100_h * l4_slowdown[1]
        rows.append({"gpu": f"L4 at {rate:g} units/h (assumed {l4_slowdown[0]:g}-{l4_slowdown[1]:g}x slower)",
                     "hours": f"{lo:.1f}-{hi:.1f}", "units": f"{lo * rate:.1f}-{hi * rate:.1f}"})
    return pd.DataFrame(rows), round(toks)


def choose_editor(headline, step4_units, candidates, text_params, tie=STEP3_TIE_BPC, max_units=STEP3_MAX_STEP4_UNITS,
                  translatepsy_derived=()):
    """
    Step 3 decision rule (fixed 2026-12-11): among `candidates` (reference models are not candidates) whose projected
    Step 4 training cost <= max_units, the lowest headline bpc with draft; candidates within `tie` bpc of it are
    ordered by (derived from TranslatePsy, language-model parameters) and the first wins. Draft-gap flags are
    reported, never used to exclude. Returns a dict with the choice and the trace.
    """
    h = headline.set_index("model")
    trace, ok = [], []
    for m in candidates:
        if step4_units[m] > max_units:
            trace.append(f"{m}: excluded, projected Step 4 training {step4_units[m]:.1f} units > {max_units}")
        else:
            ok.append(m)
    if not ok:
        return {"choice": None, "trace": trace + ["no candidate within the Step 4 budget"]}
    best = min(h.loc[ok, "bpc_with_draft"])
    near = [m for m in ok if h.loc[m, "bpc_with_draft"] - best <= tie]
    near.sort(key=lambda m: (m in translatepsy_derived, text_params[m]))
    for m in ok:
        trace.append(f"{m}: bpc with draft {h.loc[m, 'bpc_with_draft']:.4f}, gap {h.loc[m, 'gap_rel']:.1%}"
                     + (" (FLAG: draft lowers bpc by < 10%)" if h.loc[m, "flag_ignores_draft"] else "")
                     + f", Step 4 training {step4_units[m]:.1f} units, {text_params[m] / 1e9:.2f}B LM params")
    if len(near) > 1:
        trace.append(f"within {tie} bpc of the best: {near} -> non-TranslatePsy first, then smaller")
    return {"choice": near[0], "trace": trace,
            "flags": [m for m in ok if bool(h.loc[m, "flag_ignores_draft"])]}


# ----------------------------------------------------------------------------- weekly update tables
def weekly_update_tables(outputs_dir="outputs", out_path=None):
    """
    Markdown tables for the weekly update, built only from committed result files (aggregates; no text):
    Step 1 (fine-tuned NLLB-600M), the TICO-19 / FLORES-200 side track and the number audit.
    Significance markers: * = Holm-corrected two-sided p < 0.05 (per language) / p < 0.05 for averages.
    """
    import pandas as pd
    P = lambda *a: os.path.join(outputs_dir, *a)
    rd = lambda *a: pd.read_csv(P(*a), float_precision="round_trip")
    L, L4 = list(LANGS), list(REPORT_L4)
    NAMES = {"nllb600_zs": "NLLB-600M bare", "nllb600_ft": "NLLB-600M fine-tuned", "zs_2b": "TranslatePsy-2B zero-shot",
             "m1_mix": "M1 (TranslatePsy-2B + LoRA)", "reference": "reference"}
    star = lambda p: "*" if p is not None and p == p and p < 0.05 else ""
    md = ["# Weekly update: tables", ""]

    # 1. Step 1 headline
    res = rd("all_results.csv")
    sent = res[res.level == "sent"].set_index(["system", "lang"])
    rows = []
    for s in ["nllb600_zs", "nllb600_ft", "zs_2b", "m1_mix"]:
        rows.append({"system": NAMES[s]} | {l: sent.loc[(s, l), "d_chrf"] for l in L}
                    | {"avg": sent.loc[(s, "avg"), "d_chrf"], "SSA-COMET": round(sent.loc[(s, "avg"), "ssa_comet"], 4)})
    for label, v in AFRIDOC_PAPER_D_CHRF.items():
        avg = v["avg"] if v.get("avg") is not None else round(sum(v[l] for l in L) / 5, 2)
        rows.append({"system": label + " [paper]"} | {l: v[l] for l in L} | {"avg": avg, "SSA-COMET": None})
    md += ["## 1. Step 1: fine-tuned NLLB-600M on AFRIDOC-MT health test (d-chrF; SSA-COMET avg)", "",
           _md_table(pd.DataFrame(rows)), "",
           "Paper rows: AFRIDOC-MT (EMNLP 2025) Table 5 / Table 15; NLLB-SFT 1.3B was trained on 30 directions and 2 domains.", ""]

    # 2. Step 1 significance
    def sig_rows(sig, level=None):
        rows = []
        for (a, b, m), g in sig.groupby(["A", "B", "metric"], sort=False):
            avg = g[g.lang == "avg"].iloc[0]
            per = g[g.lang != "avg"]
            f = "{:+.4f}" if "comet" in m else "{:+.2f}"
            rows.append(({"level": level} if level else {}) | {
                "comparison": f"{NAMES[a]} − {NAMES[b]}", "metric": m, "Δ avg": f.format(avg.delta),
                "95% CI": f"[{f.format(avg.ci95_low)}, {f.format(avg.ci95_high)}]", "p (avg)": f"{avg.p_two_sided:.3f}",
                "languages sig. (Holm)": f"{int((per.p_holm < 0.05).sum())}/{len(per)}",
                "per language Δ": ", ".join(f"{r.lang} {r.delta:+g}{star(r.p_holm)}" for r in per.itertuples())})
        return rows
    md += ["## 2. Step 1 significance (two-sided paired bootstrap over the 61 documents, Holm over languages)", "",
           _md_table(pd.DataFrame(sig_rows(rd("significance_nllb600_ft.csv")))), ""]

    # 2b. M1 significance: d-chrF (sentences + 5-sentence chunks), SSA-COMET (+ QE, reported only); vs NLLB-ft from Step 1
    s1 = rd("significance.csv").assign(metric="d_chrf")
    rows = []
    for lvl in ("sent", "chunk"):
        rows += sig_rows(s1[s1.level == lvl], "sentence" if lvl == "sent" else "chunk (5 sentences)")
    sc = rd("significance_comet.csv")
    rows += sig_rows(sc[sc.metric == "ssa_comet"], "sentence") + sig_rows(sc[sc.metric == "ssa_comet_qe"], "sentence")
    nf = rd("significance_nllb600_ft.csv")
    rows += sig_rows(nf[(nf.A == "m1_mix") & (nf.B == "nllb600_ft")], "sentence")
    md += ["## 2b. M1 significance (same test: two-sided, 61 documents resampled, Holm over languages)", "",
           "SSA-COMET-QE is reported only (never used for decisions). * = Holm p < 0.05.", "",
           _md_table(pd.DataFrame(rows)), ""]

    # 3. checkpoint selection
    sel = rd("nllb600_ft_selection.csv")
    sel = sel[["epoch", "chrfpp", "ssa_comet", "hit_limit", "degenerate", "chrfpp_dev300", "chosen"]].rename(columns={
        "chrfpp": "dev chrF++ (4,884)", "ssa_comet": "dev SSA-COMET", "hit_limit": "hit limit", "chrfpp_dev300": "dev chrF++ (M1's 300 subset)"})
    md += ["## 3. Checkpoint selection (full AFRIDOC validation; epoch 0 = bare NLLB, not a candidate)", "", _md_table(sel), "",
           "Note: epoch 0 dev chrF++ is 47.75 with NFC normalisation (the table's 47.16 predates the dev_scores fix); fine-tuned checkpoints are unaffected.", ""]

    # 4. generalisation: avg4 per dataset
    ex = rd("extra_summary.csv")
    allr = pd.concat([sent.reset_index().assign(dataset="afridoc")[["dataset", "system", "lang", "chrfpp", "ssa_comet"]],
                      ex[["dataset", "system", "lang", "chrfpp", "ssa_comet"]]], ignore_index=True)
    a4 = allr[allr.lang.isin(L4)].groupby(["dataset", "system"])[["chrfpp", "ssa_comet"]].mean()
    rows = [{"system": NAMES[s]} | {f"{d} chrF++": round(a4.loc[(d, s), "chrfpp"], 2) for d in ("afridoc", "tico19", "flores200")}
            | {f"{d} SSA-COMET": round(a4.loc[(d, s), "ssa_comet"], 4) for d in ("afridoc", "tico19", "flores200")}
            for s in ["nllb600_zs", "nllb600_ft", "zs_2b", "m1_mix"]]
    md += ["## 4. Beyond AFRIDOC-MT: sentence chrF++ and SSA-COMET, average over am/ha/sw/zu", "",
           "AFRIDOC-MT test (health, its own references) · TICO-19 test (COVID/health, independent references) · FLORES-200 devtest (general domain).", "",
           _md_table(pd.DataFrame(rows)), ""]

    # 5. key deltas with significance (chrF++ avg4 from the M2 report dry run; COMET avg4 deltas)
    dl = rd("m2_report", "m2_report_deltas.csv")
    dl = dl[(dl.kind == "context") & (dl.lang == "avg4") & (dl.metric == "chrfpp")]
    xd = rd("extra_deltas.csv")
    rows = []
    for a, b in [("m1_mix", "zs_2b"), ("nllb600_ft", "zs_2b"), ("nllb600_ft", "nllb600_zs")]:
        r = {"comparison": f"{NAMES[a]} − {NAMES[b]}"}
        for d in ("afridoc", "tico19", "flores200"):
            x = dl[(dl.dataset == d) & (dl.A == a) & (dl.B == b)]
            r[f"{d} Δ chrF++"] = f"{x.delta.iloc[0]:+.2f}{star(x.p_two_sided.iloc[0])} [{x.ci95_low.iloc[0]:+.2f}, {x.ci95_high.iloc[0]:+.2f}]" if len(x) else ""
            c = xd[(xd.dataset == d) & (xd.A == a) & (xd.B == b) & (xd.lang == "avg4")]
            r[f"{d} Δ SSA-COMET"] = f"{c.d_ssa_comet.iloc[0]:+.4f}" if len(c) else ""
        rows.append(r)
    md += ["## 5. Does fine-tuning help beyond AFRIDOC? Deltas, average over am/ha/sw/zu", "",
           "chrF++: two-sided bootstrap resampling documents (AFRIDOC 61, TICO 19) / articles (FLORES 281); * p < 0.05; 95% CI. "
           "SSA-COMET deltas: see the per-language tests in extra_significance.csv / significance_nllb600_ft.csv.", "",
           _md_table(pd.DataFrame(rows)), ""]

    # 6. FLORES forgetting per language
    es = rd("extra_significance.csv")
    fl = es[(es.dataset == "flores200") & (es.lang != "avg")]
    rows = []
    for a, b in [("m1_mix", "zs_2b"), ("nllb600_ft", "nllb600_zs")]:
        for m in ("chrfpp", "ssa_comet"):
            g = fl[(fl.A == a) & (fl.B == b) & (fl.metric == m)].set_index("lang")
            rows.append({"comparison": f"{NAMES[a]} − {NAMES[b]}", "metric": m}
                        | {l: f"{g.loc[l, 'delta']:+g}{star(g.loc[l, 'p_holm'])}" for l in L if l in g.index})
    md += ["## 6. FLORES-200 (general domain): fine-tuned vs its own base, per language (Holm, articles resampled)", "",
           _md_table(pd.DataFrame(rows)), ""]

    # 7. TICO-19 by source type
    bt = rd("tico19", "by_source_type.csv")
    g = bt.groupby(["group", "system"])[["chrfpp", "ssa_comet"]].mean().unstack("system")
    rows = [{"TICO-19 source": grp, "n (per lang)": int(bt[bt.group == grp].n.iloc[0]),
             "M1 − zero-shot chrF++": round(g.loc[grp, ("chrfpp", "m1_mix")] - g.loc[grp, ("chrfpp", "zs_2b")], 2),
             "M1 − zero-shot SSA-COMET": round(g.loc[grp, ("ssa_comet", "m1_mix")] - g.loc[grp, ("ssa_comet", "zs_2b")], 4)}
            for grp in g.index]
    md += ["## 7. TICO-19 by source type (mean over am/ha/sw/zu)", "", _md_table(pd.DataFrame(rows)), ""]

    # 8-10. number audit
    if os.path.exists(P("number_audit", "number_summary.csv")):
        ns = rd("number_audit", "number_summary.csv")
        q = ns[(ns.cls == "quantity") & (ns.lang == "avg")]
        cols = ["old_quantities_kept_%", "exact_%", "preserved_%", "wrong_value_%", "missing_%", "truncated_%", "style_diff_%"]
        t = q[["dataset", "system", "n"] + cols].copy()
        t["system"] = t.system.map(lambda s: NAMES.get(s, s))
        md += ["## 8. Number audit: source quantities, average over languages", "",
               "old_quantities_kept_% = the previous digit-only metric (segments with every quantity as digits); exact_% = the same "
               "digit check per number; preserved_% adds format variants, Ethiopic numerals, number words, scale words and "
               "Ethiopian-calendar years; style_diff_% = preserved but in a different form from the reference. Lexicons unverified.", "",
               _md_table(t), ""]
        nsig = rd("number_audit", "number_significance.csv")
        nsig = nsig[nsig.lang == "avg"]
        rows = [{"dataset": r.dataset, "comparison": f"{NAMES[r.A]} − {NAMES[r.B]}", "metric": r.metric + "_%",
                 "A": r.A_rate, "B": r.B_rate, "Δ": f"{r.delta:+.2f}{star(r.p_two_sided)}", "95% CI": f"[{r.ci95_low:+.2f}, {r.ci95_high:+.2f}]"}
                for r in nsig.itertuples()]
        md += ["## 9. Number audit significance (quantities; documents/articles resampled; two-sided)", "", _md_table(pd.DataFrame(rows)), ""]
        y = ns[(ns.dataset == "flores200") & (ns.lang == "yo") & (ns.cls == "quantity")]
        cols = ["n", "old_quantities_kept_%"] + [f"{s}_%" for s in AUDIT_STATUSES]
        t = y[["system"] + cols].copy()
        t["system"] = t.system.map(lambda s: NAMES.get(s, s))
        md += ["## 10. FLORES-200 Yorùbá: where do the quantities go? (status shares, %)", "", _md_table(t), ""]

    # 11. tokenizer fertility
    tf = rd("tokenizer_fertility.csv").rename(columns={"Unnamed: 0": "lang"})
    md += ["## 11. Tokens per word on the same AFRIDOC training references", "", _md_table(tf), ""]
    text = "\n".join(md)
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
    return text


# ----------------------------------------------------------------------------- M2 Step 4 session B: editor generation
# Both engines get the SAME prompt token ids (tokenize_editor, as in training and the bpc probe), decode greedily and
# stop at the same token ids; the generated ids are decoded here with the HF tokenizer, so text handling is identical.
EDITOR_NUMBER_ERRORS = ("wrong_value", "calendar_error")      # number errors the gate compares (edit vs draft)
VLLM_ENV = "/content/vllm-env"


def editor_stop_ids(tok):
    """EOS plus the end-of-turn tokens the tokenizer has (<|im_end|>, <end_of_turn>)."""
    stop = {tok.eos_token_id}
    for s in ("<|im_end|>", "<end_of_turn>"):
        i = tok.convert_tokens_to_ids(s)
        if isinstance(i, int) and i != tok.unk_token_id:
            stop.add(i)
    return sorted(x for x in stop if x is not None)


def editor_token_limits(langs=LANGS):
    """Token limit per target language for a 3-5-sentence chunk: the project's chunk limits (MAX_NEW['chunk'])."""
    return {l: max_new_tokens_for("chunk", l) for l in langs}


def editor_limit_report(examples, tokenizer, limits):
    """Per (dataset, language): the token limit and the numbered reference's length in tokens (median / p99 / max)
    and how many references would not fit (headroom check; numbers only)."""
    import numpy as np
    import pandas as pd
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    rows = []
    for (ds, lang), g in pd.DataFrame([{"dataset": e["dataset"], "lang": e["trg"],
                                        "n": len(tok(e["target"], add_special_tokens=False)["input_ids"]) + 1}
                                       for e in examples]).groupby(["dataset", "lang"]):
        rows.append({"dataset": ds, "lang": lang, "chunks": len(g), "token_limit": limits[lang],
                     "ref_tokens_median": int(g.n.median()), "ref_tokens_p99": int(np.percentile(g.n, 99)),
                     "ref_tokens_max": int(g.n.max()), "refs_over_limit": int((g.n > limits[lang]).sum())})
    return pd.DataFrame(rows)


def editor_prompt_ids(examples, tokenizer):
    """{example id: prompt token ids} exactly as in training / the probe (tokenize_editor's prompt span)."""
    from prepare_health_data import tokenize_editor
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    out = {}
    for ex in examples:
        t = tokenize_editor(ex, tok)
        out[ex["id"]] = t["input_ids"][:t["n_prompt"]]
    return out


def _editor_row(ex, engine, ids, ended, limit, tok):
    return {"id": ex["id"], "dataset": ex["dataset"], "trg": ex["trg"], "n_sentences": ex["n_sentences"],
            "engine": engine, "output": _clean_generation(tok.decode(ids, skip_special_tokens=True)),
            "n_gen_tokens": len(ids), "stopped": bool(ended), "hit_limit": (not ended) and len(ids) >= limit}


def generate_editor_hf(model, tokenizer, examples, limits, out_path=None, batch_size=16):
    """
    Greedy batched generation with transformers (left padding; examples sorted longest prompt first within each
    language, so the batches are deterministic). One row per chunk: output text (Drive only), n_gen_tokens,
    stopped (a stop token was generated), hit_limit. Appends to out_path after every batch and resumes.
    """
    import torch
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    stop = editor_stop_ids(tok)
    done = {o["id"] for o in load_outputs(out_path)} if out_path else set()
    todo = [ex for ex in examples if ex["id"] not in done]
    P = editor_prompt_ids(todo, tok)
    model.eval()
    rows = []
    for lang in sorted({ex["trg"] for ex in todo}):
        exs = sorted([ex for ex in todo if ex["trg"] == lang], key=lambda ex: (-len(P[ex["id"]]), ex["id"]))
        lim = limits[lang]
        for i in range(0, len(exs), batch_size):
            batch = exs[i:i + batch_size]
            width = max(len(P[ex["id"]]) for ex in batch)
            ids = torch.tensor([[tok.pad_token_id] * (width - len(P[ex["id"]])) + P[ex["id"]] for ex in batch], device=model.device)
            mask = torch.tensor([[0] * (width - len(P[ex["id"]])) + [1] * len(P[ex["id"]]) for ex in batch], device=model.device)
            with torch.no_grad():
                gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=lim, do_sample=False,
                                     eos_token_id=stop, pad_token_id=tok.pad_token_id)
            out = []
            for ex, g in zip(batch, gen[:, width:].tolist()):
                end = next((j for j, t in enumerate(g) if t in stop), None)
                g = g[:end + 1] if end is not None else g
                out.append(_editor_row(ex, "transformers", g, end is not None, lim, tok))
            rows += out
            if out_path:
                save_outputs(out, out_path, append=True)
            print(f"{lang}: {min(i + batch_size, len(exs))}/{len(exs)}", end="\r")
        print()
    return load_outputs(out_path) if out_path else rows


def setup_vllm_env(env_dir=VLLM_ENV, python_version="3.12", vllm_spec="vllm"):
    """Private env for vLLM (it pins its own torch, which would clash with the training stack). Returns its version."""
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    if not os.path.exists(_env_python(env_dir)):
        subprocess.run([sys.executable, "-m", "uv", "venv", env_dir, "--python", python_version], check=True)
    subprocess.run([sys.executable, "-m", "uv", "pip", "install", "--python", _env_python(env_dir), vllm_spec,
                    "sacrebleu", "--torch-backend=auto"], check=True)
    v = subprocess.run([_env_python(env_dir), "-c", "import vllm; print(vllm.__version__)"],
                       capture_output=True, text=True, check=True).stdout.strip()
    print("vLLM env ready:", env_dir, "vllm", v)
    return v


def _vllm_generate_inprocess(cfg, items):
    import time
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    t0 = time.time()
    kw = {"model": cfg["model"], "revision": cfg.get("revision"), "tokenizer_revision": cfg.get("revision"),
          "dtype": "bfloat16", "seed": 0, "max_model_len": cfg["max_model_len"], "generation_config": "vllm",
          "gpu_memory_utilization": cfg.get("gpu_memory_utilization", 0.8)}
    if cfg.get("text_only"):
        kw["limit_mm_per_prompt"] = {"image": 0}
    if cfg.get("lora"):
        kw |= {"enable_lora": True, "max_lora_rank": cfg.get("max_lora_rank", 16), "max_loras": 1}
    llm = LLM(**kw)
    load = time.time() - t0
    lora = None
    if cfg.get("lora"):
        from vllm.lora.request import LoRARequest
        lora = LoRARequest("adapter", 1, cfg["lora"])
    params = [SamplingParams(temperature=0.0, max_tokens=it["max_tokens"], stop_token_ids=cfg["stop_ids"],
                             detokenize=False) for it in items]
    t1 = time.time()
    res = llm.generate([TokensPrompt(prompt_token_ids=it["prompt_ids"]) for it in items], params,
                       lora_request=lora, use_tqdm=False)
    gen = time.time() - t1
    return {"vllm_version": vllm.__version__, "load_seconds": round(load, 1), "gen_seconds": round(gen, 1),
            "outputs": [{"id": it["id"], "token_ids": list(r.outputs[0].token_ids),
                         "finish_reason": r.outputs[0].finish_reason} for it, r in zip(items, res)]}


def vllm_generate(items, model, stop_ids, max_model_len, revision=None, lora=None, text_only=False,
                  env_dir=VLLM_ENV, gpu_memory_utilization=0.8):
    """
    Greedy generation with vLLM in its private env (setup_vllm_env). items: [{"id", "prompt_ids", "max_tokens"}].
    model: Hub id (+ revision) or a local folder (e.g. a merged adapter); lora: local adapter folder or None.
    Returns {"vllm_version", "load_seconds", "gen_seconds", "outputs": [{"id", "token_ids", "finish_reason"}]}.
    The GPU must be free (delete transformers models first). Raises with the worker's log on failure.
    """
    import subprocess, tempfile
    cfg = {"model": model, "revision": revision, "lora": lora, "text_only": text_only, "stop_ids": list(stop_ids),
           "max_model_len": int(max_model_len), "gpu_memory_utilization": gpu_memory_utilization}
    with tempfile.TemporaryDirectory() as tmp:
        fin, fout = os.path.join(tmp, "in.json"), os.path.join(tmp, "out.json")
        with open(fin, "w", encoding="utf-8") as f:
            json.dump({"cfg": cfg, "items": items}, f)
        env = os.environ | {"USE_TF": "0", "TRANSFORMERS_NO_TF": "1", "VLLM_LOGGING_LEVEL": "WARNING"}
        proc = subprocess.run([_env_python(env_dir), os.path.abspath(__file__), "--vllm-worker", fin, fout],
                              env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError("vLLM worker failed:\n" + (proc.stdout[-2000:] + "\n" + proc.stderr[-6000:]))
        with open(fout, encoding="utf-8") as f:
            return json.load(f)


def editor_rows_from_vllm(examples, res, limits, tokenizer):
    """vllm_generate result -> the same per-chunk rows as generate_editor_hf (decoded with the HF tokenizer)."""
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    stop = set(editor_stop_ids(tok))
    R = {o["id"]: o for o in res["outputs"]}
    rows = []
    for ex in examples:
        o = R[ex["id"]]
        ids = o["token_ids"]
        ended = o["finish_reason"] == "stop" or any(t in stop for t in ids)
        rows.append(_editor_row(ex, "vllm", ids, ended, limits[ex["trg"]], tok))
    return rows


# ----------------------------------------------------------------------------- M2 Step 4 session B: chunk -> sentences
_NUM_LINE = re.compile(r"^\s*(\d+)\.\s?(.*)$")


def split_numbered(text, n):
    """
    Editor output -> n sentences. Valid numbering = exactly n non-empty lines numbered 1..n in order ("k. text").
    Otherwise (numbering lost) the chunk is scored raw: all its text on the first sentence (line-initial "k." markers
    removed, lines joined by spaces), the other n-1 sentences empty. Returns (sentences, numbering_ok).
    """
    lines = [l for l in (text or "").split("\n") if l.strip()]
    m = [_NUM_LINE.match(l) for l in lines]
    if len(lines) == n and all(m) and [int(x.group(1)) for x in m] == list(range(1, n + 1)):
        return [x.group(2).strip() for x in m], True
    raw = " ".join((x.group(2) if x else l).strip() for l, x in zip(lines, m)).strip()
    return [raw] + [""] * (n - 1), False


def editor_sentence_outputs(chunks, gen_rows, system="edit"):
    """Per-chunk generations -> sentence outputs (id 'sent-{row}-en-{lang}', row_id, trg, dataset, hypothesis) with
    the chunk's flags (numbering_ok, hit_limit, stopped, degenerate_chunk) on every sentence."""
    G = {g["id"]: g for g in gen_rows}
    out = []
    for c in chunks:
        g = G[c["id"]]
        sents, ok = split_numbered(g["output"], c["n_sentences"])
        deg = is_degenerate(g["output"])
        for k, (row, s) in enumerate(zip(c["row_ids"], sents)):
            out.append({"id": f"sent-{row}-en-{c['trg']}", "dataset": c["dataset"], "row_id": row, "trg": c["trg"],
                        "chunk_id": c["id"], "k": k, "system": system, "hypothesis": s, "numbering_ok": ok,
                        "hit_limit": bool(g["hit_limit"]), "stopped": bool(g["stopped"]), "degenerate_chunk": deg})
    return out


def draft_sentence_outputs(records, system="draft"):
    """Draft records -> sentence outputs in the same format (the copy baseline)."""
    return [{"id": f"sent-{r['row_id']}-en-{r['trg']}", "dataset": r["dataset"], "row_id": r["row_id"], "trg": r["trg"],
             "system": system, "hypothesis": r["draft"], "hit_limit": bool(r["hit_limit"])} for r in records]


def number_status_rows(outputs, records):
    """align_numbers status of every source number (all classes) of every output sentence, against the record's
    source (the English the editor saw): [{dataset, lang, row_id, k, cls, status}] (no text)."""
    src = {(r["dataset"], r["trg"], r["row_id"]): r["source"] for r in records}
    rows = []
    for o in outputs:
        key = (o["dataset"], o["trg"], o["row_id"])
        for a in align_numbers(src[key], o["hypothesis"], o["trg"], bool(o.get("hit_limit")))[0]:
            rows.append({"dataset": key[0], "lang": key[1], "row_id": key[2], "k": a["k"], "cls": a["cls"], "status": a["status"]})
    return rows


def number_changes(draft_rows, edit_rows, errors=EDITOR_NUMBER_ERRORS):
    """Number errors introduced / fixed by the edit relative to its draft, per (dataset, language) + 'all', for all
    classes and for quantities: introduced = a source number the edit gets wrong (status in errors) and the draft
    did not; fixed = the reverse. Also the error rates of both (% of source numbers)."""
    import pandas as pd
    key = ["dataset", "lang", "row_id", "k"]
    d = pd.DataFrame(draft_rows).set_index(key)
    e = pd.DataFrame(edit_rows).set_index(key)
    if set(d.index) != set(e.index):
        raise ValueError("draft and edit audits cover different source numbers")
    j = d.join(e[["status"]], rsuffix="_edit").reset_index().rename(columns={"status": "status_draft"})
    j["err_d"], j["err_e"] = j.status_draft.isin(errors), j.status_edit.isin(errors)
    rows = []
    for ds, x0 in j.groupby("dataset"):
        for cls_name, g0 in (("all", x0), ("quantity", x0[x0.cls == "quantity"])):
            for lang in sorted(set(g0.lang)) + ["all"]:
                g = g0 if lang == "all" else g0[g0.lang == lang]
                n = max(len(g), 1)
                rows.append({"dataset": ds, "lang": lang, "cls": cls_name, "numbers": len(g),
                             "draft_error_%": round(100 * g.err_d.sum() / n, 2), "edit_error_%": round(100 * g.err_e.sum() / n, 2),
                             "draft_wrong_value_%": round(100 * (g.status_draft == "wrong_value").sum() / n, 2),
                             "edit_wrong_value_%": round(100 * (g.status_edit == "wrong_value").sum() / n, 2),
                             "calendar_error_draft": int((g.status_draft == "calendar_error").sum()),
                             "calendar_error_edit": int((g.status_edit == "calendar_error").sum()),
                             "introduced": int((g.err_e & ~g.err_d).sum()), "fixed": int((g.err_d & ~g.err_e).sum())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- M2 Step 4 session B: behaviour, gate
def editor_behaviour(chunks, gen_rows, edit_sent, draft_sent):
    """
    Editing behaviour per (dataset, language) + 'all': chunks, identical_to_draft_% (numbering kept and every
    sentence identical to the draft after norm()), changed_%, chunk chrF++ of the edit against the draft (mean;
    100 = copy), sentence-level unchanged_%, numbering_mismatch_%, stopped_% (a stop token before the limit),
    hit_limit_%, degenerate_%.
    """
    import pandas as pd
    m = sacrebleu.metrics.CHRF(word_order=2)
    G = {g["id"]: g for g in gen_rows}
    E = {(o["dataset"], o["trg"], o["row_id"]): norm(o["hypothesis"]) for o in edit_sent}
    D = {(o["dataset"], o["trg"], o["row_id"]): norm(o["hypothesis"]) for o in draft_sent}
    per = []
    for c in chunks:
        g = G[c["id"]]
        keys = [(c["dataset"], c["trg"], r) for r in c["row_ids"]]
        same = [E[k] == D[k] for k in keys]
        ok = split_numbered(g["output"], c["n_sentences"])[1]
        e, d = " ".join(E[k] for k in keys), " ".join(D[k] for k in keys)
        per.append({"dataset": c["dataset"], "lang": c["trg"], "identical": ok and all(same),
                    "chrf_vs_draft": 100.0 if e == d else m.sentence_score(e, [d]).score, "sent_same": sum(same),
                    "sents": len(keys), "numbering_ok": ok, "stopped": bool(g["stopped"]), "hit_limit": bool(g["hit_limit"]),
                    "degenerate": is_degenerate(g["output"])})
    df = pd.DataFrame(per)
    rows = []
    for ds, x0 in list(df.groupby("dataset")) + [("all", df)]:
        for lang in sorted(set(x0.lang)) + ["all"]:
            x = x0 if lang == "all" else x0[x0.lang == lang]
            pc = lambda s: round(100 * s.mean(), 2)
            rows.append({"dataset": ds, "lang": lang, "chunks": len(x), "identical_to_draft_%": pc(x.identical),
                         "changed_%": round(100 - 100 * x.identical.mean(), 2),
                         "chrfpp_vs_draft_mean": round(x.chrf_vs_draft.mean(), 2),
                         "sentences_unchanged_%": round(100 * x.sent_same.sum() / x.sents.sum(), 2),
                         "numbering_mismatch_%": pc(~x.numbering_ok), "stopped_%": pc(x.stopped),
                         "hit_limit_%": pc(x.hit_limit), "degenerate_%": pc(x.degenerate)})
    return pd.DataFrame(rows)


def editor_gate(chunks, gen_rows, edit_sent, draft_sent, records, edit_numbers, draft_numbers,
                errors=EDITOR_NUMBER_ERRORS):
    """
    Reference-free gate per chunk (frozen on dev; docs/M2_plan.md, Step 4):
      edit fails  = numbering lost, degenerate, hit the token limit, or a source number the edit gets wrong
                    (status in errors: wrong_value / calendar_error) that the draft does not get wrong;
      draft fails = any of its sentences fails a rule check (checks_failed: DRAFT_CHECKS), hit the limit or is degenerate.
    'gate'             : edit if it passes; else the draft ('fallback'), flagged for review if the draft fails too ('flag').
    'edit_only_flagged': the draft, except chunks whose draft fails: there the edit if it passes ('edit'), else the
                         draft flagged ('flag').
    Returns (decisions DataFrame per chunk, {"gate": sentence outputs, "edit_only_flagged": sentence outputs}).
    """
    import pandas as pd
    G = {g["id"]: g for g in gen_rows}
    R = {(r["dataset"], r["trg"], r["row_id"]): r for r in records}
    E = {(o["dataset"], o["trg"], o["row_id"]): o for o in edit_sent}
    D = {(o["dataset"], o["trg"], o["row_id"]): o for o in draft_sent}
    status = {}                       # (dataset, lang, row_id) -> {k: (draft status, edit status)}
    for side, rows in ((0, draft_numbers), (1, edit_numbers)):
        for a in rows:
            pair = status.setdefault((a["dataset"], a["lang"], a["row_id"]), {}).setdefault(a["k"], [None, None])
            pair[side] = a["status"]
    new_error = lambda k: any(e in errors and d not in errors for d, e in status.get(k, {}).values())
    dec, out = [], {"gate": [], "edit_only_flagged": []}
    for c in chunks:
        g = G[c["id"]]
        keys = [(c["dataset"], c["trg"], r) for r in c["row_ids"]]
        ok = split_numbered(g["output"], c["n_sentences"])[1]
        ef = ([] if ok else ["numbering"]) + (["degenerate"] if is_degenerate(g["output"]) else []) + \
             (["hit_limit"] if g["hit_limit"] else [])
        if ok and any(new_error(k) for k in keys):
            ef.append("number_error")
        df_ = sorted({x for k in keys for x in (R[k]["checks_failed"] + (["hit_limit"] if R[k]["hit_limit"] else [])
                                                 + (["degenerate"] if R[k]["degenerate"] else []))})
        gate = "edit" if not ef else ("flag" if df_ else "fallback")
        eof = ("edit" if not ef else "flag") if df_ else "draft"
        dec.append({"chunk_id": c["id"], "dataset": c["dataset"], "lang": c["trg"], "edit_failed": ",".join(ef),
                    "draft_failed": ",".join(df_), "gate": gate, "edit_only_flagged": eof})
        for name, d in (("gate", gate), ("edit_only_flagged", eof)):
            for k in keys:
                src = E[k] if d == "edit" else D[k]
                out[name].append(dict(src, system=name, decision=d))
    return pd.DataFrame(dec), out


def gate_rates(decisions):
    """Per (dataset, language) + 'all': % of chunks per decision for the gate and the edit-only-flagged variant,
    and how often each edit check fired (% of chunks)."""
    import pandas as pd
    rows = []
    for ds, x0 in list(decisions.groupby("dataset")) + [("all", decisions)]:
        for lang in sorted(set(x0.lang)) + ["all"]:
            x = x0 if lang == "all" else x0[x0.lang == lang]
            pc = lambda b: round(100 * b.mean(), 2)
            fired = x.edit_failed.str.split(",")
            rows.append({"dataset": ds, "lang": lang, "chunks": len(x),
                         "gate_edit_%": pc(x.gate == "edit"), "gate_fallback_%": pc(x.gate == "fallback"),
                         "gate_flag_%": pc(x.gate == "flag"),
                         "eof_edit_%": pc(x.edit_only_flagged == "edit"), "eof_draft_%": pc(x.edit_only_flagged == "draft"),
                         "eof_flag_%": pc(x.edit_only_flagged == "flag"), "draft_fails_%": pc(x.draft_failed != "")}
                        | {f"edit_{c}_%": pc(fired.apply(lambda f: c in f)) for c in ("numbering", "degenerate", "hit_limit", "number_error")})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- M2 Step 4 session B: engine choice
def engine_match(a_rows, b_rows, chunks):
    """Agreement of two engines' outputs (e.g. vLLM vs transformers greedy) on the same chunks, per sentence after
    split_numbered: identical_% (after norm()) and mean sentence chrF++ of a against b (two empty sentences = 100)."""
    m = sacrebleu.metrics.CHRF(word_order=2)
    A, B = {g["id"]: g for g in a_rows}, {g["id"]: g for g in b_rows}
    same, chrf, n, chunk_same = 0, [], 0, 0
    for c in chunks:
        sa = [norm(s) for s in split_numbered(A[c["id"]]["output"], c["n_sentences"])[0]]
        sb = [norm(s) for s in split_numbered(B[c["id"]]["output"], c["n_sentences"])[0]]
        chunk_same += sa == sb
        for x, y in zip(sa, sb):
            n += 1
            same += x == y
            chrf.append(100.0 if x == y else m.sentence_score(x, [y]).score)
    return {"chunks": len(chunks), "sentences": n, "chunks_identical_%": round(100 * chunk_same / max(len(chunks), 1), 2),
            "identical_%": round(100 * same / max(n, 1), 2), "mean_chrfpp": round(sum(chrf) / max(n, 1), 2)}


def choose_engine(hf_gen_seconds, vllm_gen_seconds, match, min_speedup=2.0, min_identical=70.0, min_chrfpp=95.0):
    """Rule m2-selection-v3: vLLM if >= min_speedup x faster (generation time on the same chunks) AND the spot check
    has >= min_identical % identical sentences AND mean chrF++ >= min_chrfpp; else transformers."""
    speedup = hf_gen_seconds / max(vllm_gen_seconds, 1e-9)
    checks = {"speedup": round(speedup, 2), "speedup_ok": speedup >= min_speedup,
              "identical_ok": match["identical_%"] >= min_identical, "chrfpp_ok": match["mean_chrfpp"] >= min_chrfpp}
    return ("vllm" if checks["speedup_ok"] and checks["identical_ok"] and checks["chrfpp_ok"] else "transformers"), checks


# ----------------------------------------------------------------------------- M2 Step 4 session B: scoring
def comet_triples(triples, cache_path=None, model=SSA_COMET_REF, **kw):
    """Reference SSA-COMET for (source, hypothesis, reference) triples: duplicates are scored once (copies of the
    draft cost nothing) and every score is cached by the norm()ed triple, so later calls only score new segments.
    One COMET call for everything missing (model loading dominates). Returns scores in input order."""
    key = lambda t: hashlib.sha1(json.dumps([model] + [norm(x) for x in t], ensure_ascii=False).encode()).hexdigest()
    cache = {}
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            cache = json.load(f)
    todo = {}
    for t in triples:
        k = key(t)
        if k not in cache and k not in todo:
            todo[k] = t
    if todo:
        ks = list(todo)
        res = comet_scores([todo[k][0] for k in ks], [todo[k][1] for k in ks], [todo[k][2] for k in ks], model_name=model, **kw)
        cache.update({k: float(s) for k, s in zip(ks, res["segments"])})
        if cache_path:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(cache, f)
    print(f"[comet] {len(triples)} segments, {len(todo)} newly scored")
    return [cache[key(t)] for t in triples]


def editor_dev_scores(systems, refs, comet, docs=None):
    """
    Dev table per system x language (+ 'all' = pooled over all sentences, + 'avg' = macro over languages):
    chrfpp (corpus chrF++, norm() both sides, as dev_scores / tico_dev_scores), ssa_comet (mean segment score),
    d_chrf when docs are given (AFRIDOC: realigned documents, SacreBLEU chrF as AFRIDOC-MT; rows missing from the
    outputs are left out of the document, the same for every system; macro over languages in 'avg').
    systems: {name: sentence outputs}; refs: {(lang, row_id): reference}; comet: {name: {(lang, row_id): score}};
    docs: {"doc_of": map_rows_to_docs list, "refs": {lang: [document references]}} or None.
    """
    import pandas as pd
    m = sacrebleu.metrics.CHRF(word_order=2)
    rows = []
    for name, outs in systems.items():
        langs = sorted({o["trg"] for o in outs})
        for lang in langs + ["all"]:
            o = [x for x in outs if lang == "all" or x["trg"] == lang]
            r = {"system": name, "lang": lang, "n": len(o),
                 "chrfpp": round(m.corpus_score([norm(x["hypothesis"]) for x in o],
                                                [[norm(refs[(x["trg"], x["row_id"])]) for x in o]]).score, 2),
                 "ssa_comet": round(sum(comet[name][(x["trg"], x["row_id"])] for x in o) / len(o), 4)}
            if docs is not None and lang != "all":
                r["d_chrf"] = doc_scores({x["row_id"]: x["hypothesis"] for x in o}, docs["doc_of"], docs["refs"][lang],
                                         n_bootstrap=0)["d_chrf"]
            rows.append(r)
        per = [r for r in rows if r["system"] == name and r["lang"] in langs]
        avg = {"system": name, "lang": "avg", "n": sum(r["n"] for r in per)}
        for c in ("chrfpp", "ssa_comet", "d_chrf"):
            if all(c in r for r in per):
                avg[c] = round(sum(r[c] for r in per) / len(per), 4 if c == "ssa_comet" else 2)
        rows.append(avg)
    return pd.DataFrame(rows)


def _cluster_draws(keys, clusters, n, seed):
    """Index of each key's cluster and the (n, n_clusters) bootstrap counts (same draws as _doc_resamples).
    clusters=None -> every sentence its own cluster."""
    import numpy as np
    lab = [clusters[k] if clusters is not None else k for k in keys]
    ids = {c: i for i, c in enumerate(sorted(set(lab), key=str))}
    ci = np.array([ids[c] for c in lab])
    times = np.stack([np.bincount(r, minlength=len(ids)) for r in _doc_resamples(len(ids), n, seed)])
    return ci, times, len(ids)


def _per_cluster(ci, k, values):
    import numpy as np
    z = np.zeros((k,) + np.shape(values)[1:])
    np.add.at(z, ci, values)
    return z


def paired_dev_bootstrap(a, b, refs, comet_a, comet_b, clusters=None, n=1000, seed=42):
    """
    A - B on the same sentences: corpus chrF++ pooled over all sentences ('chrfpp_all'), macro over languages
    ('chrfpp_avg'), and mean SSA-COMET ('ssa_comet'), with 95% intervals from a paired bootstrap that resamples
    clusters (clusters={(lang, row_id): document} -> all languages of a drawn document together; None -> sentences).
    a/b: sentence outputs; refs: {(lang, row_id): reference}; comet_a/b: {(lang, row_id): score}.
    """
    import numpy as np
    import pandas as pd
    keys = sorted((o["trg"], o["row_id"]) for o in a)
    A, B = {(o["trg"], o["row_id"]): o["hypothesis"] for o in a}, {(o["trg"], o["row_id"]): o["hypothesis"] for o in b}
    if sorted(B) != keys:
        raise ValueError("A and B cover different sentences")
    ci, times, k = _cluster_draws(keys, clusters, n, seed)
    m = sacrebleu.metrics.CHRF(word_order=2)
    score = lambda s: m._compute_score_from_stats(list(s)).score
    langs = sorted({l for l, _ in keys})
    li = np.array([langs.index(l) for l, _ in keys])
    res = {}
    for side, H, C in (("a", A, comet_a), ("b", B, comet_b)):
        st = np.array(m._extract_corpus_statistics([norm(H[x]) for x in keys], [[norm(refs[x]) for x in keys]]), dtype=float)
        per_lang = [_per_cluster(ci[li == j], k, st[li == j]) for j in range(len(langs))]
        tot = sum(per_lang)
        cs, cn = _per_cluster(ci, k, np.array([C[x] for x in keys], float)), _per_cluster(ci, k, np.ones(len(keys)))
        res[side] = {"chrfpp_all": (score(tot.sum(0)), np.array([score(s) for s in times @ tot])),
                     "chrfpp_avg": (np.mean([score(p.sum(0)) for p in per_lang]),
                                    np.mean([[score(s) for s in times @ p] for p in per_lang], axis=0)),
                     "ssa_comet": (cs.sum() / cn.sum(), (times @ cs) / (times @ cn))}
    rows = []
    for metric in ("chrfpp_all", "chrfpp_avg", "ssa_comet"):
        (pa, ba), (pb, bb) = res["a"][metric], res["b"][metric]
        lo, hi = np.percentile(ba - bb, [2.5, 97.5])
        d = 4 if metric == "ssa_comet" else 2
        rows.append({"metric": metric, "A": round(float(pa), d), "B": round(float(pb), d), "delta": round(float(pa - pb), d),
                     "ci95_low": round(float(lo), d), "ci95_high": round(float(hi), d), "clusters": k,
                     "resampling": "sentences" if clusters is None else "documents"})
    return pd.DataFrame(rows)


def _wrong_value_boot(rows, clusters, n, seed, cls="quantity"):
    """Pooled wrong_value_% of source quantities and its bootstrap replicates (same draws as paired_dev_bootstrap)."""
    import numpy as np
    q = [a for a in rows if a["cls"] == cls]
    keys = sorted({(a["lang"], a["row_id"]) for a in q} | set(clusters or {}))
    ci, times, k = _cluster_draws(keys, clusters, n, seed)
    pos = {x: i for i, x in enumerate(keys)}
    bad, tot = np.zeros(len(keys)), np.zeros(len(keys))
    for a in q:
        i = pos[(a["lang"], a["row_id"])]
        bad[i] += a["status"] == "wrong_value"
        tot[i] += 1
    b, t = _per_cluster(ci, k, bad), _per_cluster(ci, k, tot)
    return 100 * b.sum() / max(t.sum(), 1), 100 * (times @ b) / np.maximum(times @ t, 1)


def continue_rule_check(raw, draft, refs, comet_raw, comet_draft, numbers_raw, numbers_draft, numbers_gated,
                        gate_decisions, clusters, n=1000, seed=42, rule=None):
    """
    Stop-or-continue rule (m2_selection.json 'continue_to_step5', AFRIDOC validation), all must hold:
      1-2. raw editor chrF++ (pooled corpus) and mean SSA-COMET > the draft's;
      3.   gated wrong_value_% of source quantities (pooled) <= the draft's;
      4.   gate fallback rate (% of chunks where the gate outputs the draft because the edit failed: fallback or
           flag) <= the rule's cap (20).
    Reported, not decided: the raw editor's wrong_value_%. Point estimates decide; intervals (paired bootstrap over
    `clusters` = {(lang, row_id): document}) are reported. gate_decisions: editor_gate decisions of these chunks.
    Returns (decision bool, table).
    """
    import numpy as np
    import pandas as pd
    rule = rule or load_m2_selection_rule()["continue_to_step5"]
    q = paired_dev_bootstrap(raw, draft, refs, comet_raw, comet_draft, clusters, n, seed).set_index("metric")
    wv = {s: _wrong_value_boot(r, clusters, n, seed) for s, r in
          (("raw", numbers_raw), ("gated", numbers_gated), ("draft", numbers_draft))}
    fb = 100 * float(gate_decisions.gate.isin(["fallback", "flag"]).mean())
    rows = []
    for c in rule["criteria"]:
        metric, comp = c["metric"], c["comparison"]
        if metric in ("chrfpp", "ssa_comet"):
            r = q.loc["chrfpp_all" if metric == "chrfpp" else metric]
            v, base, delta, lo, hi = r.A, r.B, r.delta, r.ci95_low, r.ci95_high
        elif metric == "wrong_value_%":
            (v, bv), (base, bb) = wv[c["system"]], wv["draft"]
            delta, (lo, hi) = v - base, np.percentile(bv - bb, [2.5, 97.5])
        elif metric == "gate_fallback_%":
            v, base, delta, lo, hi = fb, None, None, None, None
        else:
            raise ValueError(f"unknown criterion {metric}")
        if comp == "system > draft":
            ok = v > base
        elif comp == "system <= draft":
            ok = v <= base
        elif comp.startswith("system <= "):
            ok = v <= float(comp.split("<=")[1])
        else:
            raise ValueError(f"unknown comparison {comp}")
        rows.append({"metric": metric, "system": c["system"], "value": round(float(v), 4),
                     "draft": None if base is None else round(float(base), 4),
                     "delta": None if delta is None else round(float(delta), 4),
                     "ci95_low": None if lo is None else round(float(lo), 4),
                     "ci95_high": None if hi is None else round(float(hi), 4),
                     "required": comp, "passes": bool(ok), "decides": True})
    (v, bv), (base, bb) = wv["raw"], wv["draft"]
    lo, hi = np.percentile(bv - bb, [2.5, 97.5])
    rows.append({"metric": "wrong_value_%", "system": "raw", "value": round(v, 4), "draft": round(base, 4),
                 "delta": round(v - base, 4), "ci95_low": round(float(lo), 4), "ci95_high": round(float(hi), 4),
                 "required": "report only", "passes": None, "decides": False})
    t = pd.DataFrame(rows)
    return bool(t[t.decides].passes.all()), t


# ----------------------------------------------------------------------------- fine-tuning deltas (paper)
# Fine-tuned system vs its own zero-shot base on the three test sets, from saved outputs and cached
# per-sentence scores only (evaluate_system details files, number audit rows): no generation, no new scoring.
FT_PAIRS = [("nllb600_ft", "nllb600_zs"), ("m1_mix", "zs_2b")]      # (fine-tuned, its own zero-shot base)
FT_SYSTEM_LABELS = {"nllb600_zs": "NLLB-600M", "nllb600_ft": "NLLB-FT", "zs_2b": "TranslatePsy", "m1_mix": "TP-FT (M1)"}
FT_DATASET_LABELS = {"afridoc": "AfriDoc-MT", "tico19": "TICO-19", "flores200": "FLORES-200"}
FT_GROUP_UNIT = {"afridoc": "documents", "tico19": "documents", "flores200": "articles"}
SHARED_LANGS = ("am", "ha", "sw", "zu")                              # languages in all three test sets
DELTA_EPS = {"ssa_comet": 0.005, "ssa_comet_qe": 0.005, "chrfpp": 0.5}  # |delta| below this = unchanged
METRIC_LABELS = {"chrfpp": "chrF++", "ssa_comet": "SSA-COMET", "ssa_comet_qe": "SSA-COMET-QE", "d_chrf": "d-chrF"}
WORST_TAGS = ("loop_or_limit", "truncation", "wrong_language", "number_change", "untranslated_english")
WORST_PRIVATE_COLUMNS = ("group", "english_words", "source", "reference", "hyp_base", "hyp_ft")   # Drive only
DETAIL_FIELDS = ("lid", "lid_ref", "hit_limit", "degenerate", "repetition", "length_ratio", "chrfpp")


def check_cached_details(details, outputs, langs, published=None, dataset="", system="", fields=DETAIL_FIELDS):
    """
    Stop-check before using saved per-sentence details (evaluate_system details files):
      - every output in `outputs` is in `details` with the same hypothesis, no extra rows, every language present;
      - the rows carry SSA-COMET and the fields the analysis reads (`fields`);
      - published = {lang: {"chrfpp", "ssa_comet"}}: corpus chrF++ and mean SSA-COMET recomputed from the details
        equal the published values (tolerance 0.01 / 0.0002: details keep segment scores to 4 decimals).
    Raises ValueError listing every problem; returns the recomputed scores per language.
    """
    D = {(d["lang"], d["row_id"]): d for d in details}
    problems, rows = [], []
    for lang in langs:
        outs = sorted([o for o in outputs if _target(o) == lang], key=lambda o: o["row_id"])
        det = [D.get((lang, o["row_id"])) for o in outs]
        missing = sum(d is None for d in det)
        differ = sum(d is not None and d["hypothesis"] != o["hypothesis"] for d, o in zip(det, outs))
        extra = sum(k[0] == lang for k in D) - (len(outs) - missing)
        where = f"{dataset}/{system}/{lang}"
        if not outs or missing or differ or extra:
            problems.append(f"{where}: {len(outs)} outputs, {missing} missing in details, {differ} differ, {extra} extra")
            continue
        absent = sorted({f for d in det for f in ("ssa_comet",) + tuple(fields) if f not in d})
        if absent:
            problems.append(f"{where}: details lack {absent}")
            continue
        chrfpp, _ = segment_chrfpp([d["hypothesis"] for d in det], [d["reference"] for d in det])
        r = {"dataset": dataset, "system": system, "lang": lang, "n": len(det), "chrfpp": chrfpp}
        for m in ("ssa_comet", "ssa_comet_qe"):
            v = [d.get(m) for d in det]
            r[m] = None if any(x is None for x in v) else round(sum(v) / len(v), 4)
        if r["ssa_comet"] is None:
            problems.append(f"{where}: SSA-COMET missing for some sentences")
        if published is not None:
            p = published.get(lang)
            if p is None:
                problems.append(f"{where}: no published score to compare with")
            else:
                if abs(chrfpp - p["chrfpp"]) > 0.01:
                    problems.append(f"{where}: chrF++ {chrfpp} vs published {p['chrfpp']}")
                if r["ssa_comet"] is not None and abs(r["ssa_comet"] - p["ssa_comet"]) > 2e-4:
                    problems.append(f"{where}: SSA-COMET {r['ssa_comet']} vs published {round(p['ssa_comet'], 4)}")
        rows.append(r)
    if problems:
        raise ValueError("cached details do not match the saved outputs / published scores:\n" + "\n".join(problems))
    return rows


def finetune_significance(sets, outputs, details, pairs=FT_PAIRS, metrics=("chrfpp", "ssa_comet"), afridoc_docs=None,
                          shared=SHARED_LANGS, n=1000, seed=42):
    """
    Fine-tuned system A vs its own zero-shot base B on each test set (sets = prepare_health_data.m2_report_sets()):
    per language, macro average over the set's languages ('avg') and over the shared languages ('avg4', only where
    the set has other languages too; elsewhere a copy of 'avg'). Two-sided paired bootstrap (n draws, seed) that
    resamples the set's groups: AfriDoc 61 documents, TICO-19 19 documents, FLORES-200 articles (same draws for every
    language, so the averages are tested too).
    metrics: chrfpp = corpus chrF++ over sentences (outputs), ssa_comet = mean segment score (details);
    afridoc_docs (raw 'doc_health' split) adds d_chrf for AfriDoc (appendix).
    Holm correction per dataset x metric (not across datasets): the family is every delta of that block, i.e. all
    pairs x (languages + 'avg' + 'avg4' where it differs from 'avg').
    outputs/details: {(dataset, system): rows}. Returns a long DataFrame (dataset, metric, A, B, lang, A_score,
    B_score, delta, ci95_low, ci95_high, p_two_sided, p_holm, significant, resampling, in_holm_family). Scores, deltas and
    intervals are kept at full precision: round once, when formatting (finetune_table_latex).
    """
    import pandas as pd
    frames = []
    for ds, S in sets.items():
        units, langs, groups = S["units"], list(S["langs"]), list(S["groups"])
        sub = [l for l in langs if l in shared]
        unit = f"{FT_GROUP_UNIT.get(ds, 'groups')} ({len(set(groups))})"
        ms = list(metrics) + (["d_chrf"] if ds == "afridoc" and afridoc_docs is not None else [])
        for metric in ms:
            block = []
            for a, b in pairs:
                def run(ls):
                    if metric == "chrfpp":
                        return sentence_bootstrap_langs(outputs[ds, a], outputs[ds, b], units, groups, ls, n, seed, "chrfpp",
                                                        digits=None)
                    if metric == "d_chrf":
                        return paired_bootstrap_langs(outputs[ds, a], outputs[ds, b], units, afridoc_docs, ls, groups,
                                                      n, seed, "chrf", digits=None)
                    return segment_bootstrap_langs(details[ds, a], details[ds, b], _group_index(groups, len(units)),
                                                   metric, ls, n, seed, digits=None)
                t = run(langs)
                t.loc["avg4"] = run(sub).loc["avg"] if sub != langs else t.loc["avg"]
                t.columns = ["A_score" if c.startswith("A_") else "B_score" if c.startswith("B_") else c for c in t.columns]
                t = t.reset_index().rename(columns={"index": "lang"})
                t["in_holm_family"] = ~((t.lang == "avg4") & (sub == langs))
                block.append(t.assign(dataset=ds, metric=metric, A=a, B=b))
            block = pd.concat(block, ignore_index=True)
            fam = block[block.in_holm_family]
            block["p_holm"] = pd.Series(_holm(fam.p_two_sided.to_dict()))
            if (~block.in_holm_family).any():        # 'avg4' copies of 'avg' take the 'avg' row's adjusted p
                avg_p = block[block.lang == "avg"].set_index(["A", "B"]).p_holm
                m = ~block.in_holm_family
                block.loc[m, "p_holm"] = [avg_p[(a, b)] for a, b in zip(block.loc[m, "A"], block.loc[m, "B"])]
            block["significant"] = block.p_holm < 0.05
            block["resampling"] = unit
            frames.append(block)
    cols = ["dataset", "metric", "A", "B", "lang", "A_score", "B_score", "delta", "ci95_low", "ci95_high",
            "p_two_sided", "p_holm", "significant", "resampling", "in_holm_family"]
    return pd.concat(frames, ignore_index=True)[cols]


def merged_finetune_table(sig, pairs=FT_PAIRS):
    """
    finetune_significance rows -> one row per (dataset, metric, lang, system): zero-shot rows carry the score only,
    fine-tuned rows the score, its base's score, delta, CI, p, Holm p and significance. This is the paper CSV.
    """
    import pandas as pd
    rows = []
    for (ds, metric, lang), g in sig.groupby(["dataset", "metric", "lang"], sort=False):
        for a, b in pairs:
            r = g[(g.A == a) & (g.B == b)]
            if r.empty:
                continue
            r = r.iloc[0]
            rows.append({"dataset": ds, "metric": metric, "lang": lang, "system": b, "fine_tuned": False,
                         "score": r.B_score})
            rows.append({"dataset": ds, "metric": metric, "lang": lang, "system": a, "fine_tuned": True,
                         "score": r.A_score, "base": b, "base_score": r.B_score, "delta": r.delta,
                         "ci95_low": r.ci95_low, "ci95_high": r.ci95_high, "p_two_sided": r.p_two_sided,
                         "p_holm": r.p_holm, "significant": bool(r.significant), "resampling": r.resampling})
    return pd.DataFrame(rows)


def _tex_num(x, digits, signed=False):
    """LaTeX number rounded once; signed adds '+' to positive values; values that round to zero get no sign."""
    s = f"{abs(x):.{digits}f}"
    if float(s) == 0:
        return s
    return ("$-$" if x < 0 else "+" if signed else "") + s


def finetune_table_latex(table, metrics=("chrfpp", "ssa_comet"), datasets=("afridoc", "tico19", "flores200"),
                         langs=LANGS, systems=("nllb600_zs", "nllb600_ft", "zs_2b", "m1_mix"), caption=None,
                         label="tab:finetune"):
    """
    LaTeX table* draft (booktabs) from merged_finetune_table: one stacked block per metric, rows grouped by dataset,
    columns = languages + avg (over the dataset's languages). Zero-shot rows: score; fine-tuned rows: score (delta),
    with a dagger where the Holm-corrected delta is significant; '--' where the dataset lacks the language.
    """
    names = {"chrfpp": "chrF++", "ssa_comet": "SSA-COMET", "d_chrf": "d-chrF", "ssa_comet_qe": "SSA-COMET-QE"}
    digits = {"chrfpp": 1, "d_chrf": 1, "ssa_comet": 3, "ssa_comet_qe": 3}
    cols = list(langs) + ["avg"]
    T = {(r.dataset, r.metric, r.lang, r.system): r for r in table.itertuples()}
    ncol = len(cols) + 2
    caption = caption or (
        "chrF++ (top) and reference-based SSA-COMET (bottom) of the zero-shot systems and their fine-tuned versions. "
        "Fine-tuned rows: score (difference from its own zero-shot base); $^\\dagger$ = significant at $p<0.05$, "
        "two-sided paired bootstrap (1,000 resamples of documents; FLORES-200: articles), Holm-corrected within each "
        "dataset and metric. avg = macro average over the dataset's languages; -- = language not in the test set. "
        "TranslatePsy's training data was filtered with SSA-COMET-family metrics and FLORES-200 was its development "
        "benchmark.")
    out = ["\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
           "\\begin{tabular}{ll" + "c" * len(cols) + "}", "\\toprule",
           " & System & " + " & ".join(cols) + " \\\\"]
    for metric in metrics:
        out += ["\\midrule", f"\\multicolumn{{{ncol}}}{{l}}{{\\textbf{{{names.get(metric, metric)}}}}} \\\\", "\\midrule"]
        first_ds = True
        for ds in datasets:
            if not any(k[0] == ds and k[1] == metric for k in T):
                continue
            if not first_ds:
                out.append("\\cmidrule(lr){1-" + str(ncol) + "}")
            first_ds = False
            for i, s in enumerate(systems):
                cells = []
                for c in cols:
                    r = T.get((ds, metric, c, s))
                    if r is None or r.score != r.score:
                        cells.append("--")
                    elif not r.fine_tuned:
                        cells.append(_tex_num(r.score, digits[metric]))
                    else:
                        dag = "$^\\dagger$" if r.significant else ""
                        cells.append(f"{_tex_num(r.score, digits[metric])} ({_tex_num(r.delta, digits[metric], True)}){dag}")
                lab = FT_DATASET_LABELS.get(ds, ds) if i == 0 else ""
                out.append(f"{lab} & {FT_SYSTEM_LABELS.get(s, s)} & " + " & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\end{table*}"]
    return "\n".join(out)


def sentence_deltas(det_ft, det_base, groups=None, metrics=("ssa_comet", "chrfpp", "ssa_comet_qe")):
    """
    Per-sentence delta = fine-tuned - base for each metric the details carry (SSA-COMET, sentence chrF++,
    SSA-COMET-QE). groups: row_id -> resampling group (list or dict) or None. 'identical' = the two outputs are
    equal after whitespace normalisation. Returns a long DataFrame (lang, row_id, group, identical, metric, ft,
    base, delta); metrics missing for any sentence of a language are left out for that language.
    """
    import pandas as pd
    B = {(d["lang"], d["row_id"]): d for d in det_base}
    if sorted(B) != sorted((d["lang"], d["row_id"]) for d in det_ft):
        raise ValueError("fine-tuned and base details cover different sentences")
    rows = []
    for lang in sorted({d["lang"] for d in det_ft}):
        F = [d for d in det_ft if d["lang"] == lang]
        for m in metrics:
            if any(d.get(m) is None or B[(lang, d["row_id"])].get(m) is None for d in F):
                continue
            for a in F:
                b = B[(lang, a["row_id"])]
                rows.append({"lang": lang, "row_id": a["row_id"], "group": None if groups is None else groups[a["row_id"]],
                             "identical": norm(a["hypothesis"]) == norm(b["hypothesis"]), "metric": m,
                             "ft": a[m], "base": b[m], "delta": round(a[m] - b[m], 6)})
    return pd.DataFrame(rows)


def delta_concentration(deltas, worst=0.05, trim=0.05):
    """
    How much of a set of per-sentence deltas comes from its worst sentences (k = int(worst * n) lowest deltas):
      trimmed_mean        : mean after cutting int(trim * n) sentences from EACH tail (as scipy.stats.trim_mean);
      mean_without_worst  : mean after removing only the k worst sentences (one-sided);
      worst_share_of_loss : share of the total negative delta mass that the k worst sentences carry;
      worst_share_if_uniform: the same share if the negative mass were spread evenly over all negative sentences.
    """
    import numpy as np
    d = np.sort(np.asarray(deltas, float))
    n = len(d)
    k, t = int(worst * n), int(trim * n)
    neg = float(-d[d < 0].sum())
    n_neg = int((d < 0).sum())
    nan = float("nan")
    return {"worst_k": k,
            "trimmed_mean": float(d[t:n - t].mean()) if n - 2 * t > 0 else nan,
            "mean_without_worst": float(d[k:].mean()) if n > k else nan,
            "worst_share_of_loss": float(-np.minimum(d[:k], 0).sum() / neg) if neg > 0 else nan,
            "worst_share_if_uniform": min(1.0, k / n_neg) if n_neg else nan}


def _mean_ci(values, groups, n, seed):
    """95% interval of the mean from a bootstrap over groups (None -> sentences); same draws as _doc_resamples."""
    import numpy as np
    v = np.asarray(values, float)
    clusters = None if groups is None or any(g is None for g in groups) else dict(enumerate(groups))
    ci, times, k = _cluster_draws(list(range(len(v))), clusters, n, seed)
    s, c = _per_cluster(ci, k, v), _per_cluster(ci, k, np.ones(len(v)))
    lo, hi = np.percentile((times @ s) / np.maximum(times @ c, 1), [2.5, 97.5])
    return float(lo), float(hi)


def delta_verdict(r, eps, share=0.5):
    """
    Rule fixed before the analysis, on the CHANGED sentences' statistics (identical outputs pull the median to 0):
      no decrease  : mean delta >= 0;
      concentrated : the worst 5% carry >= `share` of the negative mass and the changed-only median is inside the
                     unchanged band (|median| < eps);
      broad        : changed-only median <= -eps and more changed sentences got worse than better;
      mixed        : otherwise.
    """
    if not r["mean"] < 0:
        return "no decrease"
    med = r["median_changed"]
    if r["worst_share_of_loss"] >= share and med == med and abs(med) < eps:
        return "concentrated"
    if med == med and med <= -eps and r["worse_changed_%"] > r["improved_changed_%"]:
        return "broad"
    return "mixed"


def delta_summary(deltas, eps=DELTA_EPS, worst=0.05, trim=0.05, n=1000, seed=42, share=0.5):
    """
    sentence_deltas rows -> one row per (lang, metric): n, identical_%, mean with a 95% interval (bootstrap over the
    rows' groups), median, std, IQR, improved/worse/unchanged % (|delta| < eps[metric] = unchanged) over all sentences
    and over changed sentences only (outputs not identical), delta_concentration, and delta_verdict (on the
    changed-only statistics). The sentence chrF++ mean is a mean of sentence scores, not a corpus chrF++ delta.
    Full precision (round once, when formatting: delta_appendix_latex).
    """
    import numpy as np
    import pandas as pd
    rows = []
    nan = float("nan")
    for (lang, metric), g in deltas.groupby(["lang", "metric"], sort=False):
        d, e = g.delta.to_numpy(float), eps[metric]
        ch = g[~g.identical].delta.to_numpy(float)
        pct = lambda x, m: 100 * float(np.mean(m)) if len(x) else nan
        lo, hi = _mean_ci(d, None if g.group.isna().any() else g.group.tolist(), n, seed)
        q1, med, q3 = np.percentile(d, [25, 50, 75])
        r = {"lang": lang, "metric": metric, "n": len(d), "identical_%": 100 * float(g.identical.mean()),
             "n_changed": len(ch), "mean": float(d.mean()), "ci95_low": lo, "ci95_high": hi,
             "median": float(med), "std": float(d.std(ddof=1)) if len(d) > 1 else nan, "iqr": float(q3 - q1),
             "improved_%": pct(d, d >= e), "worse_%": pct(d, d <= -e), "unchanged_%": pct(d, np.abs(d) < e),
             "median_changed": float(np.median(ch)) if len(ch) else nan,
             "improved_changed_%": pct(ch, ch >= e), "worse_changed_%": pct(ch, ch <= -e),
             "unchanged_changed_%": pct(ch, np.abs(ch) < e)}
        r |= delta_concentration(d, worst, trim)
        r["verdict"] = delta_verdict(r, e, share)
        rows.append(r)
    return pd.DataFrame(rows)


_WORD = re.compile(r"\w+")


def _ascii_words(text, min_len=3):
    return {w for w in _WORD.findall((text or "").lower()) if w.isascii() and w.isalpha() and len(w) >= min_len}


def untranslated_english(src, hyp, ref, min_len=3):
    """English words (ASCII letters only, >= min_len) found in the source and the output but not in the reference.
    Latin-script drug and brand names the reference translates or transliterates also land here."""
    return sorted((_ascii_words(src, min_len) & _ascii_words(hyp, min_len)) - _ascii_words(ref, min_len))


def number_changes_by_sentence(rows_ft, rows_base, errors=ERROR_STATUSES):
    """Number audit rows -> {(lang, row_id): ['cls base_status->ft_status', ...]} for source numbers with an error
    status in the fine-tuned output (wrong value, calendar error, truncated, missing) that were not errors in the base."""
    B = {(r["lang"], r["row_id"], r["k"]): r["status"] for r in rows_base}
    out = {}
    for r in rows_ft:
        b = B.get((r["lang"], r["row_id"], r["k"]))
        if r["status"] in errors and b not in errors:
            out.setdefault((r["lang"], r["row_id"]), []).append(f"{r['cls']} {b}->{r['status']}")
    return out


def sentence_tags(d, number_changes=(), min_english=3, short_ratio=0.6):
    """
    Automatic tags for one output (a details row), in priority order (first = primary):
      loop_or_limit        : hit the generation limit, degenerate or repetitive;
      truncation           : length ratio to the reference (characters) < short_ratio;
      wrong_language       : GlotLID label of the output differs from GlotLID's label for the reference;
      number_change        : number_changes given (see number_changes_by_sentence);
      untranslated_english : >= min_english untranslated_english words;
      lexical_terminology  : none of the above.
    """
    tags = []
    if d.get("hit_limit") or d.get("degenerate") or d.get("repetition"):
        tags.append("loop_or_limit")
    if d.get("length_ratio") is not None and d["length_ratio"] < short_ratio:
        tags.append("truncation")
    if d.get("lid") and d.get("lid_ref") and d["lid"] != d["lid_ref"]:
        tags.append("wrong_language")
    if number_changes:
        tags.append("number_change")
    if len(untranslated_english(d["source"], d["hypothesis"], d["reference"])) >= min_english:
        tags.append("untranslated_english")
    return tags or ["lexical_terminology"]


def worst_examples(deltas, det_ft, det_base, num_ft=None, num_base=None, k=20, metric="ssa_comet"):
    """
    The k sentences per language with the lowest fine-tuned - base delta on `metric`, with automatic tags for the
    fine-tuned output (sentence_tags; number_change from the number audit rows) and for the base output (same rules,
    no number tag), tags that are new with fine-tuning, both GlotLID labels and the texts. The columns in
    WORST_PRIVATE_COLUMNS hold text or source metadata: Drive only.
    """
    import pandas as pd
    F = {(d["lang"], d["row_id"]): d for d in det_ft}
    B = {(d["lang"], d["row_id"]): d for d in det_base}
    nc = number_changes_by_sentence(num_ft or [], num_base or [])
    other = deltas[deltas.metric == "chrfpp"].set_index(["lang", "row_id"]).delta.to_dict()
    rows = []
    for lang, g in deltas[deltas.metric == metric].groupby("lang", sort=False):
        for rank, r in enumerate(g.sort_values(["delta", "row_id"]).head(k).itertuples(), 1):
            key = (lang, r.row_id)
            f, b = F[key], B[key]
            tags, tb = sentence_tags(f, nc.get(key)), sentence_tags(b)
            rows.append({"lang": lang, "rank": rank, "row_id": r.row_id, f"d_{metric}": r.delta,
                         f"{metric}_base": r.base, f"{metric}_ft": r.ft, "d_chrfpp": other.get(key),
                         "primary_tag": tags[0], "tags": "|".join(tags), "tags_base": "|".join(tb),
                         "new_tags": "|".join(t for t in tags if t not in tb and t != "lexical_terminology"),
                         "lid_ft": f.get("lid"), "lid_base": b.get("lid"), "lid_ref": f.get("lid_ref"),
                         "length_ratio_ft": f.get("length_ratio"), "length_ratio_base": b.get("length_ratio"),
                         "hit_limit_ft": f.get("hit_limit"), "number_changes": "; ".join(nc.get(key, [])),
                         "group": r.group, "english_words": " ".join(untranslated_english(f["source"], f["hypothesis"],
                                                                                          f["reference"])),
                         "source": f["source"], "reference": f["reference"], "hyp_base": b["hypothesis"],
                         "hyp_ft": f["hypothesis"]})
    return pd.DataFrame(rows)


def worst_tag_counts(worst, by=("dataset", "A", "B", "lang")):
    """Tag counts of worst_examples rows per group: primary tag and any tag (rows can carry several), and how many
    rows have a tag that is new with fine-tuning."""
    import pandas as pd
    tags = list(WORST_TAGS) + ["lexical_terminology"]
    rows = []
    for key, g in worst.groupby(list(by), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        split = g.tags.str.split("|")
        r = dict(zip(by, key)) | {"n": len(g)}
        for t in tags:
            r[f"primary_{t}"] = int((g.primary_tag == t).sum())
        for t in tags[:-1]:
            r[f"any_{t}"] = int(split.apply(lambda x: t in x).sum())
        r["any_new_with_ft"] = int((g.new_tags != "").sum())
        rows.append(r)
    return pd.DataFrame(rows)


def delta_appendix_latex(summary, metric, pairs=(("m1_mix", "zs_2b"), ("nllb600_ft", "nllb600_zs")),
                         datasets=("afridoc", "tico19", "flores200"), langs=LANGS, digits=None, caption=None,
                         label=None, pct_digits=1, identical=False, size="\\footnotesize"):
    """
    Appendix table* (booktabs) from delta_summary rows (with dataset, A, B columns) for one metric: rows = dataset x
    language (one block per pair; no pair header row when only one pair is given). Columns: [% identical outputs, if
    identical=True], mean delta [95% CI], median delta (changed only), % worse / % better (changed only), mean delta
    without the worst 5%, worst-5% share of the loss (share if spread evenly), verdict.
    Rounds once here (digits: 4 for COMET metrics, 2 for chrF++ unless given; pct_digits for % identical and
    % worse / better).
    """
    digits = digits if digits is not None else (2 if metric == "chrfpp" else 4)
    name = METRIC_LABELS.get(metric, metric)
    num = lambda x: "--" if x != x else _tex_num(x, digits, signed=True)
    pc = lambda x: "--" if x != x else f"{x:.{pct_digits}f}"
    share = lambda x: "--" if x != x else f"{100 * x:.0f}\\%"
    S = summary[summary.metric == metric]
    caption = caption or (
        f"Per-sentence {name} differences, fine-tuned minus its own zero-shot base"
        + (" (sentence-level chrF++, averaged over sentences; not the corpus chrF++ difference of the main table)"
           if metric == "chrfpp" else "")
        + ". Mean with a 95\\% interval from a bootstrap over documents (FLORES-200: articles); median, \\% worse and "
        f"\\% better over changed sentences only (outputs not identical after whitespace normalisation), "
        f"|$\\Delta$| $<$ {DELTA_EPS[metric]} counted as unchanged; mean without the worst 5\\% of sentences; share of "
        "the total negative difference carried by the worst 5\\% (in brackets: the share if the loss were spread evenly "
        "over the sentences that got worse). Verdict (fixed before the analysis): concentrated = worst 5\\% carry "
        "$\\geq$50\\% of the loss and the changed-only median is within the unchanged band; broad = changed-only median "
        "below the band and more changed sentences worse than better; mixed = otherwise.")
    label = label or f"tab:ft-deltas-{metric.replace('_', '-')}"
    ncol = 8 + bool(identical)
    head1, head2 = (" & \\% identical", " & outputs") if identical else ("", "")
    out = ["\\begin{table*}[t]", "\\centering", size, "\\setlength{\\tabcolsep}{4pt}",
           "\\begin{tabular}{ll" + "r" * (ncol - 3) + "l}", "\\toprule",
           " &" + head1 + " & Mean $\\Delta$ [95\\% CI] & Median $\\Delta$ & \\% worse / better & Mean $\\Delta$ w/o & "
           "Worst-5\\% share & Verdict \\\\",
           " &" + head2 + " & & (changed) & (changed) & worst 5\\% & (even spread) & \\\\"]
    for a, b in pairs:
        P = S[(S.A == a) & (S.B == b)]
        if P.empty:
            continue
        out.append("\\midrule")
        if len(pairs) > 1:
            out += [f"\\multicolumn{{{ncol}}}{{l}}{{\\textbf{{{FT_SYSTEM_LABELS.get(a, a)} $-$ "
                    f"{FT_SYSTEM_LABELS.get(b, b)}}}}} \\\\", "\\midrule"]
        first = True
        for ds in datasets:
            D = P[P.dataset == ds].set_index("lang")
            ls = [l for l in langs if l in D.index]
            if not ls:
                continue
            if not first:
                out.append(f"\\cmidrule(lr){{1-{ncol}}}")
            first = False
            for i, l in enumerate(ls):
                r = D.loc[l]
                out.append(" & ".join([
                    FT_DATASET_LABELS.get(ds, ds) if i == 0 else "", l] + ([pc(r["identical_%"])] if identical else []) + [
                    f"{num(r['mean'])} [{num(r.ci95_low)}, {num(r.ci95_high)}]", num(r.median_changed),
                    f"{pc(r['worse_changed_%'])} / {pc(r['improved_changed_%'])}", num(r.mean_without_worst),
                    f"{share(r.worst_share_of_loss)} ({share(r.worst_share_if_uniform)})", r.verdict]) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\end{table*}"]
    return "\n".join(out)


def reference_qe_scores(units_ds, langs=LANGS, cache_path=None, model=SSA_COMET_QE, **kw):
    """
    SSA-COMET-QE of the references themselves (English source + reference scored as the translation), per sentence:
    rows in the details format [{lang, row_id, ssa_comet_qe}] (empty references skipped). Needs the COMET env / GPU;
    cached like comet_for_system (key: model, ids and texts).
    """
    outs = [{"id": f"ref-{i}-en-{l}", "row_id": i, "trg": l, "hypothesis": units_ds[i][l]}
            for l in langs for i in range(len(units_ds)) if units_ds[i][l]]
    res = comet_for_system(outs, units_ds, langs, models={"ssa_comet_qe": model}, cache_path=cache_path,
                           dataset="reference", **kw)
    rows = []
    for l in langs:
        o = sorted([x for x in outs if x["trg"] == l], key=lambda x: x["row_id"])
        rows += [{"lang": l, "row_id": x["row_id"], "ssa_comet_qe": float(v)}
                 for x, v in zip(o, res[l]["ssa_comet_qe"]["segments"])]
    return rows


def reference_qe_table(ref_rows, details, doc_of, pairs=FT_PAIRS, langs=LANGS, n=1000, seed=42):
    """
    QE level of the references next to the systems (report only): per language and macro 'avg', mean SSA-COMET-QE of
    the reference and of each system in `details` ({system: details rows}), system - reference with a 95% interval
    (paired bootstrap over documents, doc_of), and for each (fine-tuned, base) pair the share of the base's distance
    to the reference that fine-tuning closes: (base - ft) / (base - reference) (1 = fine-tuned at the reference level,
    negative = moved away). Full precision.
    """
    import pandas as pd
    frames = []
    for s, det in details.items():
        t = segment_bootstrap_langs(det, ref_rows, doc_of, "ssa_comet_qe", langs, n, seed, digits=None)
        frames.append(t.reset_index().rename(columns={"A_ssa_comet_qe": "system_qe", "B_ssa_comet_qe": "reference_qe"})
                      .assign(system=s)[["lang", "system", "system_qe", "reference_qe", "delta", "ci95_low", "ci95_high",
                                         "p_two_sided"]])
    long = pd.concat(frames, ignore_index=True).rename(columns={"delta": "system_minus_reference"})
    wide = long.pivot_table(index="lang", columns="system", values="system_qe", sort=False)
    wide.insert(0, "reference", long.groupby("lang", sort=False).reference_qe.first())
    for a, b in pairs:
        if a in wide and b in wide:
            wide[f"gap_closed_{a}"] = (wide[b] - wide[a]) / (wide[b] - wide["reference"])
    return long, wide.reset_index()


def plot_delta_violins(deltas_by, path=None, metric="ssa_comet", langs=LANGS):
    """Violin of per-sentence deltas per language: one panel per (dataset, pair) in deltas_by = {(dataset, pair
    label): sentence_deltas frame}; rows = pairs, columns = datasets, shared y axis, dashed zero line."""
    import matplotlib.pyplot as plt
    keys = list(deltas_by)
    datasets = list(dict.fromkeys(k[0] for k in keys))
    pairs = list(dict.fromkeys(k[1] for k in keys))
    fig, axes = plt.subplots(len(pairs), len(datasets), figsize=(4.4 * len(datasets), 3.0 * len(pairs)),
                             squeeze=False, sharey=True)
    for i, p in enumerate(pairs):
        for j, ds in enumerate(datasets):
            ax = axes[i][j]
            d = deltas_by.get((ds, p))
            if d is None:
                ax.axis("off")
                continue
            d = d[d.metric == metric]
            ls = [l for l in langs if l in set(d.lang)]
            parts = ax.violinplot([d[d.lang == l].delta.to_numpy() for l in ls], showmedians=True, showextrema=False,
                                  widths=0.8)
            for body in parts["bodies"]:
                body.set_facecolor("#257de0")
                body.set_edgecolor("#257de0")
                body.set_alpha(0.55)
            parts["cmedians"].set_color("#191919")
            parts["cmedians"].set_linewidth(1.5)
            ax.axhline(0, color="#666666", lw=0.8, ls="--", zorder=0)
            ax.set_xticks(range(1, len(ls) + 1), ls)
            ax.set_title(f"{FT_DATASET_LABELS.get(ds, ds)}: {p}", fontsize=9, color="#191919")
            ax.tick_params(colors="#666666", labelsize=8)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if j == 0:
                ax.set_ylabel(f"{METRIC_LABELS.get(metric, metric)} Δ (fine-tuned − base)", fontsize=8, color="#191919")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    return fig


# ----------------------------------------------------------------------------- COMET worker
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--comet-worker":
        _, _, fin, fout, model_name, bs, gpus = sys.argv
        with open(fin, encoding="utf-8") as f:
            data = json.load(f)
        result = _comet_predict_inprocess(data, model_name, int(bs), int(gpus))
        with open(fout, "w", encoding="utf-8") as f:
            json.dump(result, f)
    elif len(sys.argv) > 1 and sys.argv[1] == "--metricx-worker":
        _, _, fin, fout, model_name, tok_name, repo_dir, bs, max_len, qe = sys.argv
        with open(fin, encoding="utf-8") as f:
            data = json.load(f)
        result = _metricx_predict_inprocess(data, model_name, tok_name, repo_dir, int(bs), int(max_len), bool(int(qe)))
        with open(fout, "w", encoding="utf-8") as f:
            json.dump(result, f)
    elif len(sys.argv) > 1 and sys.argv[1] == "--vllm-worker":
        _, _, fin, fout = sys.argv
        with open(fin, encoding="utf-8") as f:
            data = json.load(f)
        result = _vllm_generate_inprocess(data["cfg"], data["items"])
        with open(fout, "w", encoding="utf-8") as f:
            json.dump(result, f)