# Afri-Health-MT

English → Amharic / Hausa / Swahili / Yorùbá / Zulu health machine translation on AFRIDOC-MT
(M1: LoRA fine-tune of TranslatePsy-AfriSLM-2B; M2: NLLB drafts + LLM post-editor). Code in `M1/`
(`prepare_health_data.py`, `finetune.py`, `evaluate.py`), run from Colab notebooks; results in `outputs/`.

## Data and licences

| dataset | use | licence (as stated by the source) | text in this public repo |
|---|---|---|---|
| AFRIDOC-MT (`masakhane/AfriDocMT`, revision `8ae06a3`) | train / validation / test | Dataset card README: "License: CC BY-NC-SA 3.0 for Health, and CC BY-NC 4.0 for Tech" (no `license` metadata field; checked 2026-12-01). We use the health portion (CC BY-NC-SA 3.0). | `data/*.jsonl` contain AFRIDOC text (committed 2026-11-21). New public files (number audit) blank AFRIDOC text until the licence question is confirmed. |
| TICO-19 (`gmnlp/tico19`, revision `55d70dc`) | test (+ dev for M2 selection) | Translations CC0; English sources CC BY-SA 3.0/2.5, CC BY 4.0 (PubMed) or public (CMU) | allowed |
| FLORES-200 (`facebook/flores`, revision `71abf77`) | general-domain test (devtest) | CC BY-SA 4.0, gated on the Hub | **never**: only ids, system outputs and aggregates |
| OpenWHO (`raphaelmerx/openwho`) | not used (too few sentences for our languages) | CC BY-NC 4.0 | – |

Number-word lexicons (`M1/number_words.json`) are compiled from grammar references and are **unverified**
until checked by native speakers (`outputs/number_audit/`).
