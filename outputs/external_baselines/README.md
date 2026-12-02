# External baselines: AFRIDOC-MT sentence-level test, en->am / en->sw

Outputs of 8 systems (NLLB-3.3B, AfriNLLB-600M, AfriqueGemma-12B, Qwen3.5-4B, Llama-3.2-3B, Gemini-2.5-Pro,
Gemini-3.8-Flash, GPT-6-Sol; LLMs with the WMT24++ prompt) provided by a collaborator, scored here with OUR settings
(M1/evaluate.py): d-chrF / d-BLEU on our verified document mapping, corpus chrF++, SSA-COMET ref + QE,
MetricX-24 Large (report-only), number audit incl. Amharic calendar statuses, GlotLID. Significance: M1 vs each
system, two-sided paired bootstrap over the 61 documents, Holm within language x metric.

Aggregate scores only. The system outputs, AFRIDOC text and per-sentence files are not in this repo.
Prompt text, decoding settings and model versions: see ingest_log.json (placeholders until confirmed).
