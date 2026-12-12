# M2 plan: criteria (fixed before any M2 output exists)

Pipeline: English -> NLLB draft (bare NLLB-600M or NLLB-ft `nllb600-ft-v1`) -> LLM post-editor (<= 4B, LoRA) ->
rule-only gate (keep / fall back to the draft / flag). Steps: (1) NLLB-ft (done), (2) cross-fitted drafts,
(3) editor-base screening, (4) editor training, (5) M2 test evaluation.

## Why the criteria changed (2026-12-01)
The side track (TICO-19, FLORES-200) showed that fine-tuning on AFRIDOC-MT mostly teaches AFRIDOC's reference
style: on TICO-19 test (independent COVID/health references) zero-shot TranslatePsy beats both M1 and NLLB-ft on
corpus chrF++ and SSA-COMET. M2 must therefore be selected and judged beyond AFRIDOC.

## Selection (rule `M1/m2_selection.json`, version m2-selection-v2)
- Gate: TICO-19 **dev** corpus chrF++ (macro over am/ha/sw/zu, NFC as `dev_scores`) >= that of the NLLB-ft
  draft the checkpoint edits.
- Among checkpoints that pass: AFRIDOC validation chrF++ AND reference SSA-COMET (`ssa-comet-mtl`) - the
  nllb600_ft rule: within 0.005 SSA-COMET of the best, then highest chrF++.
- The checkpoint the AFRIDOC criterion alone would pick is always reported, and flagged if it fails TICO dev.
- No checkpoint passes -> highest TICO dev chrF++, flagged.
- **Amendment v2 (2026-12-01, before any M2 output):** TICO-19 dev rows with an exact English overlap with
  TICO-19 test, AFRIDOC train or FLORES devtest are excluded from the gate (checked: 0 rows); the AFRIDOC-only
  winner is always reported. Rule v1 was fixed in commit b4f8232.

## Success (decided on point estimates; two-sided document/article-resampled p-values with Holm reported alongside)
| criterion | bar | source |
|---|---|---|
| AFRIDOC-MT test d-chrF | >= 68.49 (M1) | all_results.csv |
| AFRIDOC-MT test SSA-COMET | >= 0.6045 (M1) | all_results.csv |
| TICO-19 test corpus chrF++ (avg am/ha/sw/zu, as in the second-test report) | >= 50.38 (zero-shot TranslatePsy) | m2_report |
| number safety: wrong_value_% of source quantities | <= M1 + gate (M1 primary, NLLB-ft fallback): AFRIDOC 0.04, TICO-19 0.07, FLORES 0.00 | outputs/m2_success_baselines_numbers.csv |

Report-only (never a criterion): MetricX-24 hybrid Large v2p6 (float32 checkpoint and compute, reference mode, batched with padding = identical to one-by-one scoring within 1e-5; lower is better). Circularity caveat:
TranslatePsy's synthetic training data was filtered with an average of AfriCOMET-QE, SSA-COMET (ssa-comet-mtl)
and MetricX-24 hybrid **XL** in **QE** mode (TranslatePsy paper, arXiv 2608.18655, sec. 3.2, footnote 5); MetricX-24
XL with reference was also one of its evaluation metrics. Our MetricX (and SSA-COMET) may therefore favour
zero-shot TranslatePsy. SSA-COMET-QE is likewise report-only.

## Step 3: editor-base screening (rules fixed 2026-12-11, before any probe run)
- Candidates: `McGill-NLP/AfriqueQwen3.5-4B-Instruct-v1` @ d9c3c6a6 (card name: Instruct-v2; text-only weights) and
  `McGill-NLP/AfriqueGemma-4B` @ 9a2e30b3 (base model; Gemma Terms of Use apply). `qvac/TranslatePsy-AfriSLM-2B` @ 49e3c31d
  is probed as a reference only (not a candidate, no smoke test).
- Data: NLLB-ft drafts (`drafts-v1`) of AFRIDOC validation and TICO-19 dev, numbered 3-5-sentence chunks
  (`prepare_health_data.editor_chunks`, prompt `editor-prompt-v1`); 100 chunks per (dataset, language), seed 42, same
  chunks for every model. No test data.
- Score: bits per character of the numbered reference given the editor prompt (teacher-forced, bf16, target tokens
  only), pooled within (dataset, language), macro over languages per dataset, mean of the two datasets.
- Choice: lowest bpc with draft among candidates whose projected Step 4 training cost (1 epoch, A100 at 8.8 units/h)
  is <= 30 units; within 0.02 bpc -> not TranslatePsy-derived first, then fewer language-model parameters.
- Flag (never exclude) a model whose draft lowers bpc by < 10% relative to no draft; absolute values reported.
- Run on the A100 only; smoke test 10 LoRA steps per candidate, first 2 not timed. Step 5 projected at L4 2 and 4 units/h.
- Change 2026-12-11 (before any run; no A100 available): Step 3 may run on an L4 (2.4 units/h). All three models are
  probed on the same GPU. The <= 30-unit Step 4 rule is then priced on the measured L4 time at 2.4 units/h, and Step 5
  uses measured L4 time (no assumed slowdown). The GPU is recorded in run_info.
- Result (2026-12-11, L4): the rule chose `McGill-NLP/AfriqueGemma-4B` @ 9a2e30b3 (bpc with draft 0.579 vs
  AfriqueQwen 0.589, within 0.02 -> fewer language-model parameters; Step 4 training 6.9 vs 11.0 units). Both
  candidates flagged (draft gap 2.2% / 7.6%). Decision confirmed by the user, no override.
- Licence: AfriqueGemma-4B is a Gemma 3 derivative (google/gemma-3-4b-pt): the Gemma Terms of Use (and its
  prohibited-use policy) apply to the editor adapter and its outputs, in addition to the card's CC BY 4.0. State
  this in the model card of every released editor adapter.

## Data use
- TICO-19 test and FLORES devtest stay untouched until the final M2 evaluation (drafts for them are generated in
  Step 2 but their quality is report-only).
- Number audit: test-set drafts report-only; train, AFRIDOC validation and TICO dev drafts may inform Step 4
  data choices and the gate design.
- Zero-shot TranslatePsy drafts: per its model card the final training mix (Synthetic Mix of NLLB-3.3B
  translations of MADLAD-400, Instruct Mix, Asia-Europe Mix) does not include AFRIDOC-MT; the paper used
  AFRIDOC-MT train only to calibrate filter thresholds and in one ablation. AFRIDOC English sources may occur
  in MADLAD web text (unverifiable). No cross-fitting needed for its train drafts (decision at Step 3).

## Step 4: editor training and selection (rules fixed 2026-12-12, before any M2 output)
- Base: `McGill-NLP/AfriqueGemma-4B` @ 9a2e30b3 (Step 3), plain template `editor-prompt-v1`, target = numbered
  reference chunk + EOS, prompt tokens masked (-100), no truncation (asserted). L4; GPU recorded in run_info.
- Training data: AFRIDOC train `ft_crossfit` drafts only, numbered 3-5-sentence chunks within documents (Step 3
  chunking). Every chunk containing a `shared_across_folds` row (259 rows; their drafts are in-sample) is dropped;
  rows and chunks removed are reported. Copy share reported: chunks whose draft is identical to the reference, and
  with chunk chrF++ >= 90 against it.
- Training: LoRA r16 / alpha 32 / dropout 0.05 on all language-model linear layers (no vision tower, no lm_head),
  effective batch 64 (4 x 16), 1 epoch; as M1: learning rate 1e-4, cosine, warmup 3%, weight decay 0, max grad norm
  1.0, no label smoothing, bf16, seed 42. Loss on target positions only (same loss, less memory). Checkpoints every
  20 steps (resume only); dev bits per character at steps 40, 80 and final.
- Selection: rule `M1/m2_selection.json` m2-selection-v3 (shortlist <= 2 checkpoints by dev bpc, then the v2 rule).
- Generation engine: vLLM if >= 2x faster than batched transformers (50 chunks) and >= 70% identical sentences with
  mean chrF++ >= 95 against transformers greedy (20 chunks); if LoRA will not load in vLLM, the merged adapter is
  tried. The chosen engine is used for all M2 generation (dev now, test in Step 5).
- Dev sets: AFRIDOC validation (all chunks) and TICO-19 dev, NLLB-ft (`ft_full`) drafts. A chunk output whose
  numbering does not give exactly lines 1..n is scored raw with all its text on the chunk's first sentence and the
  others empty (share reported per language); the gated system falls back to the draft for it.
- Copy rate: a selected editor with > 80% of chunks identical to the draft is labelled "mostly copies" (report only,
  never a selection criterion).
- Gate (reference-free, frozen on dev before Step 5), per chunk: fall back to the draft if the edit loses numbering,
  is degenerate, hits the token limit, or has a number/calendar error (against the source) that the draft does not
  have. If the draft also fails a rule check, output the draft and flag the chunk for review. Variant "edit only
  flagged": the edit is used only for chunks whose draft fails a rule check, and only if the edit passes; all other
  chunks keep the draft (built from the same outputs, no new generation).
- M1 on the dev sets only if vLLM qualifies (otherwise M1 vs M2 is compared on test in Step 5).
- Test sets are not touched in Step 4.
- Budget: Session A (training + dev bpc, L4) used 6.7 units; 56 units remained after it (2026-12-12). Session A
  result: 108 steps (655 of 7530 chunks dropped), dev bpc 0.579 -> 0.497, shortlist = [step108] (final = best).
- Dev report (Session B) includes, per language and dataset: d-chrF, chrF++, reference SSA-COMET; the editor's copy
  rate (% of chunks identical to the draft, chrF++ of the edit against the draft); the stopping rate (EOS before the
  token limit) and the token limit per language; the numbering-mismatch rate; number errors (wrong_value /
  calendar_error) introduced and fixed relative to the draft; the gate's fallback and flag rates.

- Session B implementation details (fixed 2026-12-12, before any dev output): token limit per chunk = the project's
  chunk limits (`MAX_NEW['chunk']`: am 2048, others 1536; reference headroom reported); both engines get the same
  prompt token ids and stop tokens, generated ids are decoded with the HF tokenizer; transformers = merged adapter,
  batch 16, warm-up excluded from timing; the speed criterion compares generation time on the same 50 chunks (vLLM
  model load and graph capture reported separately); the gate's number check covers all number classes (source
  numbers whose status is wrong_value or calendar_error in the edit but not in the draft); M1 dev (if vLLM
  qualifies) = TranslatePsy-AfriSLM-2B @ 49e3c31d + `afrihealth-m1-mix@m1-mix-v1` merged, its own sentence prompts and
  limits; the selected adapter is released by tagging its already uploaded commit `m2-editor-gemma4b-v1` (private).

## Stop or continue to Step 5 (fixed 2026-12-12, before any M2 dev output exists; split per user 2026-12-12)
Quality is judged on the **raw editor output** (selected checkpoint, step 108; no gate; chunks that lose their
numbering scored raw as above), number safety on the **gated output** (the gate above, not "edit only flagged"), plus
a cap on how often the gate falls back. Continue to Step 5 only if ALL hold on **AFRIDOC-MT validation** (all 4,884
pairs, NLLB-ft `ft_full` drafts = the copy baseline):
1. raw editor corpus chrF++ (`dev_scores()['all']`, as the selection rule) > draft chrF++;
2. raw editor reference SSA-COMET (`ssa-comet-mtl`, mean segment score over all pairs) > draft SSA-COMET;
3. gated wrong_value_% of source quantities (number audit, pooled over all pairs and languages) <= draft
   wrong_value_% (sanity check);
4. gate fallback rate <= 20% of chunks: chunks where the gate outputs the draft because the edit failed (decision
   "fallback", or "flag" = the draft also fails a check). Above that, gated M2 is mostly the draft.

Reported, not decision criteria: the raw editor's wrong_value_% and its number errors introduced / fixed relative to
the draft; "edit only flagged"; TICO-19 dev.
Point estimates decide; paired bootstrap intervals are reported alongside, never used to decide. Resampling units:
AFRIDOC validation documents (all languages of a drawn document together); TICO-19 dev documents (stringID prefix:
13 documents in dev, 4-243 sentences each; checked 2026-12-12), as for TICO-19 test (19 documents). TICO-19 has
document IDs but no document-level references, so it gets no d-chrF.
Otherwise: stop after the dev report, generate on no test set, and report the negative result. Rule in
`M1/m2_selection.json` (`continue_to_step5`).
