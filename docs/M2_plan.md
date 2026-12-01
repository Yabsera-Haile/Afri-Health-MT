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

## Data use
- TICO-19 test and FLORES devtest stay untouched until the final M2 evaluation (drafts for them are generated in
  Step 2 but their quality is report-only).
- Number audit: test-set drafts report-only; train, AFRIDOC validation and TICO dev drafts may inform Step 4
  data choices and the gate design.
- Zero-shot TranslatePsy drafts: per its model card the final training mix (Synthetic Mix of NLLB-3.3B
  translations of MADLAD-400, Instruct Mix, Asia-Europe Mix) does not include AFRIDOC-MT; the paper used
  AFRIDOC-MT train only to calibrate filter thresholds and in one ablation. AFRIDOC English sources may occur
  in MADLAD web text (unverifiable). No cross-fitting needed for its train drafts (decision at Step 3).
