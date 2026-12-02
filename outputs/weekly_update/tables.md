# Weekly update: tables

## 1. Step 1: fine-tuned NLLB-600M on AFRIDOC-MT health test (d-chrF; SSA-COMET avg)

| system | am | ha | sw | yo | zu | avg | SSA-COMET |
|---|---|---|---|---|---|---|---|
| NLLB-600M bare | 48.69 | 63.05 | 74.48 | 46.38 | 68.38 | 60.20 | 0.5465 |
| NLLB-600M fine-tuned | 54.57 | 67.11 | 81.25 | 59.93 | 73.28 | 67.23 | 0.5844 |
| TranslatePsy-2B zero-shot | 54.54 | 67.07 | 79.67 | 50.56 | 71.58 | 64.68 | 0.6096 |
| M1 (TranslatePsy-2B + LoRA) | 55.80 | 67.57 | 83.05 | 61.65 | 74.36 | 68.49 | 0.6045 |
| AfriDocMT NLLB-SFT 1.3B (30 dir, 2 domains) [paper] | 55.90 | 67.40 | 81.30 | 61.50 | 73.70 | 68.00 |  |
| AfriDocMT NLLB-200 1.3B (bare) [paper] | 49.80 | 64.70 | 75.50 | 45.10 | 69.00 | 60.80 |  |
| AfriDocMT NLLB-200 0.6B (bare) [paper] | 48.80 | 62.70 | 74.00 | 42.60 | 68.10 | 59.24 |  |

Paper rows: AFRIDOC-MT (EMNLP 2025) Table 5 / Table 15; NLLB-SFT 1.3B was trained on 30 directions and 2 domains.

## 2. Step 1 significance (two-sided paired bootstrap over the 61 documents, Holm over languages)

| comparison | metric | Δ avg | 95% CI | p (avg) | languages sig. (Holm) | per language Δ |
|---|---|---|---|---|---|---|
| NLLB-600M fine-tuned − NLLB-600M bare | d_chrf | +7.03 | [+6.64, +7.50] | 0.000 | 5/5 | am +5.88*, ha +4.05*, sw +6.78*, yo +13.55*, zu +4.91* |
| NLLB-600M fine-tuned − TranslatePsy-2B zero-shot | d_chrf | +2.54 | [+2.20, +2.89] | 0.000 | 3/5 | am +0.03, ha +0.04, sw +1.58*, yo +9.37*, zu +1.7* |
| M1 (TranslatePsy-2B + LoRA) − NLLB-600M fine-tuned | d_chrf | +1.26 | [+1.03, +1.50] | 0.000 | 5/5 | am +1.23*, ha +0.46*, sw +1.8*, yo +1.72*, zu +1.07* |
| NLLB-600M fine-tuned − NLLB-600M bare | ssa_comet | +0.0379 | [+0.0342, +0.0424] | 0.000 | 5/5 | am +0.0288*, ha +0.0408*, sw +0.0284*, yo +0.072*, zu +0.0193* |
| NLLB-600M fine-tuned − TranslatePsy-2B zero-shot | ssa_comet | -0.0252 | [-0.0287, -0.0218] | 0.000 | 5/5 | am -0.047*, ha -0.0268*, sw -0.0192*, yo -0.014*, zu -0.0189* |
| M1 (TranslatePsy-2B + LoRA) − NLLB-600M fine-tuned | ssa_comet | +0.0200 | [+0.0169, +0.0233] | 0.000 | 5/5 | am +0.0268*, ha +0.0244*, sw +0.0165*, yo +0.0227*, zu +0.0098* |

## 2b. M1 significance (same test: two-sided, 61 documents resampled, Holm over languages)

SSA-COMET-QE is reported only (never used for decisions). * = Holm p < 0.05.

| level | comparison | metric | Δ avg | 95% CI | p (avg) | languages sig. (Holm) | per language Δ |
|---|---|---|---|---|---|---|---|
| sentence | M1 (TranslatePsy-2B + LoRA) − TranslatePsy-2B zero-shot | d_chrf | +3.80 | [+3.54, +4.08] | 0.000 | 5/5 | am +1.26*, ha +0.5*, sw +3.38*, yo +11.09*, zu +2.77* |
| sentence | M1 (TranslatePsy-2B + LoRA) − NLLB-600M bare | d_chrf | +8.29 | [+7.85, +8.80] | 0.000 | 5/5 | am +7.11*, ha +4.52*, sw +8.57*, yo +15.27*, zu +5.98* |
| chunk (5 sentences) | M1 (TranslatePsy-2B + LoRA) − TranslatePsy-2B zero-shot | d_chrf | +6.23 | [+5.68, +6.80] | 0.000 | 5/5 | am +1.71*, ha +1.75*, sw +3.53*, yo +20.7*, zu +3.49* |
| sentence | M1 (TranslatePsy-2B + LoRA) − TranslatePsy-2B zero-shot | ssa_comet | -0.0051 | [-0.0069, -0.0034] | 0.000 | 3/5 | am -0.0201*, ha -0.0023, sw -0.0027, yo +0.0087*, zu -0.0091* |
| sentence | M1 (TranslatePsy-2B + LoRA) − NLLB-600M bare | ssa_comet | +0.0579 | [+0.0540, +0.0621] | 0.000 | 5/5 | am +0.0556*, ha +0.0652*, sw +0.0449*, yo +0.0947*, zu +0.0291* |
| sentence | M1 (TranslatePsy-2B + LoRA) − TranslatePsy-2B zero-shot | ssa_comet_qe | -0.0118 | [-0.0132, -0.0104] | 0.000 | 4/5 | am -0.0147*, ha -0.0001, sw -0.0092*, yo -0.0193*, zu -0.0158* |
| sentence | M1 (TranslatePsy-2B + LoRA) − NLLB-600M bare | ssa_comet_qe | +0.0175 | [+0.0154, +0.0194] | 0.000 | 5/5 | am +0.0239*, ha +0.0284*, sw +0.0146*, yo +0.0148*, zu +0.0055* |
| sentence | M1 (TranslatePsy-2B + LoRA) − NLLB-600M fine-tuned | d_chrf | +1.26 | [+1.03, +1.50] | 0.000 | 5/5 | am +1.23*, ha +0.46*, sw +1.8*, yo +1.72*, zu +1.07* |
| sentence | M1 (TranslatePsy-2B + LoRA) − NLLB-600M fine-tuned | ssa_comet | +0.0200 | [+0.0169, +0.0233] | 0.000 | 5/5 | am +0.0268*, ha +0.0244*, sw +0.0165*, yo +0.0227*, zu +0.0098* |

## 3. Checkpoint selection (full AFRIDOC validation; epoch 0 = bare NLLB, not a candidate)

| epoch | dev chrF++ (4,884) | dev SSA-COMET | hit limit | degenerate | dev chrF++ (M1's 300 subset) | chosen |
|---|---|---|---|---|---|---|
| 0 | 47.16 | 0.5497 | 43 | 70 | 45.49 | False |
| 1 | 55.20 | 0.5795 | 30 | 42 | 55.26 | False |
| 2 | 55.99 | 0.5839 | 25 | 38 | 55.89 | False |
| 3 | 56.61 | 0.5879 | 9 | 20 | 56.40 | False |
| 4 | 56.90 | 0.5888 | 10 | 17 | 56.57 | False |
| 5 | 56.93 | 0.5891 | 8 | 14 | 56.25 | True |

Note: epoch 0 dev chrF++ is 47.75 with NFC normalisation (the table's 47.16 predates the dev_scores fix); fine-tuned checkpoints are unaffected.

## 4. Beyond AFRIDOC-MT: sentence chrF++ and SSA-COMET, average over am/ha/sw/zu

AFRIDOC-MT test (health, its own references) · TICO-19 test (COVID/health, independent references) · FLORES-200 devtest (general domain).

| system | afridoc chrF++ | tico19 chrF++ | flores200 chrF++ | afridoc SSA-COMET | tico19 SSA-COMET | flores200 SSA-COMET |
|---|---|---|---|---|---|---|
| NLLB-600M bare | 50.33 | 46.76 | 46.70 | 0.5563 | 0.5462 | 0.5391 |
| NLLB-600M fine-tuned | 57.58 | 48.14 | 50.59 | 0.5856 | 0.5596 | 0.5614 |
| TranslatePsy-2B zero-shot | 56.18 | 50.38 | 52.14 | 0.6136 | 0.5989 | 0.6078 |
| M1 (TranslatePsy-2B + LoRA) | 59.03 | 49.25 | 52.88 | 0.6050 | 0.5811 | 0.5938 |

## 5. Does fine-tuning help beyond AFRIDOC? Deltas, average over am/ha/sw/zu

chrF++: two-sided bootstrap resampling documents (AFRIDOC 61, TICO 19) / articles (FLORES 281); * p < 0.05; 95% CI. SSA-COMET deltas: see the per-language tests in extra_significance.csv / significance_nllb600_ft.csv.

| comparison | afridoc Δ chrF++ | afridoc Δ SSA-COMET | tico19 Δ chrF++ | tico19 Δ SSA-COMET | flores200 Δ chrF++ | flores200 Δ SSA-COMET |
|---|---|---|---|---|---|---|
| M1 (TranslatePsy-2B + LoRA) − TranslatePsy-2B zero-shot | +2.85* [+2.54, +3.22] | -0.0086 | -1.13* [-1.57, -0.72] | -0.0178 | +0.73* [+0.44, +1.00] | -0.0140 |
| NLLB-600M fine-tuned − TranslatePsy-2B zero-shot | +1.41* [+1.04, +1.80] | -0.0280 | -2.24* [-2.68, -1.79] | -0.0392 | -1.55* [-1.90, -1.20] | -0.0464 |
| NLLB-600M fine-tuned − NLLB-600M bare | +7.25* [+6.78, +7.77] | +0.0293 | +1.39* [+0.88, +1.89] | +0.0134 | +3.88* [+3.46, +4.30] | +0.0223 |

## 6. FLORES-200 (general domain): fine-tuned vs its own base, per language (Holm, articles resampled)

| comparison | metric | am | ha | sw | yo | zu |
|---|---|---|---|---|---|---|
| M1 (TranslatePsy-2B + LoRA) − TranslatePsy-2B zero-shot | chrfpp | +3.03* | -1.17* | +1.39* | +2.67* | -0.32 |
| M1 (TranslatePsy-2B + LoRA) − TranslatePsy-2B zero-shot | ssa_comet | -0.0232* | -0.0062* | -0.0126* | -0.0087* | -0.014* |
| NLLB-600M fine-tuned − NLLB-600M bare | chrfpp | +4.47* | +3.12* | +4.63* | +4.08* | +3.32* |
| NLLB-600M fine-tuned − NLLB-600M bare | ssa_comet | +0.0419* | +0.0219* | +0.0152* | +0.0171* | +0.0102* |

## 7. TICO-19 by source type (mean over am/ha/sw/zu)

| TICO-19 source | n (per lang) | M1 − zero-shot chrF++ | M1 − zero-shot SSA-COMET |
|---|---|---|---|
| Wikipedia | 1155 | -0.80 | -0.0166 |
| Wikisource | 98 | -0.04 | -0.0113 |
| conversation (CMU) | 104 | -1.66 | -0.0060 |
| news (Wikinews) | 67 | -1.78 | -0.0195 |
| scientific (PubMed) | 676 | -1.79 | -0.0223 |

## 8. Number audit: source quantities, average over languages

old_quantities_kept_% = the previous digit-only metric (segments with every quantity as digits); exact_% = the same digit check per number; preserved_% adds format variants, Ethiopic numerals, number words, scale words and Ethiopian-calendar years; style_diff_% = preserved but in a different form from the reference. Lexicons unverified.

| dataset | system | n | old_quantities_kept_% | exact_% | preserved_% | wrong_value_% | missing_% | truncated_% | style_diff_% |
|---|---|---|---|---|---|---|---|---|---|
| afridoc_sent | reference | 2780 | 95.74 | 97.05 | 98.02 | 0.79 | 1.19 | 0.00 | 0.00 |
| afridoc_sent | TranslatePsy-2B zero-shot | 2780 | 84.21 | 86.73 | 95.94 | 1.98 | 2.05 | 0.04 | 9.14 |
| afridoc_sent | M1 (TranslatePsy-2B + LoRA) | 2780 | 97.06 | 97.84 | 98.85 | 0.22 | 0.76 | 0.18 | 1.55 |
| afridoc_sent | NLLB-600M bare | 2780 | 78.56 | 78.88 | 84.79 | 7.77 | 6.04 | 1.40 | 6.04 |
| afridoc_sent | NLLB-600M fine-tuned | 2780 | 95.01 | 94.96 | 95.97 | 1.73 | 2.20 | 0.11 | 1.69 |
| afridoc_chunk | reference | 2780 | 93.78 | 97.05 | 98.09 | 1.12 | 0.79 | 0.00 | 0.00 |
| afridoc_chunk | TranslatePsy-2B zero-shot | 2780 | 86.60 | 90.25 | 95.36 | 1.80 | 1.73 | 1.12 | 5.33 |
| afridoc_chunk | M1 (TranslatePsy-2B + LoRA) | 2780 | 95.60 | 97.34 | 98.27 | 0.40 | 0.58 | 0.76 | 1.40 |
| tico19 | reference | 4192 | 99.12 | 99.48 | 99.55 | 0.31 | 0.14 | 0.00 | 0.00 |
| tico19 | TranslatePsy-2B zero-shot | 4192 | 97.36 | 98.16 | 98.78 | 0.43 | 0.60 | 0.19 | 0.64 |
| tico19 | M1 (TranslatePsy-2B + LoRA) | 4192 | 98.15 | 98.09 | 98.33 | 0.19 | 0.31 | 1.17 | 0.26 |
| tico19 | NLLB-600M bare | 4192 | 94.72 | 95.71 | 96.33 | 1.24 | 2.10 | 0.34 | 0.60 |
| tico19 | NLLB-600M fine-tuned | 4192 | 97.87 | 98.16 | 98.42 | 0.38 | 1.05 | 0.14 | 0.34 |
| flores200 | reference | 1205 | 85.44 | 86.81 | 94.03 | 1.99 | 3.98 | 0.00 | 0.00 |
| flores200 | TranslatePsy-2B zero-shot | 1205 | 87.62 | 89.80 | 96.77 | 1.58 | 1.66 | 0.00 | 5.64 |
| flores200 | M1 (TranslatePsy-2B + LoRA) | 1205 | 96.60 | 97.43 | 99.42 | 0.17 | 0.41 | 0.00 | 6.97 |
| flores200 | NLLB-600M bare | 1205 | 80.27 | 83.57 | 89.88 | 4.06 | 5.48 | 0.58 | 5.14 |
| flores200 | NLLB-600M fine-tuned | 1205 | 94.56 | 96.02 | 97.68 | 0.49 | 1.49 | 0.33 | 6.89 |
| afridoc_validation | reference | 1520 | 92.99 | 95.59 | 97.63 | 1.38 | 0.99 | 0.00 | 0.00 |
| afridoc_validation | NLLB-600M bare | 1520 | 81.38 | 81.91 | 86.77 | 7.04 | 5.46 | 0.72 | 5.26 |
| afridoc_validation | NLLB-600M fine-tuned | 1520 | 96.67 | 96.64 | 97.63 | 0.99 | 1.32 | 0.07 | 2.24 |

## 9. Number audit significance (quantities; documents/articles resampled; two-sided)

| dataset | comparison | metric | A | B | Δ | 95% CI |
|---|---|---|---|---|---|---|
| afridoc_sent | M1 (TranslatePsy-2B + LoRA) − TranslatePsy-2B zero-shot | preserved_% | 98.85 | 95.94 | +2.91* | [+1.62, +3.88] |
| afridoc_sent | M1 (TranslatePsy-2B + LoRA) − TranslatePsy-2B zero-shot | wrong_value_% | 0.22 | 1.98 | -1.76* | [-2.45, -1.13] |
| afridoc_sent | NLLB-600M fine-tuned − NLLB-600M bare | preserved_% | 95.97 | 84.78 | +11.19* | [+8.23, +15.01] |
| afridoc_sent | NLLB-600M fine-tuned − NLLB-600M bare | wrong_value_% | 1.73 | 7.77 | -6.04* | [-8.74, -3.96] |
| afridoc_sent | M1 (TranslatePsy-2B + LoRA) − NLLB-600M fine-tuned | preserved_% | 98.85 | 95.97 | +2.88 | [-0.33, +8.59] |
| afridoc_sent | M1 (TranslatePsy-2B + LoRA) − NLLB-600M fine-tuned | wrong_value_% | 0.22 | 1.73 | -1.51 | [-4.18, +0.00] |
| afridoc_chunk | M1 (TranslatePsy-2B + LoRA) − TranslatePsy-2B zero-shot | preserved_% | 98.27 | 95.36 | +2.91* | [+1.56, +4.43] |
| afridoc_chunk | M1 (TranslatePsy-2B + LoRA) − TranslatePsy-2B zero-shot | wrong_value_% | 0.40 | 1.80 | -1.40* | [-2.11, -0.86] |
| tico19 | M1 (TranslatePsy-2B + LoRA) − TranslatePsy-2B zero-shot | preserved_% | 98.33 | 98.78 | -0.45 | [-0.95, +0.13] |
| tico19 | M1 (TranslatePsy-2B + LoRA) − TranslatePsy-2B zero-shot | wrong_value_% | 0.19 | 0.43 | -0.24* | [-0.41, -0.05] |
| tico19 | NLLB-600M fine-tuned − NLLB-600M bare | preserved_% | 98.43 | 96.33 | +2.10* | [+0.86, +2.81] |
| tico19 | NLLB-600M fine-tuned − NLLB-600M bare | wrong_value_% | 0.38 | 1.24 | -0.86* | [-1.18, -0.22] |
| tico19 | M1 (TranslatePsy-2B + LoRA) − NLLB-600M fine-tuned | preserved_% | 98.33 | 98.43 | -0.10 | [-0.96, +0.37] |
| tico19 | M1 (TranslatePsy-2B + LoRA) − NLLB-600M fine-tuned | wrong_value_% | 0.19 | 0.38 | -0.19 | [-0.35, +0.03] |
| flores200 | M1 (TranslatePsy-2B + LoRA) − TranslatePsy-2B zero-shot | preserved_% | 99.42 | 96.76 | +2.66* | [+1.32, +4.08] |
| flores200 | M1 (TranslatePsy-2B + LoRA) − TranslatePsy-2B zero-shot | wrong_value_% | 0.17 | 1.58 | -1.41* | [-2.46, -0.67] |
| flores200 | NLLB-600M fine-tuned − NLLB-600M bare | preserved_% | 97.68 | 89.88 | +7.80* | [+5.02, +10.49] |
| flores200 | NLLB-600M fine-tuned − NLLB-600M bare | wrong_value_% | 0.50 | 4.07 | -3.57* | [-5.02, -2.16] |
| flores200 | M1 (TranslatePsy-2B + LoRA) − NLLB-600M fine-tuned | preserved_% | 99.42 | 97.68 | +1.74* | [+0.49, +3.51] |
| flores200 | M1 (TranslatePsy-2B + LoRA) − NLLB-600M fine-tuned | wrong_value_% | 0.17 | 0.50 | -0.33 | [-1.18, +0.33] |
| afridoc_validation | NLLB-600M fine-tuned − NLLB-600M bare | preserved_% | 97.63 | 86.78 | +10.86* | [+6.58, +16.43] |
| afridoc_validation | NLLB-600M fine-tuned − NLLB-600M bare | wrong_value_% | 0.99 | 7.04 | -6.05* | [-9.41, -3.18] |

## 10. FLORES-200 Yorùbá: where do the quantities go? (status shares, %)

| system | n | old_quantities_kept_% | exact_% | format_variant_% | ethiopic_% | word_form_% | scale_variant_% | calendar_converted_% | calendar_converted_unmarked_% | calendar_error_% | truncated_% | wrong_value_% | missing_% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reference | 241 | 39.46 | 43.98 | 0.00 | 0.00 | 31.95 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 8.30 | 15.77 |
| TranslatePsy-2B zero-shot | 241 | 54.42 | 61.00 | 0.00 | 0.00 | 28.63 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 6.64 | 3.73 |
| M1 (TranslatePsy-2B + LoRA) | 241 | 90.48 | 92.95 | 0.00 | 0.00 | 5.39 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.83 | 0.83 |
| NLLB-600M bare | 241 | 44.90 | 51.04 | 0.00 | 0.00 | 23.65 | 0.00 | 0.00 | 0.00 | 0.00 | 1.66 | 15.35 | 8.30 |
| NLLB-600M fine-tuned | 241 | 89.12 | 92.12 | 0.41 | 0.00 | 3.32 | 0.00 | 0.00 | 0.00 | 0.00 | 0.83 | 0.41 | 2.90 |

## 11. Tokens per word on the same AFRIDOC training references

| lang | nllb600 | translatepsy_2b |
|---|---|---|
| en | 1.46 | 1.29 |
| am | 2.33 | 7.08 |
| ha | 1.45 | 2.24 |
| sw | 1.62 | 2.36 |
| yo | 2.06 | 3.48 |
| zu | 2.41 | 3.80 |
