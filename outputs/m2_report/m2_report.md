# M2 evaluation report

Two-sided paired bootstrap (resampling documents/articles), Holm over languages; avg4 = am/ha/sw/zu (the languages all three test sets share). SSA-COMET reference-based (McGill-NLP/ssa-comet-mtl). MISSING = outputs not produced yet.

## Headline: TICO-19 test chrF++ (avg4, independent health references)

| system | status | chrfpp | ssa_comet |
|---|---|---|---|
| zs_2b | ok | 50.38 |  |
| m1_mix | ok | 49.25 |  |
| nllb600_zs | ok | 46.76 |  |
| nllb600_ft | ok | 48.14 |  |
| m2_on_bare | MISSING |  |  |
| m2_on_ft | MISSING |  |  |
| m2_gated | MISSING |  |  |

## afridoc: scores

| system | lang | status | chrfpp | ssa_comet | degenerate_% | qty_digits_% | qty_word_checked_% | qty_absent_% |
|---|---|---|---|---|---|---|---|---|
| zs_2b | avg | ok | 52.47 |  | 0.07 | 86.75 | 7.76 | 3.45 |
| zs_2b | avg4 | ok | 56.18 |  | 0.08 | 94.66 | 2.51 | 1.57 |
| m1_mix | avg | ok | 57.54 |  | 0.10 | 97.85 | 0.83 | 1.12 |
| m1_mix | avg4 | ok | 59.03 |  | 0.11 | 97.89 | 0.76 | 1.08 |
| nllb600_zs | avg | ok | 46.78 |  | 1.26 | 78.92 | 5.71 | 11.63 |
| nllb600_zs | avg4 | ok | 50.33 |  | 0.49 | 86.76 | 2.15 | 9.83 |
| nllb600_ft | avg | ok | 55.98 |  | 0.38 | 95.01 | 0.90 | 3.95 |
| nllb600_ft | avg4 | ok | 57.58 |  | 0.11 | 95.87 | 0.81 | 3.23 |
| m2_on_bare | avg | MISSING |  |  |  |  |  |  |
| m2_on_bare | avg4 | MISSING |  |  |  |  |  |  |
| m2_on_ft | avg | MISSING |  |  |  |  |  |  |
| m2_on_ft | avg4 | MISSING |  |  |  |  |  |  |
| m2_gated | avg | MISSING |  |  |  |  |  |  |
| m2_gated | avg4 | MISSING |  |  |  |  |  |  |

## afridoc: deltas (avg4)

| kind | A | B | metric | lang | status | delta | ci95_low | ci95_high | p_two_sided |
|---|---|---|---|---|---|---|---|---|---|
| M2 | m2_on_bare | zs_2b | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_on_bare | zs_2b | ssa_comet | all | MISSING |  |  |  |  |
| M2 | m2_on_bare | m1_mix | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_on_bare | m1_mix | ssa_comet | all | MISSING |  |  |  |  |
| M2 | m2_on_ft | zs_2b | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_on_ft | zs_2b | ssa_comet | all | MISSING |  |  |  |  |
| M2 | m2_on_ft | m1_mix | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_on_ft | m1_mix | ssa_comet | all | MISSING |  |  |  |  |
| M2 | m2_gated | zs_2b | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_gated | zs_2b | ssa_comet | all | MISSING |  |  |  |  |
| M2 | m2_gated | m1_mix | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_gated | m1_mix | ssa_comet | all | MISSING |  |  |  |  |
| M2 | m2_on_bare | nllb600_zs | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_on_bare | nllb600_zs | ssa_comet | all | MISSING |  |  |  |  |
| M2 | m2_on_ft | nllb600_ft | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_on_ft | nllb600_ft | ssa_comet | all | MISSING |  |  |  |  |
| M2 | m2_gated | nllb600_ft | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_gated | nllb600_ft | ssa_comet | all | MISSING |  |  |  |  |
| context | m1_mix | zs_2b | chrfpp | avg4 | ok | 2.8500 | 2.5400 | 3.2200 | 0.0000 |
| context | m1_mix | zs_2b | ssa_comet | all | not computed (comet=False) |  |  |  |  |
| context | nllb600_ft | zs_2b | chrfpp | avg4 | ok | 1.4100 | 1.0400 | 1.8000 | 0.0000 |
| context | nllb600_ft | zs_2b | ssa_comet | all | not computed (comet=False) |  |  |  |  |
| context | nllb600_ft | nllb600_zs | chrfpp | avg4 | ok | 7.2500 | 6.7800 | 7.7700 | 0.0000 |
| context | nllb600_ft | nllb600_zs | ssa_comet | all | not computed (comet=False) |  |  |  |  |

## tico19: scores

| system | lang | status | chrfpp | ssa_comet | degenerate_% | qty_digits_% | qty_word_checked_% | qty_absent_% |
|---|---|---|---|---|---|---|---|---|
| zs_2b | avg | ok | 50.38 |  | 0.06 | 98.24 | 0.57 | 1.00 |
| zs_2b | avg4 | ok | 50.38 |  | 0.06 | 98.24 | 0.57 | 1.00 |
| m1_mix | avg | ok | 49.25 |  | 0.27 | 98.19 | 0.17 | 1.57 |
| m1_mix | avg4 | ok | 49.25 |  | 0.27 | 98.19 | 0.17 | 1.57 |
| nllb600_zs | avg | ok | 46.76 |  | 0.36 | 95.80 | 0.57 | 3.34 |
| nllb600_zs | avg4 | ok | 46.76 |  | 0.36 | 95.80 | 0.57 | 3.34 |
| nllb600_ft | avg | ok | 48.14 |  | 0.24 | 98.23 | 0.24 | 1.43 |
| nllb600_ft | avg4 | ok | 48.14 |  | 0.24 | 98.23 | 0.24 | 1.43 |
| m2_on_bare | avg | MISSING |  |  |  |  |  |  |
| m2_on_bare | avg4 | MISSING |  |  |  |  |  |  |
| m2_on_ft | avg | MISSING |  |  |  |  |  |  |
| m2_on_ft | avg4 | MISSING |  |  |  |  |  |  |
| m2_gated | avg | MISSING |  |  |  |  |  |  |
| m2_gated | avg4 | MISSING |  |  |  |  |  |  |

## tico19: deltas (avg4)

| kind | A | B | metric | lang | status | delta | ci95_low | ci95_high | p_two_sided |
|---|---|---|---|---|---|---|---|---|---|
| M2 | m2_on_bare | zs_2b | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_on_bare | zs_2b | ssa_comet | all | MISSING |  |  |  |  |
| M2 | m2_on_bare | m1_mix | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_on_bare | m1_mix | ssa_comet | all | MISSING |  |  |  |  |
| M2 | m2_on_ft | zs_2b | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_on_ft | zs_2b | ssa_comet | all | MISSING |  |  |  |  |
| M2 | m2_on_ft | m1_mix | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_on_ft | m1_mix | ssa_comet | all | MISSING |  |  |  |  |
| M2 | m2_gated | zs_2b | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_gated | zs_2b | ssa_comet | all | MISSING |  |  |  |  |
| M2 | m2_gated | m1_mix | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_gated | m1_mix | ssa_comet | all | MISSING |  |  |  |  |
| M2 | m2_on_bare | nllb600_zs | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_on_bare | nllb600_zs | ssa_comet | all | MISSING |  |  |  |  |
| M2 | m2_on_ft | nllb600_ft | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_on_ft | nllb600_ft | ssa_comet | all | MISSING |  |  |  |  |
| M2 | m2_gated | nllb600_ft | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_gated | nllb600_ft | ssa_comet | all | MISSING |  |  |  |  |
| context | m1_mix | zs_2b | chrfpp | avg4 | ok | -1.1300 | -1.5700 | -0.7200 | 0.0000 |
| context | m1_mix | zs_2b | ssa_comet | all | not computed (comet=False) |  |  |  |  |
| context | nllb600_ft | zs_2b | chrfpp | avg4 | ok | -2.2400 | -2.6800 | -1.7900 | 0.0000 |
| context | nllb600_ft | zs_2b | ssa_comet | all | not computed (comet=False) |  |  |  |  |
| context | nllb600_ft | nllb600_zs | chrfpp | avg4 | ok | 1.3900 | 0.8800 | 1.8900 | 0.0000 |
| context | nllb600_ft | nllb600_zs | ssa_comet | all | not computed (comet=False) |  |  |  |  |

## flores200: scores

| system | lang | status | chrfpp | ssa_comet | degenerate_% | qty_digits_% | qty_word_checked_% | qty_absent_% |
|---|---|---|---|---|---|---|---|---|
| zs_2b | avg | ok | 47.78 |  | 0.00 | 89.84 | 5.29 | 3.39 |
| zs_2b | avg4 | ok | 52.14 |  | 0.00 | 97.00 | 0.93 | 1.76 |
| m1_mix | avg | ok | 48.90 |  | 0.02 | 97.44 | 0.99 | 1.32 |
| m1_mix | avg4 | ok | 52.88 |  | 0.02 | 98.55 | 0.83 | 0.62 |
| nllb600_zs | avg | ok | 42.58 |  | 0.63 | 83.64 | 4.55 | 8.68 |
| nllb600_zs | avg4 | ok | 46.70 |  | 0.40 | 91.74 | 1.34 | 5.89 |
| nllb600_ft | avg | ok | 46.50 |  | 0.73 | 96.03 | 0.33 | 3.22 |
| nllb600_ft | avg4 | ok | 50.59 |  | 0.22 | 97.00 | 0.41 | 2.17 |
| m2_on_bare | avg | MISSING |  |  |  |  |  |  |
| m2_on_bare | avg4 | MISSING |  |  |  |  |  |  |
| m2_on_ft | avg | MISSING |  |  |  |  |  |  |
| m2_on_ft | avg4 | MISSING |  |  |  |  |  |  |
| m2_gated | avg | MISSING |  |  |  |  |  |  |
| m2_gated | avg4 | MISSING |  |  |  |  |  |  |

## flores200: deltas (avg4)

| kind | A | B | metric | lang | status | delta | ci95_low | ci95_high | p_two_sided |
|---|---|---|---|---|---|---|---|---|---|
| M2 | m2_on_bare | zs_2b | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_on_bare | zs_2b | ssa_comet | all | MISSING |  |  |  |  |
| M2 | m2_on_bare | m1_mix | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_on_bare | m1_mix | ssa_comet | all | MISSING |  |  |  |  |
| M2 | m2_on_ft | zs_2b | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_on_ft | zs_2b | ssa_comet | all | MISSING |  |  |  |  |
| M2 | m2_on_ft | m1_mix | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_on_ft | m1_mix | ssa_comet | all | MISSING |  |  |  |  |
| M2 | m2_gated | zs_2b | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_gated | zs_2b | ssa_comet | all | MISSING |  |  |  |  |
| M2 | m2_gated | m1_mix | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_gated | m1_mix | ssa_comet | all | MISSING |  |  |  |  |
| M2 | m2_on_bare | nllb600_zs | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_on_bare | nllb600_zs | ssa_comet | all | MISSING |  |  |  |  |
| M2 | m2_on_ft | nllb600_ft | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_on_ft | nllb600_ft | ssa_comet | all | MISSING |  |  |  |  |
| M2 | m2_gated | nllb600_ft | chrfpp | all | MISSING |  |  |  |  |
| M2 | m2_gated | nllb600_ft | ssa_comet | all | MISSING |  |  |  |  |
| context | m1_mix | zs_2b | chrfpp | avg4 | ok | 0.7300 | 0.4400 | 1.0000 | 0.0000 |
| context | m1_mix | zs_2b | ssa_comet | all | not computed (comet=False) |  |  |  |  |
| context | nllb600_ft | zs_2b | chrfpp | avg4 | ok | -1.5500 | -1.9000 | -1.2000 | 0.0000 |
| context | nllb600_ft | zs_2b | ssa_comet | all | not computed (comet=False) |  |  |  |  |
| context | nllb600_ft | nllb600_zs | chrfpp | avg4 | ok | 3.8800 | 3.4600 | 4.3000 | 0.0000 |
| context | nllb600_ft | nllb600_zs | ssa_comet | all | not computed (comet=False) |  |  |  |  |

## Edits against the draft

| dataset | system | draft | status |
|---|---|---|---|
| afridoc | m2_on_bare | nllb600_zs | MISSING |
| afridoc | m2_on_ft | nllb600_ft | MISSING |
| afridoc | m2_gated | nllb600_ft | MISSING |
| tico19 | m2_on_bare | nllb600_zs | MISSING |
| tico19 | m2_on_ft | nllb600_ft | MISSING |
| tico19 | m2_gated | nllb600_ft | MISSING |
| flores200 | m2_on_bare | nllb600_zs | MISSING |
| flores200 | m2_on_ft | nllb600_ft | MISSING |
| flores200 | m2_gated | nllb600_ft | MISSING |
