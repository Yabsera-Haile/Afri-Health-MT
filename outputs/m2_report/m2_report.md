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

| system | lang | status | chrfpp | ssa_comet | degenerate_% | qty_exact_% | qty_preserved_% | qty_wrong_value_% | qty_missing_% |
|---|---|---|---|---|---|---|---|---|---|
| zs_2b | avg | ok | 52.47 |  | 0.07 | 86.73 | 95.94 | 1.98 | 2.05 |
| zs_2b | avg4 | ok | 56.18 |  | 0.08 | 94.65 | 97.26 | 1.12 | 1.58 |
| m1_mix | avg | ok | 57.54 |  | 0.10 | 97.84 | 98.85 | 0.22 | 0.76 |
| m1_mix | avg4 | ok | 59.03 |  | 0.11 | 97.88 | 98.74 | 0.27 | 0.76 |
| nllb600_zs | avg | ok | 46.78 |  | 1.26 | 78.88 | 84.79 | 7.77 | 6.04 |
| nllb600_zs | avg4 | ok | 50.33 |  | 0.49 | 86.74 | 88.94 | 5.44 | 5.35 |
| nllb600_ft | avg | ok | 55.98 |  | 0.38 | 94.96 | 95.97 | 1.73 | 2.20 |
| nllb600_ft | avg4 | ok | 57.58 |  | 0.11 | 95.86 | 96.67 | 1.48 | 1.84 |
| m2_on_bare | avg | MISSING |  |  |  |  |  |  |  |
| m2_on_bare | avg4 | MISSING |  |  |  |  |  |  |  |
| m2_on_ft | avg | MISSING |  |  |  |  |  |  |  |
| m2_on_ft | avg4 | MISSING |  |  |  |  |  |  |  |
| m2_gated | avg | MISSING |  |  |  |  |  |  |  |
| m2_gated | avg4 | MISSING |  |  |  |  |  |  |  |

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

| system | lang | status | chrfpp | ssa_comet | degenerate_% | qty_exact_% | qty_preserved_% | qty_wrong_value_% | qty_missing_% |
|---|---|---|---|---|---|---|---|---|---|
| zs_2b | avg | ok | 50.38 |  | 0.06 | 98.16 | 98.78 | 0.43 | 0.60 |
| zs_2b | avg4 | ok | 50.38 |  | 0.06 | 98.16 | 98.78 | 0.43 | 0.60 |
| m1_mix | avg | ok | 49.25 |  | 0.27 | 98.09 | 98.33 | 0.19 | 0.31 |
| m1_mix | avg4 | ok | 49.25 |  | 0.27 | 98.09 | 98.33 | 0.19 | 0.31 |
| nllb600_zs | avg | ok | 46.76 |  | 0.36 | 95.71 | 96.33 | 1.24 | 2.10 |
| nllb600_zs | avg4 | ok | 46.76 |  | 0.36 | 95.71 | 96.33 | 1.24 | 2.10 |
| nllb600_ft | avg | ok | 48.14 |  | 0.24 | 98.16 | 98.42 | 0.38 | 1.05 |
| nllb600_ft | avg4 | ok | 48.14 |  | 0.24 | 98.16 | 98.42 | 0.38 | 1.05 |
| m2_on_bare | avg | MISSING |  |  |  |  |  |  |  |
| m2_on_bare | avg4 | MISSING |  |  |  |  |  |  |  |
| m2_on_ft | avg | MISSING |  |  |  |  |  |  |  |
| m2_on_ft | avg4 | MISSING |  |  |  |  |  |  |  |
| m2_gated | avg | MISSING |  |  |  |  |  |  |  |
| m2_gated | avg4 | MISSING |  |  |  |  |  |  |  |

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

| system | lang | status | chrfpp | ssa_comet | degenerate_% | qty_exact_% | qty_preserved_% | qty_wrong_value_% | qty_missing_% |
|---|---|---|---|---|---|---|---|---|---|
| zs_2b | avg | ok | 47.78 |  | 0.00 | 89.80 | 96.77 | 1.58 | 1.66 |
| zs_2b | avg4 | ok | 52.14 |  | 0.00 | 97.00 | 98.55 | 0.31 | 1.14 |
| m1_mix | avg | ok | 48.90 |  | 0.02 | 97.43 | 99.42 | 0.17 | 0.41 |
| m1_mix | avg4 | ok | 52.88 |  | 0.02 | 98.55 | 99.69 | 0.00 | 0.31 |
| nllb600_zs | avg | ok | 42.58 |  | 0.63 | 83.57 | 89.88 | 4.06 | 5.48 |
| nllb600_zs | avg4 | ok | 46.70 |  | 0.40 | 91.70 | 93.68 | 1.24 | 4.77 |
| nllb600_ft | avg | ok | 46.50 |  | 0.73 | 96.02 | 97.68 | 0.49 | 1.49 |
| nllb600_ft | avg4 | ok | 50.59 |  | 0.22 | 96.99 | 98.14 | 0.52 | 1.14 |
| m2_on_bare | avg | MISSING |  |  |  |  |  |  |  |
| m2_on_bare | avg4 | MISSING |  |  |  |  |  |  |  |
| m2_on_ft | avg | MISSING |  |  |  |  |  |  |  |
| m2_on_ft | avg4 | MISSING |  |  |  |  |  |  |  |
| m2_gated | avg | MISSING |  |  |  |  |  |  |  |
| m2_gated | avg4 | MISSING |  |  |  |  |  |  |  |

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
