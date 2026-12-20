"""Fine-tuning delta analysis for the paper: cache checks, merged table, sentence deltas, concentration, tags."""
import numpy as np
import pandas as pd
import pytest

import evaluate as ev


def _det(lang, row, hyp, ref="r", src="s", **kw):
    d = {"lang": lang, "row_id": row, "hypothesis": hyp, "reference": ref, "source": src, "ssa_comet": 0.5,
         "chrfpp": 50.0, "lid": "swh_Latn", "lid_ref": "swh_Latn", "hit_limit": False, "degenerate": False,
         "repetition": False, "length_ratio": 1.0}
    return d | kw


# ----------------------------------------------------------------------------- cache checks
def test_check_cached_details_passes_and_stops():
    outs = [{"id": f"sent-{i}-en-sw", "row_id": i, "trg": "sw", "hypothesis": h} for i, h in enumerate(["a b c", "d e f"])]
    det = [_det("sw", i, o["hypothesis"], ref=o["hypothesis"], ssa_comet=0.6) for i, o in enumerate(outs)]
    res = ev.check_cached_details(det, outs, ["sw"], published={"sw": {"chrfpp": 100.0, "ssa_comet": 0.6}})
    assert res[0]["chrfpp"] == 100.0 and res[0]["ssa_comet"] == 0.6
    bad = [dict(det[0], hypothesis="x"), det[1]]
    with pytest.raises(ValueError, match="1 differ"):
        ev.check_cached_details(bad, outs, ["sw"])
    with pytest.raises(ValueError, match="1 missing"):
        ev.check_cached_details(det[:1], outs, ["sw"])
    with pytest.raises(ValueError, match="SSA-COMET 0.6 vs published"):
        ev.check_cached_details(det, outs, ["sw"], published={"sw": {"chrfpp": 100.0, "ssa_comet": 0.6003}})
    with pytest.raises(ValueError, match="lack"):
        ev.check_cached_details([{k: v for k, v in d.items() if k != "lid_ref"} for d in det], outs, ["sw"])


# ----------------------------------------------------------------------------- merged table
def _fake_set(langs, n=40, groups=8):
    rng = np.random.default_rng(0)
    units = [{"en": f"source {i}", **{l: f"ref {l} {i} word" for l in langs}} for i in range(n)]
    outputs, details = {}, {}
    for sys, good in (("ft", True), ("zs", False), ("ft2", False), ("zs2", False)):
        o, d = [], []
        for l in langs:
            for i in range(n):
                h = units[i][l] if good else f"other {i}"
                o.append({"id": f"sent-{i}-en-{l}", "row_id": i, "trg": l, "hypothesis": h})
                d.append(_det(l, i, h, ref=units[i][l], ssa_comet=float(0.8 if good else 0.5 + rng.normal(0, 0.01))))
        outputs[sys], details[sys] = o, d
    return units, [i % groups for i in range(n)], outputs, details


def test_finetune_significance_holm_family_and_avg4():
    sets, outputs, details = {}, {}, {}
    for ds, langs in (("afridoc", ["am", "yo"]), ("tico19", ["am"])):
        units, groups, o, d = _fake_set(langs)
        sets[ds] = {"units": units, "langs": langs, "groups": groups}
        for s in o:
            outputs[ds, s], details[ds, s] = o[s], d[s]
    pairs = [("ft", "zs"), ("ft2", "zs2")]
    sig = ev.finetune_significance(sets, outputs, details, pairs=pairs, shared=("am",), n=200)
    a = sig[(sig.dataset == "afridoc") & (sig.metric == "chrfpp")]
    assert sorted(a.lang.unique()) == ["am", "avg", "avg4", "yo"]
    assert a.in_holm_family.all() and len(a) == 8                    # 2 pairs x (2 langs + avg + avg4)
    ft = a[a.A == "ft"].set_index("lang")
    assert ft.loc["am", "delta"] > 0 and ft.loc["am", "significant"]
    assert ft.loc["avg4", "A_score"] == ft.loc["am", "A_score"]       # avg over the shared language only
    assert (a.p_holm >= a.p_two_sided).all()
    t = sig[(sig.dataset == "tico19") & (sig.metric == "ssa_comet")]
    assert set(t[~t.in_holm_family].lang) == {"avg4"}               # avg4 == avg where all languages are shared
    tt = t.set_index(["A", "lang"])
    assert tt.loc[("ft", "avg4"), "p_holm"] == tt.loc[("ft", "avg"), "p_holm"]
    assert set(sig.resampling) == {"documents (8)"}

    table = ev.merged_finetune_table(sig, pairs)
    zs = table[(table.system == "zs") & (table.dataset == "afridoc") & (table.metric == "chrfpp") & (table.lang == "am")]
    assert len(zs) == 1 and not zs.fine_tuned.iloc[0] and pd.isna(zs.delta.iloc[0])
    tex = ev.finetune_table_latex(table, langs=("am", "ha", "yo"), datasets=("afridoc", "tico19"),
                                  systems=("zs", "ft"))
    assert tex.startswith("\\begin{table*}") and "$^\\dagger$" in tex and "(+" in tex
    tico_row = [l for l in tex.splitlines() if l.startswith("TICO-19") and "chrF" not in l][0]
    assert tico_row.count("--") == 2                                  # ha and yo missing in TICO
    assert "\\textbf{chrF++}" in tex and "\\textbf{SSA-COMET}" in tex


def test_tex_num_signs():
    assert ev._tex_num(-2.04, 1, True) == "$-$2.0"
    assert ev._tex_num(0.04, 1, True) == "0.0"                    # rounds to zero: no sign
    assert ev._tex_num(-0.0004, 3, True) == "0.000"                  # no negative zero
    assert ev._tex_num(0.6123, 3) == "0.612"


# ----------------------------------------------------------------------------- sentence deltas
def test_sentence_deltas_identical_and_missing_metric():
    ft = [_det("am", 0, "a  b", ssa_comet=0.7, chrfpp=60.0), _det("am", 1, "c", ssa_comet=0.4, chrfpp=30.0)]
    base = [_det("am", 0, "a b", ssa_comet=0.7, chrfpp=60.0), _det("am", 1, "d", ssa_comet=0.5, chrfpp=40.0)]
    d = ev.sentence_deltas(ft, base, groups=["g0", "g1"])
    assert set(d.metric) == {"ssa_comet", "chrfpp"}                  # no QE in these details
    s = d[d.metric == "ssa_comet"].set_index("row_id")
    assert s.loc[0, "identical"] and not s.loc[1, "identical"]
    assert s.loc[1, "delta"] == pytest.approx(-0.1) and s.loc[1, "group"] == "g1"
    with pytest.raises(ValueError):
        ev.sentence_deltas(ft, base[:1])


def test_delta_concentration():
    d = [-10.0, -1.0] + [0.0] * 18                                    # n=20 -> k=1 worst, trim 1 per tail
    c = ev.delta_concentration(d)
    assert c["worst_k"] == 1
    assert c["worst_share_of_loss"] == pytest.approx(10 / 11)
    assert c["worst_share_if_uniform"] == pytest.approx(0.5)          # 1 of 2 negative sentences
    assert c["mean_without_worst"] == pytest.approx(-1 / 19)
    assert c["trimmed_mean"] == pytest.approx(-1 / 18)


def _deltas(values, identical=None, metric="ssa_comet", groups=None):
    return pd.DataFrame({"lang": "am", "row_id": range(len(values)), "metric": metric, "delta": values,
                         "ft": 0.0, "base": 0.0,
                         "identical": identical if identical is not None else [v == 0 for v in values],
                         "group": groups if groups is not None else [None] * len(values)})


def test_delta_summary_verdicts():
    # concentrated: 5 big losses, the other 95 changed but within the unchanged band
    conc = [-1.0] * 5 + [0.001, -0.001] * 47 + [0.001]
    r = ev.delta_summary(_deltas(conc, identical=[False] * 100), n=100).iloc[0]
    assert r.verdict == "concentrated" and r.worst_share_of_loss == pytest.approx(5 / 5.047, abs=1e-3)
    assert r.mean_without_worst == pytest.approx(np.mean(sorted(conc)[5:]), abs=1e-4)
    # broad: 80 identical outputs (delta 0), 20 changed, all slightly worse -> overall median 0, changed median < 0
    broad = [0.0] * 80 + [-0.02] * 20
    r = ev.delta_summary(_deltas(broad), n=100).iloc[0]
    assert r["median"] == 0 and r.median_changed == -0.02 and r.verdict == "broad"
    assert r["identical_%"] == 80 and r.n_changed == 20 and r["worse_changed_%"] == 100
    # no decrease
    assert ev.delta_summary(_deltas([0.01] * 10, identical=[False] * 10), n=50).iloc[0].verdict == "no decrease"
    # mixed: median inside the band but the worst 5% carry little of the loss
    mixed = [-0.004] * 60 + [0.004] * 40
    assert ev.delta_summary(_deltas(mixed, identical=[False] * 100), n=50).iloc[0].verdict == "mixed"
    # chrF++ band is 0.5; grouped interval contains the mean
    r = ev.delta_summary(_deltas([-1.0, 0.2, -0.3, 0.0] * 10, identical=[False] * 40, metric="chrfpp",
                                 groups=[i // 4 for i in range(40)]), n=200).iloc[0]
    assert r.ci95_low <= r["mean"] <= r.ci95_high and r["unchanged_%"] == 75     # 0.2, -0.3 and 0 are within 0.5


# ----------------------------------------------------------------------------- tags
def test_untranslated_english():
    src = "Take paracetamol with water daily."
    assert ev.untranslated_english(src, "Chukua paracetamol na water daily.", "Chukua paracetamol na maji kila siku.") \
        == ["daily", "water"]
    assert ev.untranslated_english("Take the drug", "Ọmọ take drug", "Ọmọ oogun") == ["drug", "take"]
    assert ev.untranslated_english("To be", "to be", "") == []        # words shorter than 3 letters ignored


def test_sentence_tags_and_number_changes():
    base_rows = [{"lang": "am", "row_id": 1, "k": 0, "cls": "quantity", "status": "exact"},
                 {"lang": "am", "row_id": 1, "k": 1, "cls": "year", "status": "missing"}]
    ft_rows = [{"lang": "am", "row_id": 1, "k": 0, "cls": "quantity", "status": "wrong_value"},
               {"lang": "am", "row_id": 1, "k": 1, "cls": "year", "status": "missing"}]   # already an error in base
    nc = ev.number_changes_by_sentence(ft_rows, base_rows)
    assert nc == {("am", 1): ["quantity exact->wrong_value"]}
    d = _det("am", 1, "x", lid="tir_Ethi", lid_ref="amh_Ethi", length_ratio=0.4, hit_limit=True)
    assert ev.sentence_tags(d, nc[("am", 1)]) == ["loop_or_limit", "truncation", "wrong_language", "number_change"]
    assert ev.sentence_tags(_det("sw", 0, "y", lid="swc_Latn", lid_ref="swc_Latn")) == ["lexical_terminology"]
    eng = _det("sw", 0, "please wash your hands", src="Please wash your hands", ref="Tafadhali nawa mikono")
    assert ev.sentence_tags(eng) == ["untranslated_english"]


def test_worst_examples_and_counts():
    ft = [_det("am", i, f"ft {i}", ssa_comet=0.5 - 0.1 * i) for i in range(4)]
    ft[3] = dict(ft[3], hit_limit=True)
    base = [_det("am", i, f"base {i}", ssa_comet=0.5) for i in range(4)]
    base[3] = dict(base[3], hit_limit=True)
    d = ev.sentence_deltas(ft, base, groups=[0, 0, 1, 1])
    w = ev.worst_examples(d, ft, base, k=2)
    assert list(w.row_id) == [3, 2] and list(w["rank"]) == [1, 2]
    assert w.iloc[0].primary_tag == "loop_or_limit" and w.iloc[0].new_tags == ""     # base looped too
    assert w.iloc[1].primary_tag == "lexical_terminology"
    assert {"hyp_ft", "source", "group"} <= set(w.columns) <= set(w.columns) | set(ev.WORST_PRIVATE_COLUMNS)
    pub = w.drop(columns=list(ev.WORST_PRIVATE_COLUMNS))
    assert not {"source", "reference", "hyp_ft", "hyp_base"} & set(pub.columns)
    c = ev.worst_tag_counts(w.assign(dataset="afridoc", A="m1_mix", B="zs_2b")).iloc[0]
    assert c.n == 2 and c.primary_loop_or_limit == 1 and c.primary_lexical_terminology == 1 and c.any_new_with_ft == 0


# ----------------------------------------------------------------------------- precision, appendix, reference QE
def test_full_precision_rounds_once():
    det_a = [_det("am", i, "x", ssa_comet=0.582454) for i in range(4)]   # TICO TranslatePsy zu
    det_b = [_det("am", i, "y", ssa_comet=0.5) for i in range(4)]
    full = ev.segment_bootstrap_langs(det_a, det_b, [0, 0, 1, 1], "ssa_comet", ["am"], n=50, digits=None)
    assert full.loc["am", "A_ssa_comet"] == pytest.approx(0.582454)
    assert ev._tex_num(full.loc["am", "A_ssa_comet"], 3) == "0.582"            # one rounding
    old = ev.segment_bootstrap_langs(det_a, det_b, [0, 0, 1, 1], "ssa_comet", ["am"], n=50)
    assert old.loc["am", "A_ssa_comet"] == 0.5825                           # default unchanged (4 decimals)
    assert ev._tex_num(55.845649, 1) == "55.8"


def test_delta_appendix_latex():
    s = pd.concat([
        ev.delta_summary(_deltas([-0.02] * 15 + [0.01] * 5, identical=[False] * 20), n=50).assign(dataset="tico19", A="m1_mix", B="zs_2b"),
        ev.delta_summary(_deltas([0.03] * 20, identical=[False] * 20), n=50).assign(dataset="afridoc", A="nllb600_ft", B="nllb600_zs"),
    ], ignore_index=True)
    tex = ev.delta_appendix_latex(s, "ssa_comet")
    assert tex.startswith("\\begin{table*}") and "\\label{tab:ft-deltas-ssa-comet}" in tex
    assert tex.index("TP-FT (M1) $-$ TranslatePsy") < tex.index("NLLB-FT $-$ NLLB-600M")    # TP block first
    row = [l for l in tex.splitlines() if l.startswith("TICO-19")][0]
    assert "$-$0.0125 [" in row and "75.0 / 25.0" in row and "broad" in row and "$-$0.0200" in row
    assert [l for l in tex.splitlines() if l.startswith("AfriDoc-MT")][0].endswith("no decrease \\\\")


def test_reference_qe_table():
    ref = [{"lang": "am", "row_id": i, "ssa_comet_qe": 0.50} for i in range(4)]
    det = {"zs_2b": [_det("am", i, "x", ssa_comet_qe=0.60) for i in range(4)],
           "m1_mix": [_det("am", i, "x", ssa_comet_qe=0.56) for i in range(4)]}
    long, wide = ev.reference_qe_table(ref, det, [0, 0, 1, 1], pairs=[("m1_mix", "zs_2b")], langs=["am"], n=50)
    w = wide.set_index("lang")
    assert w.loc["am", "reference"] == pytest.approx(0.5) and w.loc["am", "zs_2b"] == pytest.approx(0.6)
    assert w.loc["am", "gap_closed_m1_mix"] == pytest.approx(0.4)          # 0.04 of the 0.10 gap closed
    l = long.set_index(["system", "lang"])
    assert l.loc[("m1_mix", "am"), "system_minus_reference"] == pytest.approx(0.06)


def test_delta_appendix_latex_single_pair_identical_column():
    s = ev.delta_summary(_deltas([-0.02] * 15 + [0.0] * 5), n=50).assign(dataset="tico19", A="m1_mix", B="zs_2b")
    tex = ev.delta_appendix_latex(s, "ssa_comet", pairs=[("m1_mix", "zs_2b")], digits=3, pct_digits=0, identical=True,
                                  size="\\small", label="tab:deltas")
    assert "\\small" in tex and "\\begin{tabular}{llrrrrrrl}" in tex and "\\textbf{" not in tex   # no pair header
    row = [l for l in tex.splitlines() if l.startswith("TICO-19")][0]
    assert row.startswith("TICO-19 & am & 25 & $-$0.015 [") and "100 / 0" in row and row.endswith("broad \\\\")
