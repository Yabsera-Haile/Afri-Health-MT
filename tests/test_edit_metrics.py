import evaluate as ev


def recs(texts, lang="sw"):
    return [{"row_id": i, "trg": lang, "hypothesis": t} for i, t in enumerate(texts)]


def test_unchanged_small_edit_and_rewrite():
    drafts = recs(["watu wanne walikufa jana", "chanjo inapatikana bure", "dawa hii ni salama kwa watoto"])
    outs = recs(["watu  wanne walikufa jana",                   # whitespace only -> unchanged
                 "chanjo inapatikana bila malipo",              # small edit
                 "serikali imetangaza mpango mpya wa afya"])    # rewrite
    t = ev.edit_metrics(drafts, outs, langs=["sw"]).set_index("lang")
    assert t.loc["sw", "n"] == 3
    assert abs(t.loc["sw", "unchanged_%"] - 33.33) < 0.01
    assert abs(t.loc["sw", "large_rewrite_%"] - 33.33) < 0.01
    assert t.loc["sw", "ter_median"] > 0 and t.loc["sw", "chrfpp_vs_draft_median"] < 100


def test_all_unchanged_and_unmatched_rows_ignored():
    drafts = recs(["a b c", "d e f"])
    outs = recs(["a b c", "d e f"]) + [{"row_id": 9, "trg": "sw", "hypothesis": "x"}]
    t = ev.edit_metrics(drafts, outs, langs=["sw"]).set_index("lang")
    assert t.loc["all", "n"] == 2 and t.loc["all", "unchanged_%"] == 100.0
    assert t.loc["all", "ter_mean"] == 0.0 and t.loc["all", "chrfpp_vs_draft_mean"] == 100.0


def test_draft_reference_closeness():
    r = [{"split": "train", "draft_system": "bare", "trg": "sw", "chrfpp": c, "identical": c == 100.0}
         for c in (100.0, 85.0, 79.9, 40.0)]
    t = ev.draft_reference_closeness(r).set_index("lang")
    assert t.loc["sw", "draft_ref_chrfpp_ge_80_%"] == 50.0 and t.loc["sw", "identical_%"] == 25.0


def test_identical_output_rate():
    import evaluate as ev
    new = [{"id": "tico19-test-sent-0-en-am", "row_id": 0, "trg": "am", "hypothesis": "a"},
           {"id": "tico19-test-sent-1-en-am", "row_id": 1, "trg": "am", "hypothesis": "b"},
           {"id": "tico19-test-sent-0-en-sw", "row_id": 0, "trg": "sw", "hypothesis": "c"}]
    old = [{"id": "sent-0-en-am", "row_id": 0, "trg": "am", "hypothesis": "a"},
           {"id": "sent-1-en-am", "row_id": 1, "trg": "am", "hypothesis": "x"},
           {"id": "sent-0-en-sw", "row_id": 0, "trg": "sw", "hypothesis": "c"}]
    t = ev.identical_output_rate(new, old).set_index("lang")
    assert t.loc["am", "identical"] == 1 and t.loc["am", "n"] == 2
    assert t.loc["all", "identical_%"] == 66.67 and "ha" not in t.index
