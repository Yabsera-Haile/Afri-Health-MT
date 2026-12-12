"""M2 Step 4 session B: editor output splitting, behaviour, number changes, gate, engine rule, stop rule."""
import pandas as pd
import pytest

import evaluate as ev
import prepare_health_data as pdata


def _recs(sources, drafts, refs, lang="sw", dataset="afridoc", doc=0, checks=None):
    return [{"dataset": dataset, "split": "validation", "draft_system": "ft_full", "trg": lang, "doc_id": doc,
             "position_in_doc": i, "row_id": i, "fold": None, "source": s, "draft": d, "reference": r,
             "hit_limit": False, "degenerate": False, "checks_failed": (checks or {}).get(i, [])}
            for i, (s, d, r) in enumerate(zip(sources, drafts, refs))]


def _gen(chunk, text, hit_limit=False, stopped=True):
    return {"id": chunk["id"], "dataset": chunk["dataset"], "trg": chunk["trg"], "n_sentences": chunk["n_sentences"],
            "engine": "test", "output": text, "n_gen_tokens": len(text), "stopped": stopped, "hit_limit": hit_limit}


def test_split_numbered_valid_and_raw():
    assert ev.split_numbered("1. a b\n2. c\n\n3. d", 3) == (["a b", "c", "d"], True)
    assert ev.split_numbered("1. a\n3. c", 2) == (["a c", ""], False)          # wrong numbers -> raw
    assert ev.split_numbered("1. a\n2. b\n3. c", 2) == (["a b c", ""], False)  # too many lines
    assert ev.split_numbered("a\nb", 2) == (["a b", ""], False)               # no numbering
    assert ev.split_numbered("", 2) == (["", ""], False)
    assert ev.split_numbered("1. 2020 was hard", 1) == (["2020 was hard"], True)


def test_sentence_outputs_behaviour_and_raw_scoring():
    recs = _recs(["One.", "Two.", "Three."], ["Moja.", "Mbili.", "Tatu."], ["Moja.", "Mbili.", "Tatu!"])
    (c,) = pdata.editor_chunks(recs)
    draft = ev.draft_sentence_outputs(recs)
    # copy of the draft
    g = [_gen(c, "1. Moja.\n2. Mbili.\n3. Tatu.")]
    edit = ev.editor_sentence_outputs([c], g)
    assert [o["hypothesis"] for o in edit] == ["Moja.", "Mbili.", "Tatu."] and all(o["numbering_ok"] for o in edit)
    assert [o["id"] for o in edit] == [o["id"] for o in draft] == ["sent-0-en-sw", "sent-1-en-sw", "sent-2-en-sw"]
    b = ev.editor_behaviour([c], g, edit, draft).set_index(["dataset", "lang"])
    assert b.loc[("all", "all"), "identical_to_draft_%"] == 100.0 and b.loc[("all", "all"), "chrfpp_vs_draft_mean"] == 100.0
    # numbering lost: all text on sentence 1, the rest empty; counted as changed and as a mismatch
    g2 = [_gen(c, "Moja. Mbili. Tatu!", hit_limit=True, stopped=False)]
    edit2 = ev.editor_sentence_outputs([c], g2)
    assert [o["hypothesis"] for o in edit2] == ["Moja. Mbili. Tatu!", "", ""] and not edit2[0]["numbering_ok"]
    b2 = ev.editor_behaviour([c], g2, edit2, draft).set_index(["dataset", "lang"]).loc[("afridoc", "sw")]
    assert b2["identical_to_draft_%"] == 0.0 and b2["numbering_mismatch_%"] == 100.0
    assert b2["stopped_%"] == 0.0 and b2["hit_limit_%"] == 100.0


def test_number_changes_introduced_and_fixed():
    recs = _recs(["Give 25 mg.", "In 2019, 40 cases."], ["Toa 25 mg.", "Mwaka 2019, kesi 41."],
                 ["Toa 25 mg.", "Mwaka 2019, kesi 40."])
    draft = ev.draft_sentence_outputs(recs)
    edit = [dict(draft[0], hypothesis="Toa 52 mg."), dict(draft[1], hypothesis="Mwaka 2019, kesi 40.")]
    nd, ne = ev.number_status_rows(draft, recs), ev.number_status_rows(edit, recs)
    t = ev.number_changes(nd, ne).set_index(["dataset", "lang", "cls"])
    allq = t.loc[("afridoc", "all", "quantity")]
    assert allq["introduced"] == 1 and allq["fixed"] == 1          # 25 -> 52 introduced, 41 -> 40 fixed
    assert allq["draft_wrong_value_%"] == allq["edit_wrong_value_%"] == 50.0


def test_gate_and_edit_only_flagged():
    srcs = ["Give 25 mg.", "Rest.", "Drink water."]
    recs = (_recs(srcs, ["Toa 25 mg.", "Pumzika.", "Kunywa maji."], srcs, doc=0)
            + [dict(r, doc_id=1, row_id=r["row_id"] + 3, position_in_doc=r["position_in_doc"])
               for r in _recs(srcs, ["Toa 25 mg.", "Pumzika.", "Kunywa maji."], srcs, checks={1: ["bad_length"]})])
    c0, c1 = pdata.editor_chunks(recs)
    draft = ev.draft_sentence_outputs(recs)
    gens = {"ok": "1. Toa 25 mg.\n2. Pumzika sasa.\n3. Kunywa maji.",
            "num": "1. Toa 52 mg.\n2. Pumzika.\n3. Kunywa maji.",
            "raw": "Toa 25 mg. Pumzika. Kunywa maji."}
    expect = {  # (chunk, edit text) -> (gate, edit_only_flagged, edit_failed)
        (0, "ok"): ("edit", "draft", ""), (0, "num"): ("fallback", "draft", "number_error"),
        (0, "raw"): ("fallback", "draft", "numbering"),
        (1, "ok"): ("edit", "edit", ""), (1, "num"): ("flag", "flag", "number_error"), (1, "raw"): ("flag", "flag", "numbering")}
    for (ci, kind), (gate, eof, failed) in expect.items():
        c = (c0, c1)[ci]
        g = [_gen(c, gens[kind])]
        edit = ev.editor_sentence_outputs([c], g)
        dr = [o for o in draft if o["row_id"] in c["row_ids"]]
        rc = [r for r in recs if r["row_id"] in c["row_ids"]]
        dec, outs = ev.editor_gate([c], g, edit, dr, rc, ev.number_status_rows(edit, rc), ev.number_status_rows(dr, rc))
        d = dec.iloc[0]
        assert (d.gate, d.edit_only_flagged, d.edit_failed) == (gate, eof, failed), (ci, kind)
        want = [o["hypothesis"] for o in (edit if gate == "edit" else dr)]
        assert [o["hypothesis"] for o in outs["gate"]] == want
    r = ev.gate_rates(dec)
    assert set(r.columns) >= {"gate_fallback_%", "gate_flag_%", "eof_edit_%", "edit_number_error_%"}


def test_engine_match_and_choice():
    recs = _recs(["A.", "B.", "C."], ["a.", "b.", "c."], ["a.", "b.", "c."])
    (c,) = pdata.editor_chunks(recs)
    a = [_gen(c, "1. x y z\n2. b.\n3. c.")]
    b = [_gen(c, "1. x y w\n2. b.\n3. c.")]
    m = ev.engine_match(a, b, [c])
    assert m["identical_%"] == pytest.approx(66.67) and m["chunks_identical_%"] == 0.0 and m["mean_chrfpp"] < 100
    assert ev.choose_engine(100, 40, {"identical_%": 70.0, "mean_chrfpp": 95.0})[0] == "vllm"
    assert ev.choose_engine(100, 60, {"identical_%": 99.0, "mean_chrfpp": 99.0})[0] == "transformers"   # 1.67x
    assert ev.choose_engine(100, 10, {"identical_%": 69.9, "mean_chrfpp": 99.0})[0] == "transformers"
    assert ev.choose_engine(100, 10, {"identical_%": 90.0, "mean_chrfpp": 94.9})[0] == "transformers"


def test_rows_from_vllm_decode_and_flags():
    class Tok:
        eos_token_id, unk_token_id = 2, 0
        def convert_tokens_to_ids(self, s): return 0
        def decode(self, ids, skip_special_tokens=True): return "".join(chr(i) for i in ids if i > 2)
    ex = [{"id": "c1", "dataset": "afridoc", "trg": "sw", "n_sentences": 1},
          {"id": "c2", "dataset": "afridoc", "trg": "sw", "n_sentences": 1}]
    res = {"outputs": [{"id": "c1", "token_ids": [ord("h"), ord("i"), 2], "finish_reason": "stop"},
                       {"id": "c2", "token_ids": [ord("x")] * 4, "finish_reason": "length"}]}
    r = ev.editor_rows_from_vllm(ex, res, {"sw": 4}, Tok())
    assert (r[0]["output"], r[0]["stopped"], r[0]["hit_limit"]) == ("hi", True, False)
    assert (r[1]["stopped"], r[1]["hit_limit"]) == (False, True)


def test_dev_scores_and_continue_rule():
    refs = {("sw", i): t for i, t in enumerate(["moja mbili", "tatu nne", "tano sita", "saba nane"])}
    draft = [{"trg": "sw", "row_id": i, "hypothesis": h} for i, h in enumerate(["moja", "tatu", "tano", "saba"])]
    edit = [{"trg": "sw", "row_id": i, "hypothesis": refs[("sw", i)]} for i in range(4)]
    comet = {"draft": {k: 0.5 for k in refs}, "edit": {k: 0.7 for k in refs}}
    t = ev.editor_dev_scores({"draft": draft, "edit": edit}, refs, comet).set_index(["system", "lang"])
    assert t.loc[("edit", "all"), "chrfpp"] == 100.0 and t.loc[("draft", "avg"), "ssa_comet"] == 0.5
    nums = lambda bad: [{"dataset": "afridoc", "lang": "sw", "row_id": i, "k": 0, "cls": "quantity",
                         "status": "wrong_value" if i in bad else "exact"} for i in range(4)]
    clusters = {k: k[1] // 2 for k in refs}                       # 2 documents
    dec = lambda fb: pd.DataFrame({"gate": ["fallback"] * fb + ["edit"] * (10 - fb)})
    ok, tab = ev.continue_rule_check(edit, draft, refs, comet["edit"], comet["draft"], nums({1, 2}), nums({1}),
                                     nums({1}), dec(2), clusters, n=50)
    t = tab.set_index(["metric", "system"])
    assert ok and t.loc[("gate_fallback_%", "gated"), "value"] == 20.0     # 20% = the cap, passes
    assert t.loc[("wrong_value_%", "raw"), "decides"] == False and t.loc[("wrong_value_%", "raw"), "delta"] == 25.0
    ok2, tab2 = ev.continue_rule_check(edit, draft, refs, comet["edit"], comet["draft"], nums({1}), nums({1}),
                                       nums({1, 2}), dec(3), clusters, n=50)
    assert not ok2 and tab2[tab2.decides].set_index("metric").passes.to_dict() == {
        "chrfpp": True, "ssa_comet": True, "wrong_value_%": False, "gate_fallback_%": False}
    iv = ev.paired_dev_bootstrap(edit, draft, refs, comet["edit"], comet["draft"], clusters, n=50).set_index("metric")
    assert iv.loc["chrfpp_all", "clusters"] == 2 and iv.loc["ssa_comet", "delta"] == 0.2
    assert ev.paired_dev_bootstrap(edit, draft, refs, comet["edit"], comet["draft"], None, n=50).clusters.iloc[0] == 4


def test_comet_triples_dedup_and_cache(tmp_path, monkeypatch):
    calls = []
    def fake(srcs, hyps, refs, model_name=None, **kw):
        calls.append(len(hyps))
        return {"system": 0.0, "segments": [len(h) / 10 for h in hyps]}
    monkeypatch.setattr(ev, "comet_scores", fake)
    p = str(tmp_path / "c.json")
    s = ev.comet_triples([("a", "xy", "r"), ("a", "xy ", "r"), ("b", "xyz", "r")], cache_path=p)
    assert s == [0.2, 0.2, 0.3] and calls == [2]                 # duplicate (after norm) scored once
    s2 = ev.comet_triples([("b", "xyz", "r"), ("c", "q", "r")], cache_path=p)
    assert s2 == [0.3, 0.1] and calls == [2, 1]                  # cached triple not rescored
