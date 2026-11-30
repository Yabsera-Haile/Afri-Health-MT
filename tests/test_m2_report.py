import os
import evaluate as ev


def _write(path, rows):
    ev.save_outputs(rows, str(path))
    return str(path)


def test_report_marks_missing_systems_and_writes_files(tmp_path):
    sents = {"sw": ["watu wanne walikufa jana", "chanjo inapatikana bure kwa watoto 5", "dawa hii ni salama"],
             "zu": ["abantu abane bashonile izolo", "umgomo uyatholakala mahhala", "lo muthi uphephile"]}
    units = [{"row_id": i, "en": e, "sw": sents["sw"][i], "zu": sents["zu"][i]}
             for i, e in enumerate(["four people died yesterday", "the vaccine is free for 5 children", "this medicine is safe"])]
    out = lambda name, f: _write(tmp_path / f"{name}.jsonl", [{"id": f"sent-{u['row_id']}-en-{l}", "row_id": u["row_id"], "trg": l,
                                                               "hypothesis": f(u[l]), "hit_limit": False}
                                                              for u in units for l in ("sw", "zu")])
    paths = {"zs_2b": out("zs", lambda t: t), "m1_mix": out("m1", lambda t: t + " sana"),
             "nllb600_zs": out("bare", lambda t: t.split()[0]), "nllb600_ft": out("ft", lambda t: t),
             "m2_on_ft": out("m2", lambda t: t)}
    sets = {"toy": {"units": units, "langs": ["sw", "zu"], "groups": ["d1", "d1", "d2"], "outputs": paths, "comet_dataset": None}}
    r = ev.m2_report(sets, str(tmp_path / "report"), comet=False, n=50)
    for f in ("m2_report_scores.csv", "m2_report_deltas.csv", "m2_report_edits.csv", "m2_report.md"):
        assert os.path.exists(tmp_path / "report" / f)
    s = r["scores"].set_index(["system", "lang"])
    assert s.loc[("m2_on_bare", "avg4"), "status"] == "MISSING"
    assert s.loc[("m2_on_ft", "avg4"), "chrfpp"] == 100.0 and s.loc[("m2_gated", "avg4"), "status"] == "ok"
    d = r["deltas"]
    assert (d[(d.A == "m2_on_bare")].status == "MISSING").all()
    ok = d[(d.A == "m2_on_ft") & (d.B == "nllb600_ft") & (d.metric == "chrfpp") & (d.lang == "avg4")]
    assert len(ok) == 1 and ok.delta.iloc[0] == 0.0
    e = r["edits"].set_index(["system", "lang"])
    assert e.loc[("m2_on_ft", "all"), "unchanged_%"] == 100.0
