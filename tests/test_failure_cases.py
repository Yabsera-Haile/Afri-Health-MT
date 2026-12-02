import evaluate as ev


def test_failure_cases():
    units = [{"en": "Give 5 mg in 2020.", "sw": "Toa mg 5 mwaka 2020."},
             {"en": "Wash your hands.", "sw": "Nawa mikono."}]
    outs = {"a": [{"row_id": 0, "trg": "sw", "hypothesis": "Toa mg 7 mwaka 2020."},
                  {"row_id": 1, "trg": "sw", "hypothesis": "na na na na na na na na na na na na na"}],
            "b": [{"row_id": 0, "trg": "sw", "hypothesis": "Toa mg 7 mwaka 2020."},
                  {"row_id": 1, "trg": "sw", "hypothesis": "Wash your hands."}]}
    rows, segs = [], []
    for s, o in outs.items():
        r_, g_ = ev.number_audit_details(o, units, ["sw"], "t", s)
        rows += r_; segs += g_
    details = {s: [{"lang": "sw", "row_id": o["row_id"], "source": units[o["row_id"]]["en"],
                    "reference": units[o["row_id"]]["sw"], "hypothesis": o["hypothesis"], "chrfpp": 1.0,
                    "empty": False, "degenerate": ev.is_degenerate(o["hypothesis"]),
                    "lid": "eng_Latn" if o["hypothesis"].startswith("Wash") else "swh_Latn", "lid_prob": 0.9}
                   for o in v] for s, v in outs.items()}
    cases, counts = ev.failure_cases(details, rows, segs)
    got = {(r.system, r.row_id, r.failure) for r in cases.itertuples()}
    assert ("a", 1, "degenerate") in got and ("b", 1, "wrong_lang") in got
    assert ("a", 0, "wrong_value") in got and ("b", 0, "wrong_value") in got
    wv = cases[cases.failure == "wrong_value"]
    assert set(wv.n_systems_failing) == {2} and wv.detail.iloc[0] == "5 -> 7"
    assert wv.output.iloc[0] == "Toa mg 7 mwaka 2020." and wv.source.iloc[0] == units[0]["en"]
    assert "source" not in counts.columns
    assert counts.set_index("system").loc["a", "degenerate"] == 1
