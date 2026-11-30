import unicodedata
import pytest
import evaluate as ev

DRAFT = 50.0     # NLLB-ft draft's TICO-19 dev chrF++ (avg am/ha/sw/zu)


def ck(name, gate, chrfpp, comet):
    return {"name": name, "gate": gate, "chrfpp": chrfpp, "ssa_comet": comet}


def test_rule_file_is_the_agreed_rule():
    r = ev.load_m2_selection_rule()
    assert r["gate"]["split"] == "dev" and r["gate"]["langs"] == ["am", "ha", "sw", "zu"]
    assert r["gate"]["comparison"] == ">=" and r["primary"]["comet_tol"] == 0.005
    assert "tico19 test" in r["never_used_for_selection"]


def test_gate_then_afridoc_criterion():
    cks = [ck("c1", 49.9, 60.0, 0.600),     # best AFRIDOC chrF++ but fails the TICO gate
           ck("c2", 50.5, 57.0, 0.600),     # passes, best COMET
           ck("c3", 51.0, 58.0, 0.596),     # passes, COMET within 0.005 of c2 and higher chrF++ -> chosen
           ck("c4", 52.0, 59.0, 0.590)]     # passes, COMET too low
    chosen, flagged, t = ev.select_m2_checkpoint(cks, DRAFT)
    assert (chosen, flagged) == ("c3", False)
    assert t.set_index("name").loc[["c1", "c2", "c3", "c4"], "eligible"].tolist() == [False, True, True, False]


def test_equal_to_draft_passes():
    chosen, flagged, _ = ev.select_m2_checkpoint([ck("c1", 50.0, 55.0, 0.58), ck("c2", 49.99, 56.0, 0.59)], DRAFT)
    assert (chosen, flagged) == ("c1", False)


def test_fallback_when_nothing_passes():
    chosen, flagged, t = ev.select_m2_checkpoint([ck("c1", 48.0, 60.0, 0.61), ck("c2", 49.5, 55.0, 0.58)], DRAFT)
    assert (chosen, flagged) == ("c2", True) and not t.eligible.any()


def test_tico_dev_scores_normalises_and_refuses_test():
    units = [{"row_id": 0, "en": "x", "am": "ሰላም", "ha": "sannu", "sw": "habari", "zu": "sawubona"},
             {"row_id": 1, "en": "y", "am": "አመሰግናለሁ", "ha": "nagode", "sw": "asante", "zu": "ngiyabonga"}]
    outs = [{"row_id": u["row_id"], "trg": l, "hypothesis": unicodedata.normalize("NFD", u[l]) + "  "} for u in units for l in ("am", "ha", "sw", "zu")]
    s = ev.tico_dev_scores(outs, units, split="dev")
    assert s["avg"] == 100.0 and s["n"] == 8
    with pytest.raises(ValueError):
        ev.tico_dev_scores(outs, units, split="test")
