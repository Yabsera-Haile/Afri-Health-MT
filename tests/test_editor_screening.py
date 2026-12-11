import math

import pandas as pd
import pytest

import evaluate as ev
import prepare_health_data as pdata


class CharTok:
    """Character-level stand-in for a HF tokenizer (chat template: <role>content</s>\\n)."""
    bos_token_id, eos_token_id = 1, 2

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) + 10 for c in text]}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i - 10) for i in ids if i >= 10)

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False):
        s = "".join(f"<{m['role']}>{m['content']}</s>\n" for m in msgs)
        return s + ("<assistant>" if add_generation_prompt else "")


def _records(doc_lens, lang="sw", split="validation", dataset="afridoc", system="ft_full"):
    recs, row = [], 0
    for doc, n in enumerate(doc_lens):
        for pos in reversed(range(n)):                     # out of order on purpose
            recs.append({"dataset": dataset, "split": split, "draft_system": system, "trg": lang, "doc_id": doc,
                         "position_in_doc": pos, "row_id": row, "fold": None,
                         "source": f"Src {doc}.{pos}\n two", "draft": f"Drf {doc}.{pos}", "reference": f"Ref {doc}.{pos}"})
            row += 1
    return recs


def test_chunk_sizes():
    for n in range(1, 80):
        s = pdata.chunk_sizes(n)
        assert sum(s) == n and max(s) <= 5
        assert n < 3 or min(s) >= 3
    assert pdata.chunk_sizes(11) == [4, 4, 3] and pdata.chunk_sizes(2) == [2]


def test_editor_chunks_order_and_ids():
    ch = pdata.editor_chunks(_records([7, 2]) + _records([7], system="bare"))
    ft = [c for c in ch if c["draft_system"] == "ft_full"]
    assert [c["n_sentences"] for c in ft] == [4, 3, 2]
    assert ft[0]["reference"] == [f"Ref 0.{p}" for p in range(4)]          # document order
    assert len({c["id"] for c in ch}) == len(ch)                             # ft and bare chunks differ


def test_sample_probe_chunks_deterministic_and_refuses_test():
    ch = pdata.editor_chunks(_records([5] * 40) + _records([5] * 40, lang="am"))
    a = pdata.sample_probe_chunks(ch, n_per_lang=10)
    b = pdata.sample_probe_chunks(list(reversed(ch)), n_per_lang=10)
    assert [c["id"] for c in a] == [c["id"] for c in b] and len(a) == 20
    with pytest.raises(ValueError):
        pdata.sample_probe_chunks(pdata.editor_chunks(_records([5], split="test")))


def test_editor_prompt_and_tokenize():
    c = pdata.editor_chunks(_records([3]))[0]
    chat = pdata.editor_prompt(c, "chat", with_draft=True)
    assert "Draft Swahili:\n1. Drf 0.0" in chat["prompt"][1]["content"]
    assert "1. Src 0.0 two" in chat["prompt"][1]["content"]                 # newline inside a sentence removed
    assert chat["target"] == "1. Ref 0.0\n2. Ref 0.1\n3. Ref 0.2"
    assert "Drf" not in pdata.editor_prompt(c, "chat", with_draft=False)["prompt"][1]["content"]
    plain = pdata.editor_prompt(c, "plain", with_draft=True)
    assert plain["prompt"].endswith("Corrected Swahili translation:\n")

    tok = CharTok()
    t = pdata.tokenize_editor(chat, tok)
    n_p, n_t = t["n_prompt"], t["n_target"]
    assert n_t == len(chat["target"]) and t["roundtrip_ok"]
    assert tok.decode(t["input_ids"][n_p:n_p + n_t]) == chat["target"]
    assert tok.decode(t["input_ids"][n_p + n_t:]) == "</s>\n"                 # end of turn learned, not scored
    assert t["labels"][:n_p] == [-100] * n_p and t["labels"][n_p:] == t["input_ids"][n_p:]
    tp = pdata.tokenize_editor(plain, tok)
    assert tp["input_ids"][0] == tok.bos_token_id and tp["input_ids"][-1] == tok.eos_token_id
    with pytest.raises(ValueError):
        pdata.tokenize_editor(chat, tok, max_len=10)


def _probe_rows():
    """model m1: bpc 1.0 with draft everywhere, 2.0 without; m2: 1.5 with, 1.6 without (ignores the draft)."""
    rows = []
    for m, w, wo in (("m1", 1.0, 2.0), ("m2", 1.5, 1.6)):
        for ds, langs in (("afridoc", ["am", "sw"]), ("tico19", ["am"])):
            for lang in langs:
                for i in range(4):
                    for wd, b in ((True, w), (False, wo)):
                        chars = 100 + 10 * i
                        rows.append({"model": m, "id": f"{ds}-{lang}-{i}", "dataset": ds, "lang": lang,
                                     "with_draft": wd, "n_target": chars // 2, "chars": chars,
                                     "nll_nats": b * chars * math.log(2), "roundtrip_ok": True})
    return rows


def test_probe_summary_and_bootstrap():
    per_lang, head = ev.probe_summary(_probe_rows())
    h = head.set_index("model")
    assert h.loc["m1", "bpc_with_draft"] == pytest.approx(1.0) and h.loc["m1", "bpc_without_draft"] == pytest.approx(2.0)
    assert h.loc["m1", "gap_rel"] == pytest.approx(0.5) and not h.loc["m1", "flag_ignores_draft"]
    assert h.loc["m2", "gap_rel"] == pytest.approx(0.0625) and h.loc["m2", "flag_ignores_draft"]
    assert set(per_lang.lang) == {"am", "sw"} and len(per_lang) == 6
    b = ev.probe_bootstrap(_probe_rows(), "m1", "m2", n=200)
    assert b["delta_bpc"] == pytest.approx(-0.5) and b["p_two_sided"] == 0


def test_choose_editor_rules():
    head = pd.DataFrame([{"model": "qwen", "bpc_with_draft": 1.010, "gap_rel": 0.3, "flag_ignores_draft": False},
                         {"model": "gemma", "bpc_with_draft": 1.000, "gap_rel": 0.05, "flag_ignores_draft": True},
                         {"model": "big", "bpc_with_draft": 0.900, "gap_rel": 0.3, "flag_ignores_draft": False}])
    params = {"qwen": 4.2e9, "gemma": 3.9e9, "big": 9e9}
    r = ev.choose_editor(head, {"qwen": 10, "gemma": 12, "big": 40}, ["qwen", "gemma", "big"], params)
    assert r["choice"] == "gemma" and r["flags"] == ["gemma"]               # big over budget; tie -> smaller
    r = ev.choose_editor(head, {"qwen": 10, "gemma": 12, "big": 40}, ["qwen", "gemma"], params | {"gemma": 5e9})
    assert r["choice"] == "qwen"                                             # within 0.02 -> smaller wins


def test_cost_projections():
    t = ev.project_step4_cost(8800, 30.0, eff_batch=64, overhead_h=0.0, sel_target_tokens=360000,
                              sec_per_gen_token=0.01, comet_h_per_checkpoint=0.0, checkpoints=(2,))
    assert t.iloc[0]["hours"] == pytest.approx(138 * 30 / 3600, abs=0.01)
    assert t.iloc[1]["hours"] == pytest.approx(2.0)
    s, toks = ev.project_step5_cost({("afridoc", "am"): 100}, {("afridoc", "am"): 36.0}, 1.0)
    assert toks == 3600 and s.iloc[0]["hours"] == 1.0 and s.iloc[1]["hours"] == "2.5-5.0"
    s, _ = ev.project_step5_cost({("afridoc", "am"): 100}, {("afridoc", "am"): 36.0}, 1.0, units_per_hour=2.4, gpu="L4")
    assert list(s.units) == [2.4, 2.0, 4.0] and list(s.hours) == [1.0, 1.0, 1.0]           # measured on L4: no slowdown


def test_build_editor_records_drops_shared_chunks_and_reports_copy_share():
    recs = _records([10, 4], split="train", system="ft_crossfit")          # chunks: doc0 [5, 5], doc1 [4]
    for r in recs:
        r["fold"] = "A"
        r["shared_across_folds"] = False
        if r["doc_id"] == 1:
            r["draft"] = r["reference"]                                    # doc1 chunk: draft == reference
    shared_row = next(r for r in recs if r["doc_id"] == 0 and r["position_in_doc"] == 7)
    shared_row["shared_across_folds"] = True                               # in doc0's second chunk
    kept, rep = pdata.build_editor_records(recs, folds={"row_fold": ["A"] * len(recs)})
    allr = rep[rep.lang == "all"].iloc[0]
    assert len(kept) == 2 and allr["chunks"] == 3 and allr["chunks_removed"] == 1
    assert allr["shared_rows"] == 1 and allr["rows_removed"] == 5 and allr["rows_kept"] == 9
    assert allr["draft_identical_%"] == 50.0 and allr["draft_chrfpp_ge_90_%"] == 50.0
    assert all(shared_row["row_id"] not in c["row_ids"] for c in kept)
    with pytest.raises(ValueError):                                        # disagreeing shared set
        pdata.build_editor_records(recs, shared=set())
    with pytest.raises(ValueError):                                        # not ft_crossfit train
        pdata.build_editor_records(_records([4]))
    with pytest.raises(ValueError):                                        # fold mismatch
        pdata.build_editor_records(recs, folds={"row_fold": ["B"] * len(recs)})


def test_editor_dev_bpc_and_shortlist():
    rows = []
    for m, nll in (("step40", 2.0), ("step80", 1.0), ("step115", 1.5)):
        for ds, langs in (("afridoc", ("am", "sw")), ("tico19", ("am",))):
            for lang in langs:
                rows.append({"model": m, "id": f"{ds}-{lang}", "dataset": ds, "lang": lang, "with_draft": True,
                             "nll_nats": nll * math.log(2) * 10, "chars": 10, "n_target": 5})
                rows.append(rows[-1] | {"with_draft": False, "nll_nats": 99.0})       # ignored
    per, head = ev.editor_dev_bpc(rows)
    assert list(head.model) == ["step80", "step115", "step40"] and head.iloc[0]["bpc"] == 1.0
    assert ev.shortlist_checkpoints(head, "step115") == ["step80", "step115"]
    assert ev.shortlist_checkpoints(head, "step80") == ["step80"]
