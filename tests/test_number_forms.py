import evaluate as ev


def labels(src, hyp, lang):
    return [(x["value"], x["label"]) for x in ev.number_forms(src, hyp, lang, None)]


def test_yoruba_words_with_value_check():
    assert labels("4 types, 12 groups, 78 in total", "Oríṣi mẹ́rin, ẹgbẹ́ méjìlá, méjìdínlọ́gọ́rin lápapọ̀", "yo") == \
        [("4", "word_checked"), ("12", "word_checked"), ("78", "word_checked")]


def test_yoruba_hyphenated_subtractive_and_ambiguous_word():
    assert labels("25 people", "márùn-ún-dín-lọ́gbọ̀n ènìyàn", "yo") == [("25", "word_checked")]
    assert labels("for 5 days", "oògùn fún ọjọ́ àrùn", "yo") == [("5", "absent")]      # àrùn = disease


def test_digits_first_then_words_then_unchecked():
    assert labels("In 2020, 45% of people", "Ní ọdún 2020, ìdá márùndínláàádọ́ta nínú ọgọ́rùn-ún", "yo") == \
        [("2020", "digits"), ("45", "word_checked")]
    assert labels("1,500 people", "ẹgbẹ̀rún kan ó lé ẹ̀ẹ́dẹ́gbẹ̀ta ènìyàn", "yo") == [("1500", "word_unchecked")]


def test_other_languages():
    assert labels("25 people and 3 children", "watu ishirini na watano na watoto watatu", "sw") == \
        [("25", "word_checked"), ("3", "word_checked")]
    assert labels("19 cases, 40% of 1,000", "mutane ashirin babu ɗaya, kashi 40 cikin ɗari na dubu", "ha") == \
        [("19", "word_checked"), ("40", "digits"), ("1000", "word_checked")]
    assert labels("15 people and 300 cases, 20% coverage", "አሥራ አምስት ሰዎች፣ ሦስት መቶ ጉዳዮች፣ 20 በመቶ", "am") == \
        [("15", "word_checked"), ("300", "word_checked"), ("20", "digits")]
    assert labels("8 people and 20 houses", "abantu abayisishiyagalombili nezindlu ezingamashumi amabili", "zu") == \
        [("8", "word_checked"), ("20", "word_checked")]
    assert labels("very big, 100 people", "kakhulu omkhulu abantu abayikhulu", "zu") == [("100", "word_checked")]


# ----------------------------------------------------------------------------- full number audit (align_numbers)
def status(src, out, lang, hit_limit=False):
    return [(r["value"], r["cls"], r["status"]) for r in ev.align_numbers(src, out, lang, hit_limit)[0]]


def test_audit_yoruba_word():
    assert status("4 people", "ènìyàn mẹ́rin", "yo") == [(4.0, "quantity", "word_form")]


def test_audit_amharic_ethiopian_calendar_year():
    assert status("In 2020 the plan", "በ2012 ዓ.ም. እቅዱ", "am") == [(2020.0, "year", "calendar_converted")]
    assert status("14 cases", "፲፬ ጉዳዮች", "am") == [(14.0, "quantity", "ethiopic")]


def test_audit_decimal_comma_is_preserved():
    assert status("about 2.5 litres", "karibu lita 2,5", "sw") == [(2.5, "quantity", "exact")]       # = old digit check
    assert status("about 2.5 litres", "karibu lita 2.50", "sw") == [(2.5, "quantity", "format_variant")]


def test_audit_scale_words():
    assert status("2 million people", "watu milioni 2", "sw") == [(2.0, "quantity", "exact")]
    assert status("2 million people", "watu 2,000,000", "sw") == [(2.0, "quantity", "scale_variant")]
    assert status("2,000,000 people", "watu milioni 2", "sw") == [(2000000.0, "quantity", "scale_variant")]


def test_audit_wrong_value_and_added():
    rows, added = ev.align_numbers("40 children", "yara 35 da 7", "ha")
    assert [r["status"] for r in rows] == ["wrong_value"] and [a["value"] for a in added] == [7.0]


def test_audit_truncated_tail():
    assert status("first 10 days, then 20 days and 30 more", "kwanza siku 10, kisha kisha kisha", "sw", hit_limit=True) == \
        [(10.0, "quantity", "exact"), (20.0, "quantity", "truncated"), (30.0, "quantity", "truncated")]
    assert status("then 20 days", "kisha", "sw", hit_limit=False) == [(20.0, "quantity", "missing")]


def test_audit_identifier_is_not_a_quantity():
    assert status("COVID-19 cases rose by 15%", "amacala e-COVID-19 akhuphuke ngo-15%", "zu") == \
        [(19.0, "identifier", "exact"), (15.0, "quantity", "exact")]


def test_audit_source_words_and_ranges():
    m = ev.extract_numbers("10-15 people in 2024-25, one of them, two million", "en", source=True)
    assert [(x["value"], x["cls"]) for x in m] == [(10.0, "quantity"), (15.0, "quantity"), (2024.0, "year"), (2025.0, "year"),
                                                   (1.0, "source_word"), (2000000.0, "source_word")]
    assert m[0]["range_id"] == m[1]["range_id"] is not None


def test_audit_amharic_calendar_markers():
    assert status("In 2020 the plan", "በ2020 እቅዱ", "am") == [(2020.0, "year", "exact")]
    assert status("In 2020 the plan", "በእ.ኤ.አ. 2020 እቅዱ", "am") == [(2020.0, "year", "exact")]
    assert status("In 2020 the plan", "በ2012 ዓ.ም. እቅዱ", "am") == [(2020.0, "year", "calendar_converted")]
    assert status("In 2021 the plan", "በ2014 ዓ.ም እቅዱ", "am") == [(2021.0, "year", "calendar_converted")]
    assert status("In 2020 the plan", "በ2020 ዓ.ም. እቅዱ", "am") == [(2020.0, "year", "calendar_error")]
    assert status("In 2020 the plan", "በ2012 እቅዱ", "am") == [(2020.0, "year", "calendar_converted_unmarked")]
    assert status("In 2020 the plan", "በእ.ኤ.አ. 2012 እቅዱ", "am") == [(2020.0, "year", "wrong_value")]


def test_unmarked_is_neither_preserved_nor_error():
    assert "calendar_converted_unmarked" not in ev.PRESERVED_STATUSES and "calendar_converted_unmarked" not in ev.ERROR_STATUSES
    assert "calendar_error" in ev.ERROR_STATUSES
