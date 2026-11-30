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
