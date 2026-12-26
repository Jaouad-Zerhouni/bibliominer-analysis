"""The keyword analyses read one language, English, and only the keywords
the authors wrote; the number of languages is a key figure."""
import pandas as pd

from bibliominer_analysis import Corpus
from bibliominer_analysis.io.language import is_english, split_title


def _corpus():
    rows = [
        {"Title": "Neural network models", "Year": "2024", "EID": "e1",
         "Abstract": "Neural network models with attention layers and training.",
         "Author Keywords": "neural networks; attention", "Index Keywords": "Deep neural networks",
         "Language of Original Document": "English", "Authors": "1:Verda V."},
        {"Title": "Attention mechanisms; [Mécanismes d'attention]", "Year": "2023", "EID": "e2",
         "Author Keywords": "attention; réseaux de neurones",
         "Language of Original Document": "French", "Authors": "1:Rossi M."},
        {"Title": "Defect prediction; [缺陷预测]", "Year": "2022", "EID": "e3",
         "Author Keywords": "软件缺陷; training", "Index Keywords": "Software defects",
         "Language of Original Document": "Chinese", "Authors": "1:Li W."},
        {"Title": "Training", "Year": "2022", "EID": "e4", "Author Keywords": "training; Paracetamol",
         "Language of Original Document": "English; Spanish", "Authors": "1:Ruiz P."},
    ]
    return Corpus.from_dataframe(pd.DataFrame(rows))


def test_the_english_title_is_read_and_the_original_kept_apart():
    assert split_title("A; [B]") == ("A", "B")
    assert split_title("No original") == ("No original", "")
    c = _corpus()
    docs = c.documents.set_index("eid")
    assert docs.loc["e2", "title"] == "Attention mechanisms"
    assert docs.loc["e2", "title_original"] == "Mécanismes d'attention"


def test_index_keywords_are_never_read():
    kw = _corpus().keywords
    assert set(kw["kind"]) == {"author"}
    assert not {"Deep neural networks", "Software defects"} & set(kw["keyword"])


def test_keywords_in_another_language_are_set_aside_and_counted():
    c = _corpus()
    words = set(c.keywords["keyword"])
    assert "réseaux de neurones" not in words and "软件缺陷" not in words
    # A rare English word stays: the corpus simply did not write it elsewhere.
    assert {"attention", "Paracetamol", "training"} <= words
    aside = c.keywords_set_aside()
    assert set(aside["keyword"]) == {"réseaux de neurones", "软件缺陷"}
    assert c.main_information()["keywords_set_aside"] == 2


def test_the_number_of_languages_counts_each_language_of_a_document():
    c = _corpus()
    assert c.language_breakdown() == {"English": 2, "Chinese": 1, "French": 1, "Spanish": 1}
    info = c.main_information()
    assert info["languages"] == 4 and "keywords_index" not in info


def test_a_filtered_corpus_keeps_what_was_decided_on_the_whole():
    c = _corpus()
    sub = c.filter(years=[2023])
    assert set(sub.keywords["keyword"]) == {"attention"}
    assert set(sub.keywords_set_aside()["keyword"]) == {"réseaux de neurones"}


def test_only_plainly_foreign_keywords_are_judged_foreign():
    vocab = {"neural", "network", "model"}
    assert not is_english("réseaux de neurones", vocab)
    assert not is_english("продовольственная безопасность", vocab)
    assert is_english("YOLACT", vocab) and is_english("δ13C", vocab)
    assert is_english("neural model", vocab)


def _bilingual():
    rows = [
        {"Title": "Parabolic trough collector design", "Year": "2024", "EID": "e1",
         "Abstract": "A concrete shell collector with a drive system and filigree structure.",
         "Author Keywords": "parabolic trough collector; concrete shell",
         "Language of Original Document": "English", "Authors": "1:A B."},
        {"Title": "Konzeptionierung eines Parabolrinnenkollektors", "Year": "2023", "EID": "e2",
         "Abstract": "Parabolrinnen sind etabliert. The concrete shell collector is presented.",
         "Author Keywords": "Hochleistungsbeton; Schale; filigranes Tragwerk; concrete shell",
         "Language of Original Document": "German", "Authors": "1:C D."},
        {"Title": "Paracetamol in collector water", "Year": "2023", "EID": "e3",
         "Author Keywords": "Paracetamol; collector", "Language of Original Document": "Spanish",
         "Authors": "1:E F."},
    ]
    return Corpus.from_dataframe(pd.DataFrame(rows))


def test_a_document_writing_keywords_in_its_language_loses_its_single_unknown_words():
    c = _bilingual()
    kept = set(c.keywords.loc[c.keywords["eid"] == "e2", "keyword"])
    assert kept == {"concrete shell"}
    # Another document's single rare word is not judged by that one.
    assert "Paracetamol" in set(c.keywords["keyword"])


def test_the_text_of_a_foreign_document_is_read_in_its_english_part_only():
    from bibliominer_analysis.metrics.text import _per_document
    terms = _per_document(_bilingual(), "both", 1)["e2"]
    assert {"concrete", "shell", "collector"} <= terms
    assert not {"parabolrinnen", "etabliert", "konzeptionierung"} & terms


def test_a_document_losing_every_keyword_is_reported():
    c = _corpus()
    lost = c.documents_without_english_keywords()
    # e3 keeps "training"; e2 keeps "attention": nobody loses all of them.
    assert lost.empty
    rows = [{"Title": "Neural networks", "Year": "2024", "EID": "a", "Author Keywords": "neural networks",
             "Abstract": "Neural network models.", "Language of Original Document": "English",
             "Authors": "1:A B."},
            {"Title": "Redes neuronales; [Redes neuronales]", "Year": "2024", "EID": "b",
             "Author Keywords": "aprendizaje automático; redes neuronales profundas",
             "Language of Original Document": "Spanish", "Authors": "1:C D."}]
    c = Corpus.from_dataframe(pd.DataFrame(rows))
    assert list(c.documents_without_english_keywords()["eid"]) == ["b"]
    info = c.main_information()
    assert info["documents_without_english_keywords"] == 1
    assert info["documents_without_english_keywords_list"] == [
        {"title": "Redes neuronales", "language": "Spanish"}]


def test_index_keywords_are_refused():
    """The database's index keywords are not read: asking for them says so."""
    import pandas as pd
    import pytest
    from bibliominer_analysis.io.language import keyword_table
    table = pd.DataFrame({"eid": ["e1", "e2"], "keyword": ["a", "b"],
                          "kind": ["author", "index"]})
    with pytest.raises(ValueError, match="Index keywords"):
        keyword_table(table, "index")
    with pytest.raises(ValueError, match="Unknown keyword kind"):
        keyword_table(table, "other")
    assert list(keyword_table(table, "all")["keyword"]) == ["a"]
    assert list(keyword_table(table, "author")["keyword"]) == ["a"]
