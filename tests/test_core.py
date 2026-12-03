"""Model indirmeden çalışan hızlı birim testleri:  python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from build_index import CAPS_TOPIC, HEADING, chunk_text, is_toc, prefixes, tr_title  # noqa: E402
from eval_answers import answer_numbers, score  # noqa: E402
from ood import fpr_at_tpr, knn_score  # noqa: E402
from rag import tokenize, tr_lower  # noqa: E402


def test_tr_lower_handles_dotted_and_dotless_i():
    assert tr_lower("IĞDIR İLİ") == "ığdır ili"
    assert tokenize("Kırmızı ÖRÜMCEK, İlaçlama!") == ["kırmızı", "örümcek", "ilaçlama"]


def test_heading_regex_matches_numbered_sections():
    m = HEADING.match("6.2.2 Domates Erken Yaprak Yanıklığı Hastalığı (Alternaria solani)")
    assert m and m.group(1) == "6.2.2"
    assert HEADING.match("12") is None
    assert HEADING.match("100 g/100 l su") is None


def test_chunk_text_respects_size_and_overlap():
    text = " ".join(f"Cümle {i} burada bitiyor." for i in range(300))
    chunks = chunk_text(text, size=300, overlap=50)
    assert len(chunks) > 5
    assert all(len(c) <= 320 for c in chunks)
    # üst üste binme: ardışık parçalar ortak metin paylaşır
    assert any(chunks[i][-30:].split()[-1] in chunks[i + 1] for i in range(len(chunks) - 1))


def test_toc_detection():
    toc = ["İÇİNDEKİLER", "1. Giriş", "10", "2. Yöntem", "12"]
    page = ["Domates mildiyösü serin ve nemli havalarda yayılır."] * 12
    assert is_toc(toc)
    assert not is_toc(page)


def test_e5_prefixes():
    assert prefixes("intfloat/multilingual-e5-small") == ("query: ", "passage: ")
    assert prefixes("BAAI/bge-m3") == ("", "")


def test_answer_numbers_ignores_list_markers_and_citations():
    ans = "1) Olası sorun [1]\n2) 100 ml/100 l su dozunda uygula [2]\n- Hasattan 7 gün önce kes [3]"
    assert answer_numbers(ans) == ["100", "100", "7"]


def test_score_flags_unsupported_numbers_and_invalid_citations():
    result = {"answer": "Dozu 250 g/100 l su [1].\nHasattan 14 gün önce kes [7].",
              "sources": [{"text": "250 g/100 l su dozunda, son ilaçlama ile hasat arası 7 gün.", "section": "Mildiyö", "doc_title": "Talimat", "pages": [3, 3]}]}
    s = score(result, [])
    assert s["unsupported_numbers"] == ["14"]
    assert s["invalid_citations"] == 1
    assert 0 < s["number_faithfulness"] < 1
    assert s["citation_rate"] == 1.0


def test_knn_score_and_self_exclusion():
    rng = np.random.default_rng(0)
    bank = rng.normal(size=(50, 8)).astype(np.float32)
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    with_self = knn_score(bank[:5], bank, k=3)
    without_self = knn_score(bank[:5], bank, k=3, exclude_self=True)
    assert np.all(with_self > without_self)  # kendisiyle eşleşme (1.0) atılınca skor düşer


def test_fpr_at_tpr():
    id_s = np.linspace(0.5, 1.0, 100)
    ood_s = np.linspace(0.0, 0.6, 100)
    fpr, thr = fpr_at_tpr(id_s, ood_s, tpr=0.95)
    assert 0.5 < thr < 0.55
    assert 0 < fpr < 0.3


def test_heading_ignores_measurements_and_tr_title():
    assert HEADING.match("2.0 mm çapa kadar ulaşabilir") is None
    assert HEADING.match("4.7 x1010 x216 adet spor/l") is None
    assert HEADING.match("4.2.1 İlaçlama zamanı")
    assert CAPS_TOPIC.match("DOMATES MİLDİYÖSÜ")
    assert tr_title("DOMATES MİLDİYÖSÜ") == "Domates Mildiyösü"
    assert tr_title("ISPANAK İLE IĞDIR") == "Ispanak İle Iğdır"


def test_pesticide_columns_and_crop_filter():
    import re as _re

    from extract_pesticides import CLASS_TOPICS, applies_to_tomato, assign, column_bounds
    # Açık alan tablosundaki başlık x konumları; doz sayısı başlığın solunda başlasa da doz sütununa düşmeli
    bounds = column_bounds({"active": 71, "formulation": 230, "dose": 329, "phi_days": 395, "moa": 491})
    row = assign([(71, "Azoxystrobin"), (122, "250"), (138, "g/l"), (250, "SC"), (326, "75"), (338, "ml"),
                  (423, "3"), (495, "11")], bounds)
    assert row == {"active": "Azoxystrobin 250 g/l", "formulation": "SC", "dose": "75 ml", "phi_days": "3", "moa": "11"}
    assert applies_to_tomato({"active": "X 10 g/l", "dose": "50 ml (biber, domates)"})
    assert not applies_to_tomato({"active": "X 10 g/l", "dose": "125 ml (hıyar)"})
    assert applies_to_tomato({"active": "X 10 g/l", "dose": "75 ml (sebze)"})
    assert _re.search(CLASS_TOPICS["late_blight"], "Domates Mildiyösü", _re.I)
    assert not _re.search(CLASS_TOPICS["late_blight"], "Kabakgillerde Mildiyö", _re.I)


def test_other_crop_filter_keeps_tomato_guideline():
    from rag import is_other_crop
    assert is_other_crop({"doc": "ortualti_entegre.pdf", "section": "7.2.11 Hıyar köşeli yaprak lekesi"})
    assert not is_other_crop({"doc": "ortualti_entegre.pdf", "section": "7.2.10 Domates ve biberde bakteriyel leke"})
    assert not is_other_crop({"doc": "acik_alan_domates_entegre.pdf", "section": "7.2.11 Hıyar mozaik virüsü"})


def test_citation_formats_and_setting_filter():
    from assistant import setting_excludes
    r = {"answer": "- Bitkileri imha et [1, 3].\n- Havalandır [2][4] ve sulamayı azalt.",
         "sources": [{"text": "x", "section": "", "doc_title": "T", "pages": [1, 1]}] * 3}
    s = score(r, [])
    assert s["citation_rate"] == 1.0 and s["invalid_citations"] == 1  # [4] yok
    assert answer_numbers("- Doz 100 ml [1, 2]") == ["100"]
    assert setting_excludes("açık alanda yetiştiriyorum") == ("ortualti_entegre.pdf",)
    assert setting_excludes("serada sorun var") == ("acik_alan_domates_entegre.pdf",)
    assert setting_excludes("yapraklar sarardı") == ()


def test_strip_annex_refs():
    from assistant import strip_annex_refs
    t = "- 8-10 gün arayla ilaçla [3]. (Ek 3’de kullanılacak bitki koruma ürünleri ve dozları verilmiştir [6])\n- Artıkları imha et [1]."
    out = strip_annex_refs(t)
    assert "Ek 3" not in out and "8-10 gün arayla ilaçla [3]." in out and "Artıkları imha et [1]." in out


def test_strip_annex_lines():
    from assistant import strip_annex_refs
    t = "**İlaçlama zamanı**\n*   İlk belirtide başla [2].\n*   Ek 3'teki bitki koruma ürünleri ve dozları kullanılmalıdır [1].\n**Ek 1 (İlaçlar)**"
    assert strip_annex_refs(t) == "**İlaçlama zamanı**\n*   İlk belirtide başla [2]."


def test_citation_support_prefers_correct_source():
    from eval_answers import citation_support
    src = [{"text": "Hastalıklı bitki artıkları tarladan uzaklaştırılmalı ve imha edilmelidir.", "section": "Mildiyö"},
           {"text": "Feromon tuzakları dekara dört adet asılmalıdır.", "section": "Domates güvesi"}]
    good = citation_support("- Hastalıklı bitki artıklarını tarladan uzaklaştır ve imha et [1].", src)
    bad = citation_support("- Hastalıklı bitki artıklarını tarladan uzaklaştır ve imha et [2].", src)
    assert good > 0.6 and bad < 0.2


def test_mentions_known_topic():
    from rag import mentions_known_topic
    assert mentions_known_topic("Mildiyöye karşı ne yapmalıyım?")
    assert mentions_known_topic("Tuta absoluta için tuzak")
    assert not mentions_known_topic("Yapraklarda küçük yuvarlak lekeler var, ortaları gri")
