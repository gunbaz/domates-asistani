"""Entegre Mücadele Teknik Talimatlarının ilaç eklerini (etken madde / doz / hasat aralığı tablosu)
yapılandırılmış veriye çevirir.

Neden: Düz metin çıkarımında tablo hücreleri ayrı satırlara dağılıyor ve doz yanlış satıra kayabiliyor.
Asistan ilaç ve doz bilgisini dil modelinden DEĞİL, bu tablodan alır.

Yöntem: Kelimeler sayfa koordinatlarıyla alınır; x konumuna göre sütuna, y konumuna göre satıra yerleştirilir.
  - Sütun sınırları tablo başlığındaki ("Aktif madde", "Formulasyon", "Doz", "Son ilaçlama", "Etki") x konumlarından
  - Çok satıra taşan etken madde adları önceki satıra eklenir
  - Sayfadaki "TAGEM" filigranının harfleri yazı boyutundan ayıklanır

Çıktı: data/pesticides.json

Kullanım:
    python scripts/extract_pesticides.py
"""
import json
import re
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "data" / "docs"
OUT = ROOT / "data" / "pesticides.json"

SOURCES = {
    "acik_alan_domates_entegre.pdf": "Açık Alan Domates Entegre Mücadele Teknik Talimatı",
    "ortualti_entegre.pdf": "Örtüaltı Entegre Mücadele Teknik Talimatı",
}
FIELDS = ["active", "formulation", "dose", "phi_days", "moa"]
HEADER_KEYS = {"Aktif": "active", "Formulasyon": "formulation", "Formülasyon": "formulation", "Doz": "dose",
               "Son": "phi_days", "Etki": "moa"}
ANNEX_START = re.compile(r"Tavsiye Edilen Bitki Koruma Ürünleri|kullanılacak bitki koruma ürünleri", re.I)
ANNEX_END = re.compile(r"Herbisitlerin Etkili Olduğu|^TEŞEKKÜR|^KAYNAKLAR", re.I)
NUMBERED_TOPIC = re.compile(r"^\d+\.\s*(.+?)\s+(Mücadelesinde|ile Mücadelede|Mücadelesi|Karşı Kullanılan).*$", re.I)
FOOTNOTE_CONT = re.compile(r"mekanizma|sütununda|rakama|seçilmesine|gösterilmelidir|farklı harf|^alan farklı", re.I)
SUBTOPIC = re.compile(r"^Domates(te)?\s.*\(.*", re.I)
NOT_TOMATO = "(biber|hıyar|patlıcan|kabak|kavun|karpuz|fasulye|marul|çilek)"
OTHER_CROP_TOPIC = re.compile(r"kabakgil|hıyar|kavun|karpuz|fasulye", re.I)

# Teşhis sınıfı -> tablodaki konu adlarını yakalayan desen
CLASS_TOPICS = {
    "late_blight": r"domates\s*mildiy",
    "early_blight": r"erken yaprak yan|alternaria",
    "leaf_mold": r"yaprak küf",
    "septoria_leaf_spot": r"septor",
    "bacterial_spot": r"bakteriyel (leke|benek)",
    "spider_mites": r"kırmızı\s*örümce",
    "target_spot": r"hedef leke|corynespora",
    "yellow_leaf_curl_virus": r"beyaz\s*sinek|sarı yaprak kıvırcık",  # virüsün ilacı yok; vektör beyazsinek
    "mosaic_virus": r"mozaik",
}


def page_lines(page, min_size=6.0, max_size=16.0):
    """Sayfadaki kelimeleri (filigran hariç) y'ye göre satırlara grupla."""
    words = []
    for b in page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            for s in ln["spans"]:
                if not (min_size <= s["size"] <= max_size):
                    continue  # filigran harfleri çok büyük puntolu
                x0, y0 = s["bbox"][0], s["bbox"][1]
                # span içindeki kelimeleri yaklaşık x konumlarıyla böl
                text = s["text"]
                if not text.strip():
                    continue
                width = (s["bbox"][2] - x0) / max(len(text), 1)
                for w in re.finditer(r"\S+", text):
                    words.append((x0 + w.start() * width, y0, w.group()))
    words.sort(key=lambda w: (round(w[1]), w[0]))
    lines, cur, cur_y = [], [], None
    for x, y, t in words:
        if cur_y is None or abs(y - cur_y) > 3:
            if cur:
                lines.append((cur_y, sorted(cur)))
            cur, cur_y = [], y
        cur.append((x, t))
    if cur:
        lines.append((cur_y, sorted(cur)))
    return lines


def column_bounds(hx):
    """Başlık kelimelerinin x konumlarından sütun başlangıçları. Değerler başlığın altında ortalanmış olabildiği için
    doz sütunu formülasyon ile doz başlıklarının ortasından başlar."""
    b = {"active": 0.0}
    if "formulation" in hx:
        b["formulation"] = hx["formulation"] - 15
    if "dose" in hx:
        b["dose"] = (hx.get("formulation", hx["dose"] - 100) + hx["dose"]) / 2
    if "phi_days" in hx:
        b["phi_days"] = hx["phi_days"] - 8
    if "moa" in hx:
        b["moa"] = hx["moa"] - 20
    return sorted(b.items(), key=lambda kv: kv[1])


def assign(words, bounds):
    cols = {f: [] for f in FIELDS}
    for x, t in words:
        f = "active"
        for name, x0 in bounds:
            if x >= x0:
                f = name
        cols[f].append(t)
    return {f: " ".join(v).strip() for f, v in cols.items()}


def is_watermark_token(t):
    return len(t) == 1 and t in "TAGEM"


def applies_to_tomato(row):
    txt = f"{row['active']} {row['dose']}".lower()
    if "domates" in txt:
        return True
    return not re.search(r"\((?:[^)]*\b)?" + NOT_TOMATO, txt)  # parantezde başka ürün varsa ve domates yoksa hayır


def parse_doc(fname):
    doc = pymupdf.open(DOCS / fname)
    entries, notes = [], []
    topic, category, hx, bounds, prev_text, last, foot = None, None, {}, None, "", None, False
    numbered = False
    in_annex = False
    for pno, page in enumerate(doc, start=1):
        for y, words in page_lines(page):
            text = " ".join(t for _, t in words)
            if not in_annex:
                if ANNEX_START.search(text) and pno > doc.page_count * 0.6:
                    in_annex = True
                continue
            if ANNEX_END.search(text):
                return entries, notes
            if y < 60 or re.search(r"Teknik Talimatı$|Daire Başkanlığı$", text) or re.fullmatch(r"\d{1,3}", text):
                continue
            m = NUMBERED_TOPIC.match(text)
            if m:
                topic, category, hx, bounds, last, foot = m.group(1).strip(), None, {}, None, None, False
                prev_text, numbered = topic, True
                continue
            if foot and FOOTNOTE_CONT.search(text):
                continue
            foot = False
            keys = {HEADER_KEYS[t]: x for x, t in words if t in HEADER_KEYS}
            if keys and (re.search(r"Aktif madde|Formulasyon|Formülasyon", text)):
                if not hx and not numbered:
                    topic = prev_text  # açık alan düzeni: konu adı tablonun hemen üstündeki satır
                hx.update(keys)
                bounds, category, last, foot = column_bounds(hx), None, None, False
                continue
            if bounds and re.match(r"^(tipi|100 l|\(Aksi|\(gün\))", text):
                continue
            if "bulunmamakta" in text:
                notes.append({"topic": prev_text, "note": text, "source": SOURCES[fname], "page": pno})
                last = None
                continue
            if re.search(r"tavsiye edilen (tarım ilaç|bitki koruma|ilaç)", text, re.I):
                category = text.split()[0].lower()
                last, foot = None, False
                continue
            if text.startswith("*"):
                last, foot = None, True
                continue
            words = [(x, t) for x, t in words if not is_watermark_token(t)]
            if not words:
                continue
            text = " ".join(t for _, t in words)
            if bounds and topic:
                row = assign(words, bounds)
                has_values = bool(row["formulation"] or (row["dose"] and re.search(r"\d", row["dose"])))
                if SUBTOPIC.match(text) and not row["phi_days"] and not re.search(r"\d", row["dose"]):
                    topic, last, foot = text, None, False  # tablo içi alt konu (örn. Domateste Bakteriyel Leke)
                    prev_text = text
                    continue
                if has_values and not foot:
                    last = {"topic": topic, "category": category, **row, "source": SOURCES[fname], "page": pno}
                    entries.append(last)
                    continue
                if SUBTOPIC.match(text) and not has_values:
                    topic, last, foot = text, None, False
                    prev_text = text
                    continue
                if last and not foot and not row["phi_days"] and not row["moa"]:
                    for f in ("active", "dose"):  # alt satıra taşan hücre metni
                        if row[f]:
                            last[f] = f"{last[f]} {row[f]}".strip()
                    continue
            prev_text = text
            hx, bounds, numbered = {}, None, False  # yeni konu başlığı gelecek
            last = None
    return entries, notes


def classes_for(topic):
    return [c for c, rx in CLASS_TOPICS.items() if re.search(rx, topic, re.I)]


def main():
    all_entries, all_notes = [], []
    for fname in SOURCES:
        e, n = parse_doc(fname)
        e = [x for x in e if x["active"] and applies_to_tomato(x) and not OTHER_CROP_TOPIC.search(x["topic"])]
        n = [x for x in n if len(x["topic"]) < 40]
        print(f"{fname}: {len(e)} ilaç satırı, {len(n)} 'ruhsatlı ilaç yok' notu, "
              f"{len({x['topic'] for x in e})} konu")
        all_entries += e
        all_notes += n
    for x in all_entries + all_notes:
        x["classes"] = classes_for(x["topic"])
    OUT.write_text(json.dumps({"entries": all_entries, "notes": all_notes}, ensure_ascii=False, indent=1))
    print(f"kaydedildi: {OUT}")
    by_cls = {}
    for x in all_entries:
        for c in x["classes"]:
            by_cls.setdefault(c, []).append(x)
    for c in CLASS_TOPICS:
        rows = by_cls.get(c, [])
        print(f"  {c:24s} {len(rows):3d} satır  " +
              "; ".join(f"{r['active'][:28]} {r['dose']} ({r['phi_days']} gün)" for r in rows[:3]))


if __name__ == "__main__":
    main()
