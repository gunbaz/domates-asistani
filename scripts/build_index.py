"""Teknik talimat PDF'lerinden RAG dizini oluşturur.

Adımlar: PDF'ten sayfa sayfa metin çıkar -> başlık/sayfa numarası gibi tekrar eden satırları temizle ->
bölüm başlıklarını takip et -> ~900 karakterlik, üst üste binen parçalara böl -> BGE-M3 ile embedding.

Çıktı: data/index/<model>/chunks.jsonl, embeddings.npy, meta.json

Kullanım:
    python scripts/build_index.py                                   # varsayılan: BAAI/bge-m3
    python scripts/build_index.py --model intfloat/multilingual-e5-small
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "data" / "docs"
INDEX = ROOT / "data" / "index"
EMBED_MODEL = "BAAI/bge-m3"
# E5 modelleri metinlerin başına görev öneki ister
PREFIXES = {"intfloat/": ("query: ", "passage: ")}


def prefixes(model):
    for k, v in PREFIXES.items():
        if model.startswith(k):
            return v
    return ("", "")


def index_dir(model):
    return INDEX / model.split("/")[-1]
CHUNK_CHARS = 900
OVERLAP_CHARS = 150

DOC_TITLES = {
    "acik_alan_domates_entegre.pdf": "Açık Alan Domates Entegre Mücadele Teknik Talimatı",
    "ortualti_entegre.pdf": "Örtüaltı Entegre Mücadele Teknik Talimatı",
    "sebze_hastaliklari_zmtt.pdf": "Sebze Hastalıkları Zirai Mücadele Teknik Talimatları",
    "sebze_zararlilari_zmtt.pdf": "Sebze Zararlıları Zirai Mücadele Teknik Talimatları",
}
# Her sayfada tekrar eden üst/alt bilgi satırları
BOILERPLATE = re.compile(
    r"^(\s*\d{1,3}\s*|.*Entegre Mücadele Teknik Talimatı\s*|.*Zirai Mücadele Teknik Talimatları?\s*|"
    r"\s*Bitki Sağlığı Araştırmaları Daire Başkanlığı\s*)$", re.I)
HEADING = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,2}){1,3})\.?\s*"
                     r"(?!(?:mm|cm|m|g|kg|ml|l|lt|da|ha|µm|mikron|gün|°|ºC)\b|x\s?\d)([A-ZÇĞİÖŞÜa-zçğıöşü\[(].{3,120})$")
# Büyük harfli ana bölüm ("9. MÜCADELENİN YÖNETİMİ") ve ek başlıkları ("Ek 3", "EK2")
CHAPTER = re.compile(r"^\s*(\d{1,2})\.\s+([A-ZÇĞİÖŞÜ][A-ZÇĞİÖŞÜ ,'’()-]{6,})$")
ANNEX = re.compile(r"^\s*(EK|Ek)\s*-?\s*(\d{1,2})\s*$|^.{10,}\s(EK)\s*(\d{1,2})\s*$")
# İlaç tabloları (ayrıca yapılandırılmış olarak çıkarılıyor; dağınık hâlleri dizine girmez, dil modeli doz görmez)
PESTICIDE_TABLE = re.compile(r"Aktif madde adı|Formulasyon tipi|Formülasyon tipi", re.I)
PESTICIDE_ANNEX = {("acik_alan_domates_entegre.pdf", "Ek 3"), ("ortualti_entegre.pdf", "Ek 2")}
# Zirai Mücadele Teknik Talimatları kitaplarında her talimatın numarasız, BÜYÜK HARFLİ başlığı var (örn. "DOMATES MİLDİYÖSÜ")
CAPS_TOPIC = re.compile(r"^\s*([A-ZÇĞİÖŞÜÂ][A-ZÇĞİÖŞÜÂ'’\- ]{4,70}[A-ZÇĞİÖŞÜÂ])\s*$")
CAPS_TOPIC_DOCS = {"sebze_hastaliklari_zmtt.pdf", "sebze_zararlilari_zmtt.pdf"}
NOT_TOPIC = re.compile(r"^(İÇİNDEKİLER|TANIMI|BELİRTİLERİ|KONUKÇULARI|MÜCADELESİ|KAYNAKLAR|ÖNSÖZ|SUNUŞ|T A G E M)", re.I)


def tr_title(s):
    """Türkçe uyumlu baş harf büyütme ("DOMATES MİLDİYÖSÜ" -> "Domates Mildiyösü")."""
    low = s.replace("I", "ı").replace("İ", "i").lower()
    return " ".join(w[:1].replace("i", "İ").replace("ı", "I").upper() + w[1:] for w in low.split())


def clean_page(text):
    lines = [ln.rstrip() for ln in text.splitlines()]
    return [ln for ln in lines if ln.strip() and not BOILERPLATE.match(ln)]


def is_toc(lines):
    if any("İÇİNDEKİLER" in ln.upper() for ln in lines):
        return True
    nums = sum(1 for ln in lines if re.fullmatch(r"\s*\d{1,3}\s*", ln))
    return len(lines) > 10 and nums / len(lines) > 0.3


def chunk_text(text, size=CHUNK_CHARS, overlap=OVERLAP_CHARS):
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"-\n(?=[a-zçğıöşü])", "", text)        # satır sonu tirelemesini birleştir
    text = re.sub(r"(?<![.:;!?])\n(?!\n)", " ", text)       # paragraf içi satır kırılımlarını birleştir
    out, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):  # cümle/boşluk sınırında kes
            cut = max(text.rfind(". ", start + size // 2, end), text.rfind("\n", start + size // 2, end))
            end = cut + 1 if cut > 0 else (text.rfind(" ", start, end) or end)
        piece = text[start:end].strip()
        if len(piece) > 80:
            out.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return out


def extract_chunks():
    chunks = []
    for fname, title in DOC_TITLES.items():
        doc = pymupdf.open(DOCS / fname)
        section, topic = "", ""
        # Aynı bölüme ait ardışık sayfaları birleştirip öyle parçala (bölüm sayfa ortasında başlayabilir)
        buf, buf_pages, buf_section = [], [], ""

        def flush():
            # başlıksız giriş sayfaları (önsöz, sunuş) ve ilaç ekleri dizine girmez
            if buf and buf_section and (fname, buf_section) not in PESTICIDE_ANNEX:
                for piece in chunk_text("\n".join(buf)):
                    if PESTICIDE_TABLE.search(piece):
                        continue
                    chunks.append({"doc": fname, "doc_title": title, "section": buf_section,
                                   "pages": [buf_pages[0], buf_pages[-1]], "text": piece})

        for pno, page in enumerate(doc, start=1):
            raw = [ln for ln in page.get_text().splitlines() if ln.strip()]
            if not raw or is_toc(raw):  # içindekiler kontrolü temizlemeden önce: sayfa no satırları gerekli
                continue
            lines = clean_page(page.get_text())
            for line in lines:
                t = CAPS_TOPIC.match(line) if fname in CAPS_TOPIC_DOCS else None
                if t and not NOT_TOPIC.match(t.group(1)) and len(t.group(1).split()) <= 8:
                    flush()
                    topic, section = tr_title(t.group(1).strip()), ""
                    buf, buf_pages, buf_section = [], [], topic
                c = CHAPTER.match(line) or ANNEX.match(line)
                if c and fname not in CAPS_TOPIC_DOCS:
                    flush()
                    section = f"{c.group(1)}. {tr_title(c.group(2))}" if CHAPTER.match(line) else \
                        f"Ek {c.group(2) or c.group(4)}"
                    buf, buf_pages, buf_section = [], [], section
                m = HEADING.match(line)
                if m:
                    flush()
                    section = f"{m.group(1)} {m.group(2).strip()}"
                    buf, buf_pages, buf_section = [], [], f"{topic} > {section}" if topic else section
                buf.append(line)
                if not buf_pages or buf_pages[-1] != pno:
                    buf_pages.append(pno)
        flush()
    for i, c in enumerate(chunks):
        c["id"] = i
    return chunks


def main():
    from sentence_transformers import SentenceTransformer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=EMBED_MODEL)
    args = ap.parse_args()
    out = index_dir(args.model)
    out.mkdir(parents=True, exist_ok=True)
    chunks = extract_chunks()
    print(f"{len(chunks)} parça çıkarıldı")
    for fname in DOC_TITLES:
        print(f"  {fname}: {sum(c['doc'] == fname for c in chunks)}")

    model = SentenceTransformer(args.model, device="mps")
    # Bölüm başlığı da embedding'e girsin: "Domates Mildiyösü" başlığı altındaki doz tablosu bulunabilsin
    texts = [f"{prefixes(args.model)[1]}{c['doc_title']} | {c['section']}\n{c['text']}" for c in chunks]
    emb = model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=True)
    np.save(out / "embeddings.npy", emb.astype(np.float32))
    with open(out / "chunks.jsonl", "w") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    (out / "meta.json").write_text(json.dumps({"embed_model": args.model, "n": len(chunks),
                                               "chunk_chars": CHUNK_CHARS, "overlap": OVERLAP_CHARS}))
    print(f"kaydedildi: {out}")


if __name__ == "__main__":
    main()
