"""Yapılandırılmış ilaç tablosu (data/pesticides.json) üzerinden sorgu ve Markdown tablo üretimi.

İlaç adı / doz / hasat aralığı bilgisi dil modelinden DEĞİL, buradan gelir (uydurma riski yok).
"""
import json
import re
from pathlib import Path

from rag import tr_lower

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "pesticides.json"

SHORT_SRC = {"Açık Alan Domates Entegre Mücadele Teknik Talimatı": "Açık alan",
             "Örtüaltı Entegre Mücadele Teknik Talimatı": "Örtüaltı (sera)"}
CLASS_NOTES = {
    "yellow_leaf_curl_virus": "Virüs hastalıklarının ilacı yoktur. Aşağıdaki ürünler virüsü taşıyan **beyazsinek** içindir; "
                              "hastalıklı bitkileri söküp imha etmek ve beyazsineği kontrol altında tutmak esastır.",
    "mosaic_virus": "Virüs hastalıklarının ilacı yoktur. Hastalıklı bitkileri sök ve imha et, alet ve elleri dezenfekte et, "
                    "sertifikalı tohum/fide kullan.",
    "septoria_leaf_spot": "Teknik talimatların ilaç eklerinde bu hastalık için ayrı bir tablo yok. Güncel ruhsatlı ürünleri "
                          "Bitki Koruma Ürünleri veri tabanından kontrol et.",
    "target_spot": "Teknik talimatlarda bu hastalık için ilaç tablosu yok.",
    "healthy": "",
}


class PesticideTable:
    def __init__(self, path=DATA):
        d = json.loads(Path(path).read_text())
        self.entries, self.notes = d["entries"], d["notes"]
        self.topics = sorted({e["topic"] for e in self.entries})

    def for_class(self, cls):
        return [e for e in self.entries if cls in e["classes"]]

    def for_text(self, text):
        """Soruda geçen konu adına göre (örn. 'domates güvesi', 'yaprakbiti')."""
        q = tr_lower(text)
        hits = []
        for t in self.topics:
            core = tr_lower(re.sub(r"^(domateste|domates)\s+", "", t, flags=re.I)).replace(" ", "")
            if len(core) >= 5 and core in q.replace(" ", ""):
                hits.append(t)
        return [e for e in self.entries if e["topic"] in hits]

    def markdown(self, rows, cls=None, max_rows=12):
        parts = []
        note = CLASS_NOTES.get(cls or "", "")
        if note:
            parts.append(note)
        if not rows:
            return "\n\n".join(parts) if parts else ""
        rows = sorted(rows, key=lambda e: (e["source"] != "Açık Alan Domates Entegre Mücadele Teknik Talimatı",
                                           e.get("category") != "güvenli"))[:max_rows]
        parts.append("| Etken madde | Form. | Doz* | Hasattan önce bekleme (gün) | Etki grubu | Tür | Kaynak |\n"
                     "|---|---|---|---|---|---|---|")
        for e in rows:
            dose = re.sub(r"\s+", " ", e["dose"]).strip()
            phi = e["phi_days"].strip() or "-"
            parts[-1] += (f"\n| {e['active']} | {e['formulation']} | {dose} | {phi} | {e['moa'] or '-'} | "
                          f"{(e.get('category') or '-').capitalize()} | {SHORT_SRC.get(e['source'], e['source'])} s.{e['page']} |")
        parts.append("*Aksi belirtilmemişse 100 litre suya. Aynı etki grubundan (aynı numara/harf) art arda ilaç "
                     "kullanma; direnç gelişir. **Güncel ruhsatı ve etiketi mutlaka kontrol et** "
                     "(bku.tarimorman.gov.tr) — talimattaki bazı ürünlerin ruhsatı sonradan değişmiş olabilir.")
        return "\n\n".join(parts)
