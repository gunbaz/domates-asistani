"""Dil modeli cevaplarının kaynağa sadakatini otomatik ölçer (1B ve 4B karşılaştırması).

Metrikler (her soru için hesaplanıp ortalaması alınır):
  - Sayı sadakati: cevaptaki sayıların (doz, gün, oran...) kaynak metinlerde geçme oranı.
    Kaynakta olmayan sayı = büyük olasılıkla uydurma. (Liste numaraları ve [n] atıfları sayılmaz.)
  - Atıf oranı: içerik satırlarından (başlık olmayan, 25+ karakter) [n] atfı taşıyanların oranı.
  - Geçersiz atıf: var olmayan kaynak numarasına atıf (örn. 6 kaynak varken [9]).
  - Süre (sn).

Kullanım:
    python scripts/eval_answers.py --llm mlx-community/gemma-3-1b-it-4bit mlx-community/gemma-3-4b-it-4bit
"""
import argparse
import json
import re
import time
from pathlib import Path

from assistant import SYSTEM, Assistant, format_sources

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "eval" / "answer_results.json"

# Teşhis (sınıflandırıcı sonucu simüle edilir, fotoğraf gerekmez) + soru
CASES = [
    {"diag": "late_blight", "question": "Hangi ilacı ne dozda kullanmalıyım, hasattan kaç gün önce kesmeliyim?"},
    {"diag": "early_blight", "question": "İlaçlamaya ne zaman başlamalıyım?"},
    {"diag": "leaf_mold", "question": "Serada bu hastalığı nasıl önlerim?"},
    {"diag": "septoria_leaf_spot", "question": ""},
    {"diag": "bacterial_spot", "question": "Bakırlı ilaç işe yarar mı?"},
    {"diag": "spider_mites", "question": "İlaçlama eşiği nedir, doğal düşmanları var mı?"},
    {"diag": "yellow_leaf_curl_virus", "question": "Virüsün ilacı var mı, ne yapmalıyım?"},
    {"diag": "mosaic_virus", "question": "Nasıl bulaşır, hasta bitkileri ne yapayım?"},
    {"diag": None, "question": "Domates güvesi için dekara kaç feromon tuzağı asmalıyım?"},
    {"diag": None, "question": "Kırmızı örümcekle mücadelede hangi kültürel önlemler alınır?"},
    # --- genişletilmiş set (damıtma şablonlarında olmayan ifadeler; ortam belirten notlar dahil) ---
    {"diag": "late_blight", "note": "seradayım, gece nem çok yükseliyor", "question": "Yayılmasını nasıl durdururum?"},
    {"diag": "late_blight", "note": "tarladaki bitkilerin yarısı etkilendi", "question": "Hasat edebilir miyim?"},
    {"diag": "early_blight", "note": "açık tarlada, damla sulama var", "question": "Sulama şeklim etkiler mi?"},
    {"diag": "early_blight", "note": "", "question": "Gübreleme ile ilgisi var mı?"},
    {"diag": "leaf_mold", "note": "seranın kapılarını hep kapalı tutuyorum", "question": "Havalandırma yeterli mi?"},
    {"diag": "leaf_mold", "note": "", "question": "Dayanıklı çeşit var mı?"},
    {"diag": "septoria_leaf_spot", "note": "açık alanda, yağmurla sulama yapıyorum", "question": "Bu sulama doğru mu?"},
    {"diag": "septoria_leaf_spot", "note": "", "question": "Gelecek yıl tekrar çıkmaması için ne yapayım?"},
    {"diag": "bacterial_spot", "note": "tohumu kendim saklamıştım", "question": "Tohumdan mı geçti?"},
    {"diag": "bacterial_spot", "note": "serada", "question": "Yapraklar ıslakken çalışmak sorun olur mu?"},
    {"diag": "spider_mites", "note": "hava çok sıcak, toz da çok", "question": "Neden bu kadar çoğaldılar?"},
    {"diag": "spider_mites", "note": "serada", "question": "Biyolojik mücadele yapabilir miyim?"},
    {"diag": "yellow_leaf_curl_virus", "note": "serada çok beyaz sinek var", "question": "Sineklere karşı tül işe yarar mı?"},
    {"diag": "yellow_leaf_curl_virus", "note": "", "question": "Hastalıklı bitkiler iyileşir mi?"},
    {"diag": "mosaic_virus", "note": "işçiler sigara içiyor", "question": "Bulaşmada payı var mı?"},
    {"diag": "mosaic_virus", "note": "", "question": "Budama makasımı nasıl temizlemeliyim?"},
    {"diag": None, "question": "Yaprakbitleri hangi virüsleri taşır?"},
    {"diag": None, "question": "Thripslerle mücadelede mavi yapışkan tuzak kullanılır mı?"},
    {"diag": None, "question": "Kök-ur nematodu olan toprakta domates yetiştirebilir miyim?"},
    {"diag": None, "question": "Yeşilkurt larvaları hangi dönemde zarar yapar?"},
    # --- 60'a genişletme (damıtma şablonlarında olmayan ifadeler) ---
    {"diag": "late_blight", "note": "açık alanda, sisli sabahlar", "question": "Meyveleri kurtarabilir miyim?"},
    {"diag": "late_blight", "note": "serada", "question": "Sulama saatini değiştirmem gerekir mi?"},
    {"diag": "late_blight", "note": "", "question": "Patates tarlası yanımızda, sorun olur mu?"},
    {"diag": "early_blight", "note": "fidelikte gördüm", "question": "Fideleri dikebilir miyim?"},
    {"diag": "early_blight", "note": "açık tarlada", "question": "Bitki artıklarını yakmalı mıyım?"},
    {"diag": "early_blight", "note": "", "question": "Tohumdan bulaşır mı?"},
    {"diag": "leaf_mold", "note": "serada, ısıtma yapıyorum", "question": "Sıcaklığı kaç derecede tutmalıyım?"},
    {"diag": "leaf_mold", "note": "", "question": "Hastalıklı yaprakları koparmalı mıyım?"},
    {"diag": "leaf_mold", "note": "serada sık dikim yaptım", "question": "Dikim sıklığı etkiler mi?"},
    {"diag": "septoria_leaf_spot", "note": "", "question": "Meyveye geçer mi?"},
    {"diag": "septoria_leaf_spot", "note": "açık alanda", "question": "Yabancı otlar bulaştırır mı?"},
    {"diag": "septoria_leaf_spot", "note": "serada", "question": "Yaprakları ıslatmamak yeterli mi?"},
    {"diag": "bacterial_spot", "note": "", "question": "Fideler neden hastalandı?"},
    {"diag": "bacterial_spot", "note": "açık alanda, yağmurlu", "question": "Hasat edilen meyveler satılabilir mi?"},
    {"diag": "bacterial_spot", "note": "", "question": "Gelecek sezon aynı yere domates ekebilir miyim?"},
    {"diag": "spider_mites", "note": "açık alanda", "question": "Sulamanın etkisi var mı?"},
    {"diag": "spider_mites", "note": "", "question": "Hangi aylarda dikkat etmeliyim?"},
    {"diag": "spider_mites", "note": "serada", "question": "Sayım nasıl yapılır?"},
    {"diag": "yellow_leaf_curl_virus", "note": "açık alanda", "question": "Fide dikimini ertelemek işe yarar mı?"},
    {"diag": "yellow_leaf_curl_virus", "note": "", "question": "Komşu seradan mı geldi?"},
    {"diag": "yellow_leaf_curl_virus", "note": "serada", "question": "Sarı yapışkan tuzak kullanmalı mıyım?"},
    {"diag": "mosaic_virus", "note": "", "question": "Tohumumu nasıl temizlerim?"},
    {"diag": "mosaic_virus", "note": "serada", "question": "Hastalıklı bitkilere dokunduktan sonra ne yapmalıyım?"},
    {"diag": "mosaic_virus", "note": "açık alanda", "question": "Bir sonraki yıl toprakta kalır mı?"},
    {"diag": None, "question": "Beyazsineklerin doğal düşmanları nelerdir?"},
    {"diag": None, "question": "Domates güvesi zararını erken nasıl fark ederim?"},
    {"diag": None, "question": "Kurşuni küf hangi koşullarda çıkar ve nasıl önlenir?"},
    {"diag": None, "question": "Küllemeye karşı serada hangi önlemler alınır?"},
    {"diag": None, "question": "Yaprak galerisineği ile nasıl mücadele edilir?"},
    {"diag": None, "question": "Yapraklarda küçük yuvarlak gri merkezli lekeler var, ne olabilir?"},
]

# İstem şablonundan cevaba aynen kopyalanmış kalıplar (küçük modellerin tipik hatası)
ECHO = re.compile(r"ilaç adı ve doz yazma|ilaç adı/doz|2-4 belirti|3-6 kültürel|bir iki cümle|kuralları tekrar|"
                  r"kaynaklar soruyu karşılamıyorsa|köşeli parantezle|en fazla 12 madde|GÖREV:|KAYNAKLAR:", re.I)
CITE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")  # [2], [1, 3], [1;3]
NUM = re.compile(r"(?<![\[\w])(\d+(?:[.,]\d+)?)(?![\]\w])")


def norm_num(s):
    return s.replace(",", ".").rstrip("0").rstrip(".") if "." in s.replace(",", ".") else s


def answer_numbers(text):
    nums = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(\d+[.)]|[-*#]+)\s*", "", line)  # liste numarası / madde işareti
        line = CITE.sub("", line)                            # atıflar
        line = re.sub(r"%\s*\d+(?:[.,]\d+)?\s*(güven|olasılık)", "", line, flags=re.I)
        nums += [norm_num(n) for n in NUM.findall(line)]
    return nums


STOP = {"veya", "olarak", "için", "ile", "gibi", "daha", "kadar", "sonra", "önce", "olan", "olması", "durumunda",
        "bitki", "bitkiler", "bitkilerde", "domates", "hastalık", "hastalığın", "yapılmalıdır", "edilmelidir"}


def content_words(text):
    """Atıf karşılaştırması için kaba kök: 5+ harfli kelimelerin ilk 5 harfi (Türkçe ekleri kabaca atar)."""
    words = re.findall(r"[a-zçğıöşü]{5,}", text.replace("I", "ı").replace("İ", "i").lower())
    return {w[:5] for w in words if w not in STOP}


def citation_support(ans, sources, shuffle_seed=None):
    """Kaynak numaralı her maddede, maddenin kelimelerinin atıf yapılan kaynak(lar)da geçme oranı (ortalama).
    shuffle_seed verilirse atıflar rastgele kaynaklara kaydırılır (taban değer)."""
    import random as _r
    rng = _r.Random(shuffle_seed)
    texts = [content_words(c["text"] + " " + c["section"]) for c in sources]
    vals = []
    for ln in ans.splitlines():
        groups = CITE.findall(ln)
        if not groups or not texts:
            continue
        ids = {int(n) for g in groups for n in re.findall(r"\d+", g)}
        ids = {i for i in ids if 1 <= i <= len(texts)}
        if shuffle_seed is not None:
            ids = {rng.randrange(1, len(texts) + 1) for _ in ids}
        words = content_words(CITE.sub("", ln))
        if not ids or len(words) < 2:
            continue
        cited = set().union(*(texts[i - 1] for i in ids))
        vals.append(len(words & cited) / len(words))
    return sum(vals) / len(vals) if vals else None


def score(result, diag_probs):
    ans = result["answer"]
    # modelin gördüğü her şey: kaynak metinleri + başlıkları (sayfa/bölüm no) + talimat metni
    src_text = format_sources(result["sources"]) + " " + SYSTEM
    src_nums = {norm_num(n) for n in NUM.findall(src_text)} | \
               {norm_num(n) for n in re.findall(r"\d+", src_text)}  # 7.2.5 gibi bölüm numaralarının parçaları
    allowed = src_nums | {norm_num(f"{p * 100:.0f}") for p in diag_probs} | {"1", "2", "3", "4", "5"}
    nums = answer_numbers(ans)
    unsupported = [n for n in nums if n not in allowed]
    content = [ln for ln in ans.splitlines() if len(ln.strip()) >= 25 and not ln.strip().startswith("#")
               and not re.match(r"^\s*\**\d\)\s*[^.]{0,40}\**$", ln)]
    cited = [ln for ln in content if CITE.search(ln)]
    cites = [int(n) for grp in CITE.findall(ans) for n in re.findall(r"\d+", grp)]
    invalid = [c for c in cites if c < 1 or c > len(result["sources"])]
    return {
        "numbers": len(nums), "unsupported_numbers": unsupported,
        "number_faithfulness": 1.0 if not nums else 1 - len(unsupported) / len(nums),
        "citation_rate": len(cited) / len(content) if content else 0.0,
        "invalid_citations": len(invalid),
        "template_echo": bool(ECHO.search(ans)),
        "citation_support": citation_support(ans, result["sources"]),
        "citation_support_random": citation_support(ans, result["sources"], shuffle_seed=0),
    }


def fake_diag(clf_cls, classes_tr):
    """Sınıflandırıcı çıktısını simüle et: hedef sınıf %85, diğerleri küçük."""
    others = [c for c in classes_tr if c != clf_cls][:2]
    return {"confident": True, "threshold": 0.7, "ood": False,
            "top": [{"class": clf_cls, "name_tr": classes_tr[clf_cls], "prob": 0.85}] +
                   [{"class": c, "name_tr": classes_tr[c], "prob": 0.05} for c in others]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", nargs="+", default=["mlx-community/gemma-3-4b-it-4bit"],
                    help="model; LoRA için 'model@adaptör_klasörü'")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--temp", type=float, default=0.0, help="üretim sıcaklığı (0 = tekrarlanabilir)")
    args = ap.parse_args()
    classes_tr = json.loads((ROOT / "data" / "splits.json").read_text())["classes_tr"]
    all_res = {}
    for spec in args.llm:
        llm, _, adapter = spec.partition("@")
        a = Assistant(llm=llm, load_classifier=False, adapter=adapter or None)
        a.temperature = args.temp
        llm = a.llm_name
        rows = []
        for case in CASES:
            diag = fake_diag(case["diag"], classes_tr) if case["diag"] else None
            a.classifier = type("Fake", (), {"predict": staticmethod(lambda _img, d=diag: d)})() if diag else None
            t0 = time.time()
            r = a.answer(image="simulated" if diag else None, note=case.get("note", ""), question=case["question"])
            s = score(r, [p["prob"] for p in diag["top"]] if diag else [])
            rows.append({**case, **s, "seconds": round(time.time() - t0, 1), "answer": r["answer"],
                         "sources": [f"{c['doc']} s.{c['pages'][0]}-{c['pages'][1]} | {c['section'][:60]}" for c in r["sources"]]})
            print(f"[{llm.split('/')[-1]}] {case['diag'] or '-':22s} sayı sadakati={s['number_faithfulness']:.2f} "
                  f"atıf={s['citation_rate']:.2f} geçersiz={s['invalid_citations']} kopya={int(s['template_echo'])} "
              f"({rows[-1]['seconds']} sn) "
                  f"desteksiz={s['unsupported_numbers'][:6]}", flush=True)
        n = len(rows)
        summ = {k: sum(r[k] for r in rows) / n for k in ("number_faithfulness", "citation_rate", "invalid_citations",
                                                         "template_echo", "seconds")}
        for k in ("citation_support", "citation_support_random"):
            vals = [r[k] for r in rows if r[k] is not None]
            summ[k] = sum(vals) / len(vals) if vals else None
        summ["total_numbers"] = sum(r["numbers"] for r in rows)
        summ["total_unsupported"] = sum(len(r["unsupported_numbers"]) for r in rows)
        all_res[llm] = {"summary": summ, "rows": rows}
        del a
    print(f"\n{'model':40s} {'sayı sadakati':>13s} {'atıf oranı':>10s} {'geçersiz atıf':>13s} {'talimat kopyası':>15s} "
          f"{'desteksiz/toplam sayı':>22s} {'atıf desteği (rastgele)':>24s} {'ort. sn':>8s}")
    for llm, v in all_res.items():
        s = v["summary"]
        print(f"{llm.split('/')[-1][:40]:40s} {s['number_faithfulness']:13.2f} {s['citation_rate']:10.2f} "
              f"{s['invalid_citations']:13.2f} {s['template_echo']:15.2f} "
              f"{s['total_unsupported']:>10d}/{s['total_numbers']:<11d} "
              f"{(s['citation_support'] or 0):>12.2f} ({(s['citation_support_random'] or 0):.2f})      {s['seconds']:8.1f}")
    args.out.write_text(json.dumps(all_res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
