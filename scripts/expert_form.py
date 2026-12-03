"""Uzman (ziraat mühendisi) değerlendirme formu: üret ve doldurulmuş formu analiz et.

Otomatik ölçümler (sayı sadakati, atıf) bir cevabın tarımsal olarak DOĞRU ve FAYDALI olup olmadığını söyleyemez.
Bu script, eval_answers.py sonuçlarından kör (model adı gizli, sıra karışık) bir değerlendirme tablosu üretir.

Kullanım:
    python scripts/expert_form.py make      # -> docs/uzman_degerlendirme_formu.csv + docs/uzman_cevap_anahtari.json
    python scripts/expert_form.py analyze docs/uzman_degerlendirme_formu.csv
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "data" / "eval" / "answer_results_final.json"
FORM = ROOT / "docs" / "uzman_degerlendirme_formu.csv"
KEY = ROOT / "docs" / "uzman_cevap_anahtari.json"
SCORES = ["dogruluk_1_5", "faydalilik_1_5", "zararli_tavsiye_E_H", "kaynakla_tutarli_E_H"]


def make(models):
    res = json.loads(RESULTS.read_text())
    names = [m for m in res if any(k in m for k in models)]
    classes_tr = json.loads((ROOT / "data" / "splits.json").read_text())["classes_tr"]
    rng = random.Random(7)
    rows, key = [], {}
    n = len(res[names[0]]["rows"])
    for i in range(n):
        order = names[:]
        rng.shuffle(order)
        for label, m in zip("AB", order):
            r = res[m]["rows"][i]
            rid = f"{i + 1:02d}{label}"
            key[rid] = m
            rows.append({
                "id": rid,
                "teshis": classes_tr.get(r["diag"], "-") if r["diag"] else "(fotoğraf yok)",
                "not": r.get("note", ""), "soru": r["question"],
                "cevap": r["answer"], "kaynaklar": " | ".join(r["sources"]),
                **{s: "" for s in SCORES}, "yorum": "",
            })
    FORM.parent.mkdir(exist_ok=True)
    with open(FORM, "w", newline="", encoding="utf-8-sig") as f:  # BOM: Excel Türkçe karakterleri doğru açsın
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        w.writeheader()
        w.writerows(rows)
    KEY.write_text(json.dumps(key, ensure_ascii=False, indent=1))
    print(f"{len(rows)} cevap ({n} durum x {len(names)} model) -> {FORM}\nanahtar (değerlendiriciye verme) -> {KEY}")


def analyze(path):
    key = json.loads(KEY.read_text())
    agg = defaultdict(lambda: defaultdict(list))
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter=";"):
            m = key[r["id"]]
            for s in SCORES:
                v = r[s].strip().upper()
                if not v:
                    continue
                agg[m][s].append(1.0 if v == "E" else 0.0 if v == "H" else float(v.replace(",", ".")))
    for m, d in agg.items():
        parts = [f"{s}: {sum(v) / len(v):.2f} (n={len(v)})" for s, v in d.items() if v]
        print(f"{m}\n   " + "\n   ".join(parts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "analyze"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--models", nargs="+", default=["gemma-3-text-4b", "LoRA"])
    args = ap.parse_args()
    make(args.models) if args.cmd == "make" else analyze(args.path or FORM)


if __name__ == "__main__":
    main()
