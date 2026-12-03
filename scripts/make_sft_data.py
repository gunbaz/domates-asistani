"""Damıtma (distillation) verisi: büyük model (öğretmen) kaynaklı cevaplar üretir, otomatik filtreden geçenler
küçük modelin (öğrenci) LoRA eğitim verisi olur.

  1) Soru üret: teşhis sınıfı x üretici notu/sorusu şablonları + teşhissiz metin soruları
     (eval_answers.py'deki test soruları KULLANILMAZ; ayrıca birebir aynı soru çıkarsa elenir)
  2) Asistanın kendi hattıyla kaynakları getir ve öğretmenle cevap üret
  3) Filtre: sayı sadakati = 1.0, atıf oranı >= 0.5, geçersiz atıf yok, makul uzunluk
  4) mlx-lm LoRA biçiminde yaz: data/sft/{train,valid}.jsonl  ({"messages": [...]})

Kullanım:
    python scripts/make_sft_data.py --teacher mlx-community/gemma-3-4b-it-4bit --n 300
"""
import argparse
import json
import random
import re
import time
from pathlib import Path

from assistant import Assistant, strip_annex_refs
from eval_answers import CASES, fake_diag, score

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "sft"

NOTES = ["", "", "serada yetiştiriyorum", "açık tarlada", "son günler çok yağmurlu", "hava çok sıcak ve kuru",
         "alt yapraklarda başladı", "birkaç bitkide gördüm", "hızla yayılıyor", "fideler yeni dikildi",
         "hasada iki hafta var", "damla sulama kullanıyorum", "geçen yıl da aynı sorun vardı"]
QUESTIONS = ["", "", "Ne yapmalıyım?", "Nasıl önlerim?", "Neden oldu bu?", "Hemen ilaçlamalı mıyım?",
             "Komşu tarlaya bulaşır mı?", "Hasadı etkiler mi?", "Kültürel önlem olarak neler yapabilirim?",
             "İlaçlamaya ne zaman başlamalıyım?", "Hastalık nasıl yayılıyor?", "Bitkileri sökmeli miyim?"]
CLASSES = ["late_blight", "early_blight", "leaf_mold", "septoria_leaf_spot", "bacterial_spot", "spider_mites",
           "yellow_leaf_curl_virus", "mosaic_virus"]  # hedef leke talimatlarda yok -> öğretmen yanlış konuya kayıyordu
TEXT_QUESTIONS = [
    "Domates güvesinin zararı nasıl anlaşılır?", "Domates güvesi için feromon tuzakları nasıl kullanılır?",
    "Beyazsinek ile nasıl mücadele edilir?", "Yaprakbitlerinin doğal düşmanları nelerdir?",
    "Thrips zararı nasıl tanınır?", "Kök-ur nematodlarına karşı ne yapılır?", "Yeşilkurt meyveye nasıl zarar verir?",
    "Kurşuni küf hangi koşullarda çıkar?", "Domateste külleme belirtileri nelerdir?",
    "Toprak kökenli hastalıklara karşı fide döneminde ne yapılmalı?", "Yaprak galerisineği zararı nasıl olur?",
    "Domates pasakarı belirtileri nelerdir?", "Serada havalandırma hastalıkları nasıl etkiler?",
    "Ekim nöbeti hangi hastalıklara karşı işe yarar?", "Sertifikalı fide neden önemli?",
    "Bakteriyel kanser hastalığı nasıl bulaşır?", "Canavar otu domatese nasıl zarar verir?",
    "Ekonomik zarar eşiği ne demek?", "İlaçlama yaparken nelere dikkat etmeliyim?",
    "Pülverizatör kalibrasyonu neden gerekli?", "Domateste kalsiyum noksanlığı belirtileri nelerdir?",
    "Sera girişinde hangi önlemler alınmalı?", "Yabancı otlar zararlılara nasıl konukçuluk eder?",
    "Damla sulama hastalıkları nasıl etkiler?", "Hastalıklı bitki artıklarını ne yapmalıyım?",
]


EXCLUDE_DIAG = {"target_spot"}
ANNEX_MENTION = re.compile(r"\bEk\s*\d", re.I)


def build_prompts(n, seed=0):
    rng = random.Random(seed)
    held_out = {(c["diag"], c["question"]) for c in CASES}
    prompts, seen = [], set()
    while len(prompts) < n:
        if rng.random() < 0.75:
            cls = rng.choice(CLASSES)
            p = {"diag": cls, "note": rng.choice(NOTES), "question": rng.choice(QUESTIONS)}
        else:
            p = {"diag": None, "note": "", "question": rng.choice(TEXT_QUESTIONS)}
        key = (p["diag"], p["note"], p["question"])
        if key in seen or (p["diag"], p["question"]) in held_out:
            continue
        seen.add(key)
        prompts.append(p)
    return prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="mlx-community/gemma-3-4b-it-4bit")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--valid-frac", type=float, default=0.1)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    classes_tr = json.loads((ROOT / "data" / "splits.json").read_text())["classes_tr"]
    a = Assistant(llm=args.teacher, load_classifier=False)
    raw_path = OUT / "raw.jsonl"
    done = {json.dumps([r["diag"], r["note"], r["question"]]) for r in map(json.loads, open(raw_path))} \
        if raw_path.exists() else set()
    prompts = [p for p in build_prompts(args.n) if json.dumps([p["diag"], p["note"], p["question"]]) not in done]
    print(f"{len(done)} hazır, {len(prompts)} üretilecek", flush=True)
    with open(raw_path, "a") as f:
        for i, p in enumerate(prompts, 1):
            diag = fake_diag(p["diag"], classes_tr) if p["diag"] else None
            a.classifier = type("Fake", (), {"predict": staticmethod(lambda _img, d=diag: d)})() if diag else None
            t0 = time.time()
            r = a.answer(image="simulated" if diag else None, note=p["note"], question=p["question"])
            s = score(r, [x["prob"] for x in diag["top"]] if diag else [])
            f.write(json.dumps({**p, **{k: v for k, v in s.items()}, "prompt": r["prompt"], "answer": r["answer"],
                                "seconds": round(time.time() - t0, 1)}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0:
                print(f"{i}/{len(prompts)}", flush=True)

    rows = [json.loads(ln) for ln in open(raw_path)]
    for r in rows:  # yayındaki asistanla aynı son işlem (eski kayıtlar için de)
        r["answer"] = strip_annex_refs(r["answer"])
    keep = [r for r in rows if r["number_faithfulness"] == 1.0 and r["citation_rate"] >= 0.5
            and r["invalid_citations"] == 0 and 200 <= len(r["answer"]) <= 2500
            and r["diag"] not in EXCLUDE_DIAG and not ANNEX_MENTION.search(r["answer"])]
    random.Random(1).shuffle(keep)
    n_val = max(1, int(len(keep) * args.valid_frac))
    for name, part in (("valid", keep[:n_val]), ("train", keep[n_val:])):
        with open(OUT / f"{name}.jsonl", "w") as f:
            for r in part:
                f.write(json.dumps({"messages": [{"role": "user", "content": r["prompt"]},
                                                 {"role": "assistant", "content": r["answer"]}]},
                                   ensure_ascii=False) + "\n")
    print(f"üretilen {len(rows)}, filtreden geçen {len(keep)} -> train {len(keep) - n_val}, valid {n_val}")


if __name__ == "__main__":
    main()
