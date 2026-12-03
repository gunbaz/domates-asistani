"""Arama kalitesini ölçer: anlam (dense), kelime (BM25) ve karma (hybrid) aramayı karşılaştırır.

Her soru için doğru konu biliniyor (örn. late_blight). Getirilen parçanın bölüm başlığında veya
metninin ilk 400 karakterinde o konunun adı geçiyorsa "isabet" sayılır.
Arama sırasında konu filtresi KULLANILMAZ (gerçek çiftçi sorusu gibi).

Metrikler: Hit@1, Hit@3, Hit@5, MRR@10 (ilk doğru sonucun sırasının tersi, ortalama)

Kullanım:
    python scripts/eval_retrieval.py
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from build_index import index_dir
from rag import DISEASES, EXTRA_TOPICS, Retriever, mentions_known_topic

ROOT = Path(__file__).resolve().parent.parent
SETS = {"dev": ROOT / "data" / "eval" / "retrieval_dev.jsonl",      # yöntem geliştirmede kullanılan 24 soru
        "test": ROOT / "data" / "eval" / "retrieval_test.jsonl",    # yöntem seçiminden sonra bakılan 80 soru
        "test2": ROOT / "data" / "eval" / "retrieval_test2.jsonl"}  # ad-duyarlı kuralı doğrulamak için yeni 40 soru
OUT_DIR = ROOT / "data" / "eval"


def topic_regex(t):
    return re.compile(DISEASES[t]["must"] if t in DISEASES else EXTRA_TOPICS[t], re.I)


def bootstrap_ci(values, n=2000, seed=0):
    """Soruları yeniden örnekleyerek ortalamanın %95 güven aralığı."""
    import random
    rng = random.Random(seed)
    k = len(values)
    means = sorted(sum(values[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def paired_bootstrap(a, b, n=2000, seed=0):
    """Aynı sorularda iki yöntemin farkı (b - a) için %95 güven aralığı."""
    import random
    rng = random.Random(seed)
    k = len(a)
    diffs = []
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        diffs.append(sum(b[i] - a[i] for i in idx) / k)
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[int(0.975 * n)]


def is_hit(chunk, rx):
    return bool(rx.search(chunk["section"]) or rx.search(chunk["text"][:400]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="embedding modeli, örn. intfloat/multilingual-e5-small")
    ap.add_argument("--set", choices=list(SETS), default="dev")
    ap.add_argument("--expand-llm", default=None, help="sorgu genişletme için dil modeli (verilirse ek satır)")
    ap.add_argument("--open", action="store_true", help="serbest ad üretimi (varsayılan: kapalı listeden seçim)")
    ap.add_argument("--rerank-llm", default=None, help="ilk 10 adayı dil modeliyle yeniden sırala")
    args = ap.parse_args()
    qs = [json.loads(ln) for ln in open(SETS[args.set])]
    r = Retriever(index_dir(args.model) if args.model else None)
    print(f"embedding: {r.embed_model}")
    results = {}
    print(f"başka ürüne ait parça: {int(r.other_crop.sum())}/{len(r.chunks)}")
    configs = [(m, False) for m in ("bm25", "dense", "dense+c", "sec", "hybrid", "hybrid+c", "hybrid+sec")] + \
              [(m, True) for m in ("bm25", "dense", "hybrid", "hybrid+c")]
    expander = reranker = None
    if args.rerank_llm:
        from rag import LLMReranker
        reranker = LLMReranker(args.rerank_llm)
        configs = [("hybrid", True), ("rerank", True), ("rerank-auto", True)]
    if args.expand_llm:
        from rag import QueryExpander, expanded_search
        expander = QueryExpander(args.expand_llm, closed=not args.open)
        configs = [("hybrid", True), ("expand", True)]
    for mode_name, crop in configs:
        mode = mode_name
        rows = []
        for q in qs:
            rx = topic_regex(q["target"])
            if mode == "rerank-auto" and mentions_known_topic(q["q"]):
                res = r.search(q["q"], k=10, mode="hybrid", crop_filter=crop)  # ad geçiyor: yeniden sıralama yok
            elif mode.startswith("rerank"):
                res = reranker.rerank(q["q"], r.search(q["q"], k=10, mode="hybrid", crop_filter=crop),
                                      combine=mode == "rerank+rrf")
            elif mode == "expand":
                res = expanded_search(r, expander, q["q"], k=10, mode="hybrid", crop_filter=crop)
            else:
                res = r.search(q["q"], k=10, mode=mode, crop_filter=crop)
            ranks = [i + 1 for i, c in enumerate(res) if is_hit(c, rx)]
            first = ranks[0] if ranks else None
            rows.append({**q, "first_hit": first, "top1": f"{res[0]['doc']} | {res[0]['section'][:60]}",
                         "expansion": res[0].get("expansion", "")})
        agg = {
            "hit@1": sum(1 for x in rows if x["first_hit"] == 1) / len(rows),
            "hit@3": sum(1 for x in rows if x["first_hit"] and x["first_hit"] <= 3) / len(rows),
            "hit@5": sum(1 for x in rows if x["first_hit"] and x["first_hit"] <= 5) / len(rows),
            "mrr@10": sum(1 / x["first_hit"] for x in rows if x["first_hit"]) / len(rows),
        }
        by_type = defaultdict(list)
        for x in rows:
            by_type[x["type"]].append(bool(x["first_hit"] and x["first_hit"] <= 3))
        agg["hit@3_by_type"] = {t: sum(v) / len(v) for t, v in by_type.items()}
        results[f"{mode}{' +ürün' if crop else ''}"] = {"summary": agg, "rows": rows}

    print(f"{len(qs)} soru\n")
    print(f"{'yöntem':16s} {'Hit@1':>6s} {'Hit@3':>6s} {'Hit@5':>6s} {'MRR@10':>7s}   Hit@3 (belirti / ad)")
    for mode, v in results.items():
        s = v["summary"]
        bt = s["hit@3_by_type"]
        print(f"{mode:16s} {s['hit@1']:6.2f} {s['hit@3']:6.2f} {s['hit@5']:6.2f} {s['mrr@10']:7.3f}   "
              f"{bt.get('belirti', 0):.2f} / {bt.get('ad', 0):.2f}")
    print("\nHit@3 için %95 bootstrap güven aralığı:")
    hits = {m: [1.0 if (x["first_hit"] and x["first_hit"] <= 3) else 0.0 for x in v["rows"]] for m, v in results.items()}
    for m, h in hits.items():
        lo, hi = bootstrap_ci(h)
        print(f"  {m:16s} {sum(h) / len(h):.2f}  [{lo:.2f}, {hi:.2f}]")
        results[m]["summary"]["hit@3_ci95"] = [lo, hi]
    base = "hybrid +ürün"
    for t in ("belirti", "ad"):
        for m, v in results.items():
            ht = [1.0 if (x["first_hit"] and x["first_hit"] <= 3) else 0.0 for x in v["rows"] if x["type"] == t]
            if ht:
                print(f"  {t:7s} {m:18s} {sum(ht) / len(ht):.2f}  {[round(c, 2) for c in bootstrap_ci(ht)]}")
    if base in hits:
        for m, h in hits.items():
            if m != base:
                lo, hi = paired_bootstrap(hits[base], h)
                print(f"  fark {m} - {base}: {sum(h) / len(h) - sum(hits[base]) / len(h):+.2f}  [{lo:+.2f}, {hi:+.2f}]")
                results[m]["summary"]["hit@3_diff_vs_base_ci95"] = [lo, hi]
    best = max(results, key=lambda m: (results[m]["summary"]["hit@3"], results[m]["summary"]["mrr@10"]))
    print(f"\nEn iyi yöntemde ({best}) ilk 3'te bulunamayanlar:")
    for x in results[best]["rows"]:
        if not (x["first_hit"] and x["first_hit"] <= 3):
            print(f"  [{x['target']}] {x['q']}\n      ilk sonuç: {x['top1']}  (ilk isabet sırası: {x['first_hit']})"
                  + (f"\n      genişletme: {x['expansion']}" if x.get("expansion") else ""))
    tag = f"_expand{'open' if args.open else 'closed'}_{Path(args.expand_llm).name}" if args.expand_llm else ""
    tag += f"_rerank_{Path(args.rerank_llm).name}" if args.rerank_llm else ""
    (OUT_DIR / f"retrieval_results_{args.set}_{r.embed_model.split('/')[-1]}{tag}.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
