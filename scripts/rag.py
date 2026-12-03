"""Teknik talimatlar üzerinde arama (RAG'in "getirme" kısmı).

İki aramayı birleştirir:
  - Anlam araması: BGE-M3 embedding'leri, kosinüs benzerliği
  - Kelime araması: BM25 (Latince adlar, ilaç/etken madde adları için güçlü)
Sonuçlar "reciprocal rank fusion" ile birleştirilir.

Sınıflandırıcının teşhisinden doğrudan arama yapmak için: Retriever().for_diagnosis("early_blight")

Kullanım:
    python scripts/rag.py "domateste yapraklarda halkalı kahverengi lekeler"
    python scripts/rag.py --diagnosis late_blight
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from build_index import index_dir, prefixes
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parent.parent
# Tercih sırası: hangi dizin varsa (büyük model önce)
# e5-small varsayılan: 5x büyük BGE-M3 ile test setinde denk sonuç verdi (Hit@3 0,60 vs 0,68; MRR 0,60 vs 0,58),
# geliştirme setinde daha iyi. BGE-M3 dizini varsa Retriever(index_dir("BAAI/bge-m3")) ile kullanılabilir.
EMBED_PREFERENCE = ["intfloat/multilingual-e5-small", "BAAI/bge-m3"]


def default_index():
    for m in EMBED_PREFERENCE:
        if (index_dir(m) / "meta.json").exists():
            return index_dir(m)
    raise FileNotFoundError("RAG dizini yok: python scripts/build_index.py")

# Sınıflandırıcı sınıfı -> belgelerde aranacak ad ve zorunlu eşleşme (en az biri metinde/başlıkta geçmeli)
DISEASES = {
    "bacterial_spot": {"name": "bakteriyel leke (Xanthomonas)",
                       "must": r"bakteriyel le[kğ]e|xanthomonas"},
    "early_blight": {"name": "erken yaprak yanıklığı (Alternaria solani)",
                     "must": r"erken yaprak yan|alternaria"},
    "late_blight": {"name": "mildiyö (Phytophthora infestans)",
                    "must": r"mildiy|phytophthora infestans"},
    "leaf_mold": {"name": "yaprak küfü (Fulvia fulva, Cladosporium fulvum)",
                  "must": r"yaprak küf|fulvia|cladosporium fulvum|passalora"},
    "septoria_leaf_spot": {"name": "septorya yaprak lekesi (Septoria lycopersici)",
                           "must": r"septori|septory"},
    "spider_mites": {"name": "kırmızı örümcek (Tetranychus urticae)",
                     "must": r"kırmızı örümcek|tetranychus"},
    "target_spot": {"name": "hedef leke (Corynespora cassiicola)",
                    "must": r"corynespora|hedef leke"},
    "yellow_leaf_curl_virus": {"name": "domates sarı yaprak kıvırcıklık virüsü (TYLCV) ve vektörü tütün beyazsineği (Bemisia tabaci)",
                               "must": r"sarı yaprak kıvırcık|tylcv|bemisia|beyazsine"},
    "mosaic_virus": {"name": "domates mozaik virüsü (ToMV, TMV)",
                     "must": r"mozaik|tomv|tmv"},
}
# Sınıflandırıcıda olmayan ama belgelerde önemli zararlılar (sadece değerlendirme ve metin soruları için)
EXTRA_TOPICS = {
    "tuta_absoluta": r"tuta absoluta|domates güvesi",
    "helicoverpa": r"helicoverpa|yeşilkurt|yeşil kurt",
}


# Genel kitaplarda (sera, sebze) başka ürüne ait bölümleri ayırmak için; domatese özel talimattaki her şey kalır
TOMATO_DOC = "acik_alan_domates_entegre.pdf"
OTHER_CROP = re.compile(r"hıyar|biber|kabak|kavun|karpuz|marul|fasulye|lahana|ıspanak|ispanak|soğan|sarımsak|havuç|"
                        r"bezelye|bamya|turp|enginar|pırasa|çilek|patates|kereviz|brokoli|karnabahar|maydanoz|bakla|"
                        r"nohut|mercimek|pancar|kültür mantar", re.I)
TOMATO_OK = re.compile(r"domates|patlıcangil|solanaceae", re.I)


def is_other_crop(chunk):
    if chunk["doc"] == TOMATO_DOC:
        return False
    sec = chunk["section"]
    return bool(OTHER_CROP.search(sec)) and not TOMATO_OK.search(sec)


def mentions_known_topic(text):
    """Soruda bilinen bir hastalık/zararlı/etmen adı geçiyor mu? Geçiyorsa yeniden sıralama gerekmez:
    kelime araması adı zaten yakalıyor (80 soruluk testte ad içeren sorularda yeniden sıralama hafif kayıp verdi)."""
    rx = "|".join([d["must"] for d in DISEASES.values()] + list(EXTRA_TOPICS.values()) +
                  [r"külleme|kurşuni küf|botrytis|thrips|yaprakbiti|nematod|galeri ?sineği|pasakarı|fusarium|"
                   r"geç yanıklık|tuta|alternaria|phytophthora"])
    return bool(re.search(rx, text, re.I))


def tr_lower(s):
    return s.replace("I", "ı").replace("İ", "i").lower()


def tokenize(s):
    return re.findall(r"\w+", tr_lower(s))


class Retriever:
    def __init__(self, index=None, device="mps"):
        from sentence_transformers import SentenceTransformer

        index = Path(index) if index else default_index()
        meta = json.loads((index / "meta.json").read_text())
        self.embed_model = meta["embed_model"]
        self.query_prefix = prefixes(self.embed_model)[0]
        self.chunks = [json.loads(ln) for ln in open(index / "chunks.jsonl")]
        self.emb = np.load(index / "embeddings.npy")
        self.model = SentenceTransformer(self.embed_model, device=device)
        # Merkezleme: tüm parçaların ortalama vektörünü çıkar -> "her şeye benzeyen" genel parçaların etkisi azalır
        self.mu = self.emb.mean(0)
        c = self.emb - self.mu
        self.emb_c = c / np.linalg.norm(c, axis=1, keepdims=True)
        self.other_crop = np.array([is_other_crop(c) for c in self.chunks])
        self.bm25 = BM25Okapi([tokenize(f"{c['section']} {c['text']}") for c in self.chunks])
        # Bölüm yönlendirme: her (belge, bölüm) için parça embedding'lerinin ortalaması
        keys = [(c["doc"], c["section"]) for c in self.chunks]
        uniq = sorted(set(keys))
        self.sec_of = np.array([uniq.index(k) for k in keys])
        sec = np.stack([self.emb[self.sec_of == j].mean(0) for j in range(len(uniq))])
        self.sec_emb = sec / np.linalg.norm(sec, axis=1, keepdims=True)
        self.sec_valid = np.array([bool(k[1]) for k in uniq])  # başlıksız giriş kısımları yönlendirmeye girmez

    def search(self, query, k=5, must=None, rrf_k=60, pool=50, mode="hybrid", crop_filter=True, exclude_docs=()):
        """mode: 'hybrid+sec' (anlam + kelime + bölüm yönlendirme), 'hybrid' (anlam + kelime),
        'dense' (sadece anlam), 'bm25' (sadece kelime)"""
        q = self.model.encode([self.query_prefix + query], normalize_embeddings=True)[0]
        dense_raw = self.emb @ q
        qc = q - self.mu
        dense_c = self.emb_c @ (qc / np.linalg.norm(qc))
        dense = dense_c if mode.endswith("+c") else dense_raw
        mode = mode.removesuffix("+c")
        sparse = self.bm25.get_scores(tokenize(query))
        # Parçanın skoru = bölümünün soruya benzerliği (aynı bölümdeki parçalar birlikte yükselir);
        # eşitlikte parçanın kendi benzerliği belirleyici olsun diye küçük katkı
        sec_sim = np.where(self.sec_valid, self.sec_emb @ q, -1.0)
        section = sec_sim[self.sec_of] + 0.01 * dense
        signals = {"hybrid+sec": (dense, sparse, section), "hybrid": (dense, sparse), "dense": (dense,),
                   "bm25": (sparse,), "sec": (section,)}[mode]
        allowed = ~self.other_crop if crop_filter else np.ones(len(self.chunks), bool)
        if exclude_docs:
            allowed &= np.array([c["doc"] not in exclude_docs for c in self.chunks])
        if must:
            rx = re.compile(must, re.I)
            allowed = allowed & np.array([bool(rx.search(f"{c['section']} {c['text']}")) for c in self.chunks])
            if not allowed.any():
                return []  # belgelerde hiç geçmiyorsa başka konunun parçalarını getirme (yanlış teşhise yol açar)
        score = np.zeros(len(self.chunks))
        for s in signals:
            order = [i for i in np.argsort(-s) if allowed[i]][:pool]
            for rank, i in enumerate(order):
                score[i] += 1.0 / (rrf_k + rank + 1)
        top = [i for i in np.argsort(-score) if score[i] > 0][:k]
        return [{**self.chunks[i], "score": round(float(score[i]), 4), "dense": round(float(dense_raw[i]), 3)}
                for i in top]

    def for_diagnosis(self, cls, k=6, exclude_docs=()):
        """Teşhis edilen hastalık için belirtiler + mücadele (ilaç, doz, bekleme süresi) parçalarını getirir."""
        if cls == "healthy" or cls not in DISEASES:
            return []
        d = DISEASES[cls]
        queries = [
            f"Domateste {d['name']} hastalık belirtileri ve kültürel önlemler",
            f"Domateste {d['name']} kimyasal mücadele: etkili madde, preparat, doz, son ilaçlama ile hasat arası süre",
        ]
        seen, out = set(), []
        for q in queries:
            for r in self.search(q, k=k, must=d["must"], exclude_docs=exclude_docs):
                if r["id"] not in seen:
                    seen.add(r["id"])
                    out.append(r)
        return sorted(out, key=lambda r: -r["score"])[:k]


def show(results):
    for r in results:
        print(f"\n[{r['score']:.4f} | cos {r['dense']:.3f}] {r['doc_title']} s.{r['pages'][0]}-{r['pages'][1]}")
        print(f"  Bölüm: {r['section'] or '-'}")
        print("  " + r["text"][:500].replace("\n", " ") + ("..." if len(r["text"]) > 500 else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="?")
    ap.add_argument("--diagnosis")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--index", help="dizin klasörü (varsayılan: mevcut en büyük model)")
    args = ap.parse_args()
    r = Retriever(args.index)
    show(r.for_diagnosis(args.diagnosis, k=args.k) if args.diagnosis else r.search(args.query, k=args.k))


if __name__ == "__main__":
    main()


EXPAND_PROMPT = """Bir domates üreticisi şunu yazdı:
"{q}"
Bu anlatıma uyan en olası 1-3 domates hastalığının veya zararlısının Türkçe adını (varsa Latince adıyla) virgülle
ayırarak yaz. Sadece adları yaz, açıklama yapma."""

# Kapalı liste: model ad uydurmak yerine belgelerdeki konulardan seçer
TOPIC_CHOICES = {
    "Mildiyö (geç yanıklık)": "domates mildiyösü Phytophthora infestans",
    "Erken yaprak yanıklığı": "erken yaprak yanıklığı Alternaria solani",
    "Yaprak küfü": "domates yaprak küfü Fulvia fulva",
    "Septorya yaprak lekesi": "septorya yaprak lekesi Septoria lycopersici",
    "Bakteriyel leke": "bakteriyel leke Xanthomonas vesicatoria",
    "Bakteriyel benek": "bakteriyel benek Pseudomonas syringae",
    "Bakteriyel kanser": "bakteriyel kanser Clavibacter michiganensis",
    "Kurşuni küf": "kurşuni küf Botrytis cinerea",
    "Külleme": "külleme Leveillula taurica",
    "Solgunluk ve kök çürüklüğü": "solgunluk kök çürüklüğü Fusarium",
    "Kırmızı örümcek": "kırmızı örümcek Tetranychus urticae",
    "Domates pasakarı": "domates pasakarı Aculops lycopersici",
    "Sarı yaprak kıvırcıklık virüsü ve beyazsinek": "domates sarı yaprak kıvırcıklık virüsü TYLCV Bemisia tabaci beyazsinek",
    "Mozaik virüsü": "domates mozaik virüsü ToMV TMV",
    "Lekeli solgunluk virüsü ve thrips": "domates lekeli solgunluk virüsü TSWV thrips",
    "Domates güvesi": "domates güvesi Tuta absoluta",
    "Yeşilkurt": "yeşilkurt Helicoverpa armigera",
    "Yaprakbiti": "yaprakbiti Myzus persicae Aphis gossypii",
    "Yaprak galerisineği": "yaprak galerisineği Liriomyza",
    "Kök-ur nematodu": "kök ur nematodu Meloidogyne",
    "Besin noksanlığı veya fizyolojik bozukluk": "besin elementi noksanlığı fizyolojik bozukluk",
}
CHOICE_PROMPT = """Bir domates üreticisi şunu yazdı:
"{q}"
Aşağıdaki listeden bu anlatıma en uygun 1 veya 2 seçeneğin NUMARASINI yaz (örnek: 3 veya 3, 7). Başka bir şey yazma.
{options}"""


class QueryExpander:
    """Dil modeliyle sorgu genişletme: belirtilerden olası hastalık/zararlı adlarını tahmin ettirir.
    Arama, orijinal ve genişletilmiş sorgunun sonuçlarını birleştirir (model yanılsa da orijinal sorgu korunur)."""

    def __init__(self, llm, closed=True):
        from mlx_lm import load
        self.closed = closed
        self.model, self.tok = load(llm)
        if "<end_of_turn>" in self.tok.get_vocab():
            self.tok.add_eos_token("<end_of_turn>")
        self.cache = {}

    def __call__(self, query):
        if query not in self.cache:
            from mlx_lm import generate
            from mlx_lm.sample_utils import make_sampler
            names = list(TOPIC_CHOICES)
            if self.closed:
                options = "\n".join(f"{i}. {n}" for i, n in enumerate(names, 1))
                content = CHOICE_PROMPT.format(q=query, options=options)
            else:
                content = EXPAND_PROMPT.format(q=query)
            prompt = self.tok.apply_chat_template([{"role": "user", "content": content}],
                                                  add_generation_prompt=True, tokenize=False)
            out = generate(self.model, self.tok, prompt=prompt, max_tokens=12 if self.closed else 40,
                           sampler=make_sampler(temp=0.0))
            if self.closed:
                picks = [int(n) for n in re.findall(r"\d+", out) if 1 <= int(n) <= len(names)][:2]
                self.cache[query] = " ".join(TOPIC_CHOICES[names[i - 1]] for i in picks)
            else:
                self.cache[query] = re.sub(r"\s+", " ", out.replace("*", "")).strip()[:200]
        return self.cache[query]


def expanded_search(retriever, expander, query, k=5, rrf_k=60, **kw):
    """Orijinal sorgu + (sorgu + tahmin edilen adlar) aramalarını RRF ile birleştir."""
    names = expander(query)
    runs = [retriever.search(query, k=50, **kw), retriever.search(f"{query} {names}", k=50, **kw)]
    score, by_id = {}, {}
    for run in runs:
        for rank, c in enumerate(run):
            score[c["id"]] = score.get(c["id"], 0.0) + 1.0 / (rrf_k + rank + 1)
            by_id[c["id"]] = c
    top = sorted(score, key=lambda i: -score[i])[:k]
    return [{**by_id[i], "score": round(score[i], 4), "expansion": names} for i in top]


RERANK_PROMPT = """Bir domates üreticisinin sorusu:
"{q}"

Teknik talimattan bir metin (bölüm: {section}):
"{text}"

Bu metin, üreticinin anlattığı sorunla (aynı hastalık veya zararlı) doğrudan ilgili mi? Sadece "Evet" veya "Hayır" yaz."""


class LLMReranker:
    """Dil modeliyle yeniden sıralama: aday metni okutup Evet/Hayır olasılık farkını ilgililik skoru yapar.
    Ezberden hastalık adı üretmek yerine verilen metni değerlendirdiği için küçük modellerde daha güvenilir."""

    def __init__(self, llm=None, max_chars=600, model=None, tok=None):
        """llm: model yolu/adı; ya da zaten yüklü model ve tokenizer'ı (model, tok) ver."""
        import mlx.core as mx
        mx.set_cache_limit(512 * 1024 * 1024)
        if model is None:
            from mlx_lm import load
            model, tok = load(llm)
        self.model, self.tok = model, tok
        self.max_chars = max_chars
        self.yes = self.tok.encode("Evet", add_special_tokens=False)[0]
        self.no = self.tok.encode("Hayır", add_special_tokens=False)[0]
        self.cache = {}

    def score(self, query, chunk):
        key = (query, chunk["id"])
        if key not in self.cache:
            import mlx.core as mx
            content = RERANK_PROMPT.format(q=query, section=chunk["section"] or "-", text=chunk["text"][:self.max_chars])
            ids = self.tok.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
            last = self.model(mx.array(ids)[None])[0, -1]  # sadece son pozisyonun dağılımı lazım
            self.cache[key] = float(last[self.yes] - last[self.no])
            del last
            mx.clear_cache()  # Gemma'nın 262k kelimelik çıktısı her çağrıda ~300 MB; önbellekte birikip belleği şişiriyor
        return self.cache[key]

    def rerank(self, query, candidates, combine=True, rrf_k=60):
        """combine=True: LLM sırası ile orijinal sıra RRF ile birleştirilir (model yanılırsa orijinal korunur)."""
        s = [self.score(query, c) for c in candidates]
        llm_order = sorted(range(len(candidates)), key=lambda i: -s[i])
        if not combine:
            return [candidates[i] for i in llm_order]
        tot = {i: 1.0 / (rrf_k + r + 1) for r, i in enumerate(range(len(candidates)))}
        for r, i in enumerate(llm_order):
            tot[i] += 1.0 / (rrf_k + r + 1)
        return [candidates[i] for i in sorted(tot, key=lambda i: -tot[i])]
