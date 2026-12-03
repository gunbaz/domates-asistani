"""Uçtan uca domates hastalık asistanı.

Fotoğraf -> sınıflandırıcı (DINOv2) -> teşhis + güven
         -> RAG: resmi teknik talimatlardan ilgili parçalar
         -> yerel dil modeli (MLX): sade Türkçe, kaynak numaralı cevap

Dil modeli SADECE verilen kaynaklardan cevap verir. İlaç adı / doz / hasat aralığı dil modeline YAZDIRILMAZ:
teknik talimatların ilaç eklerinden çıkarılmış tablodan (data/pesticides.json) doğrudan eklenir.

Kullanım:
    python scripts/assistant.py --image yaprak.jpg --note "serada, son haftalarda çok nemli"
    python scripts/assistant.py --question "kırmızı örümcek için ilaçlama eşiği nedir?"
"""
import argparse
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL_MODELS = Path.home() / ".cache" / "bitki-models"  # curl ile kaldığı yerden devam ederek indirilen modeller
LLM_PREFERENCE = [str(LOCAL_MODELS / "gemma-3-text-4b-it-4bit"), "mlx-community/gemma-3-text-4b-it-4bit",
                  "mlx-community/gemma-3-1b-it-4bit"]


def default_llm():
    """İndirilmiş en büyük modeli seç."""
    import json as _json

    from huggingface_hub import try_to_load_from_cache

    def weights_ready(m):
        if Path(m).is_dir():
            idx = Path(m) / "model.safetensors.index.json"
            shards = set(_json.loads(idx.read_text())["weight_map"].values()) if idx.exists() else {"model.safetensors"}
            return all((Path(m) / f).exists() and not (Path(m) / f).with_suffix(".incomplete").exists() for f in shards) \
                and (Path(m) / ".complete").exists()
        idx = try_to_load_from_cache(m, "model.safetensors.index.json")
        if isinstance(idx, str):  # parçalı ağırlıklar: hepsi inmiş olmalı
            shards = set(_json.loads(Path(idx).read_text())["weight_map"].values())
            return all(isinstance(try_to_load_from_cache(m, f), str) for f in shards)
        return isinstance(try_to_load_from_cache(m, "model.safetensors"), str)

    for m in LLM_PREFERENCE:
        if weights_ready(m):
            return m
    return LLM_PREFERENCE[-1]


DEFAULT_LLM = None  # None -> default_llm()

SYSTEM = """Sen Türkiye'deki domates üreticilerine yardım eden bir bitki koruma asistanısın.
Kurallar:
- SADECE aşağıda numaralandırılmış KAYNAKLAR'daki bilgiyi kullan.
- HER maddenin sonuna bilgiyi aldığın kaynağın numarasını köşeli parantezle yaz, örn. [2] veya [1][3]. Kaynak numarası
  olmayan madde yazma.
- İlaç (etken madde) adı, doz veya hasat öncesi bekleme süresi YAZMA; "Ek 1'de verilmiştir" gibi ifadeleri aktarma.
  İlaçlar cevabın altına resmi tablodan ayrıca eklenecek.
- Üretici açık alan mı sera mı belirttiyse sadece ona uygun önlemleri yaz (açık alanda "serayı havalandır" deme).
- Sade, kısa Türkçe kullan; üreticiye "sen" diye hitap et. "Şekil 3" gibi şekil numaralarını yazma. Tekrar etme.
- Kaynaklar soruyu karşılamıyorsa bunu açıkça söyle ve il/ilçe tarım müdürlüğüne danışmasını öner.
- Teşhis güveni düşükse kesin konuşma; daha net fotoğraf iste.
- Fotoğraf analizindeki teşhisi başka bir hastalıkla DEĞİŞTİRME.
Cevabı şu dört başlıkla, her başlık altında kısa maddelerle yaz:
**Olası sorun** (1-2 madde: teşhis, güven ve neden olduğu)
**Kontrol et** (2-4 madde: bitkide bakılacak belirtiler)
**Hemen yapılacaklar** (3-6 madde: kültürel önlemler)
**İlaçlama zamanı** (1-3 madde: ne zaman başlanır, nelere dikkat edilir)
Örnek madde biçimi:
- Hastalıklı bitki artıklarını tarladan uzaklaştır ve imha et [2]."""


OPEN_FIELD = re.compile(r"açık\s*alan|tarla|bahçe", re.I)
GREENHOUSE = re.compile(r"\bsera|örtü\s*altı|örtüaltı", re.I)


def setting_excludes(text):
    """Üretici yetiştirme ortamını belirttiyse diğer ortamın talimatını aramadan çıkar."""
    if OPEN_FIELD.search(text) and not GREENHOUSE.search(text):
        return ("ortualti_entegre.pdf",)
    if GREENHOUSE.search(text) and not OPEN_FIELD.search(text):
        return ("acik_alan_domates_entegre.pdf",)
    return ()


ANNEX_REF = re.compile(r"[^.\n]*\bEk\s*\d+\s*[’'`]?\s*(?:de|da|te|ta)?\b[^.\n]*(?:verilmiş|bulun)[^.\n]*\.?\)?", re.I)


def strip_annex_refs(text):
    """'Dozlar Ek 3'te verilmiştir' gibi kullanıcıya anlamsız ek atıflarını çıkar (ilaçlar tabloyla ayrıca veriliyor)."""
    out = ANNEX_REF.sub("", text)
    out = re.sub(r"[ \t]*\(\s*\)", "", out)
    # hâlâ "Ek N" geçen madde/başlık satırları ("Ek 3'teki ürünleri kullan", "**Ek 1 (İlaçlar)**") tamamen çıkar
    return "\n".join(ln for ln in out.splitlines() if not re.search(r"\bEk\s*\d", ln, re.I))


def no_source_answer(diag):
    if diag and diag.get("ood"):
        return ("**Fotoğraf bir domates yaprağı olarak tanınmadı.** Tek bir domates yaprağını yakından, gün ışığında ve "
                "lekeli kısmı görünecek şekilde tekrar çek.")
    name = diag["top"][0]["name_tr"] if diag else "Sorduğun konu"
    return (f"**{name}** hakkında elimdeki resmi teknik talimatlarda (TAGEM) bilgi bulunmuyor, bu yüzden tavsiye "
            "uydurmuyorum. Teşhisi ve mücadeleyi **il/ilçe tarım ve orman müdürlüğüne** danış; mümkünse hastalıklı "
            "yaprak örneğini götür.")


def format_sources(chunks):
    lines = []
    for i, c in enumerate(chunks, 1):
        p = c["pages"]
        page = f"s.{p[0]}" if p[0] == p[1] else f"s.{p[0]}-{p[1]}"
        lines.append(f"[{i}] ({c['doc_title']}, {page}; bölüm: {c['section'] or '-'})\n{c['text']}")
    return "\n\n".join(lines)


class Assistant:
    def __init__(self, llm=DEFAULT_LLM, classifier_ckpt=None, load_classifier=True, adapter=None, rerank=None):
        from mlx_lm import load
        from pesticides import PesticideTable
        from rag import Retriever

        self.retriever = Retriever()
        self.pesticides = PesticideTable()
        self.classifier = None
        if load_classifier:
            from predict import DEFAULT_CKPT, Classifier
            self.classifier = Classifier(classifier_ckpt or DEFAULT_CKPT)
        self.llm_name = llm or default_llm()
        self.model, self.tok = load(self.llm_name, adapter_path=str(adapter) if adapter else None)
        if adapter:
            self.llm_name += f" + LoRA({Path(adapter).name})"
        # Yeniden sıralama sadece 4B ile (1B'de test setinde sonucu kötüleştirdi); fotoğrafsız metin sorularında kullanılır
        if rerank is None:
            rerank = "1b" not in self.llm_name.lower()
        self.reranker = None
        if rerank:
            from rag import LLMReranker
            self.reranker = LLMReranker(model=self.model, tok=self.tok)
        # Gemma sohbet turunu <end_of_turn> ile bitirir; mlx-lm varsayılanda sadece <eos>'ta durur
        for stop in ("<end_of_turn>", "<|im_end|>", "<|eot_id|>"):
            if stop in self.tok.get_vocab():
                self.tok.add_eos_token(stop)

    temperature = 0.2

    def generate(self, messages, max_tokens=700, temp=None, repetition_penalty=1.15):
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        prompt = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        temp = self.temperature if temp is None else temp
        out = generate(self.model, self.tok, prompt=prompt, max_tokens=max_tokens, sampler=make_sampler(temp=temp),
                       logits_processors=make_logits_processors(repetition_penalty=repetition_penalty), verbose=False)
        # küçük modellerde kalan tekrar satırlarını ayıkla
        seen, lines = set(), []
        for line in out.splitlines():
            key = re.sub(r"\W+", "", line.lower())
            if key and len(key) > 20 and key in seen:
                continue
            seen.add(key)
            lines.append(line)
        return "\n".join(lines)

    def answer(self, image=None, note="", question="", k=6):
        t0 = time.time()
        diag = self.classifier.predict(image) if (image is not None and self.classifier) else None
        chunks, seen = [], set()

        def add(rs):
            for c in rs:
                if c["id"] not in seen and len(chunks) < k:
                    seen.add(c["id"])
                    chunks.append(c)

        text_q = " ".join(x for x in (question, note) if x).strip()
        excl = setting_excludes(text_q)
        diag_found = True
        if diag and diag.get("ood"):
            pass  # domates yaprağı değil: teşhise göre kaynak getirme
        elif diag:
            top = diag["top"][0]
            if diag["confident"]:
                diag_found = bool(self.retriever.for_diagnosis(top["class"], k=1))
                add(self.retriever.for_diagnosis(top["class"], k=k - 2 if (note or question) else k, exclude_docs=excl))
            else:  # emin değilse ilk iki olasılığa da biraz kaynak getir
                for p in diag["top"][:2]:
                    add(self.retriever.for_diagnosis(p["class"], k=2, exclude_docs=excl))
        if text_q:
            from rag import DISEASES
            cls = diag["top"][0]["class"] if (diag and diag["confident"] and not diag.get("ood")) else None
            if cls in DISEASES:  # teşhis belliyse not/soru o hastalık bağlamında aransın
                add(self.retriever.search(f"Domateste {DISEASES[cls]['name']}: {text_q}", k=k,
                                          must=DISEASES[cls]["must"], exclude_docs=excl))
            else:
                cands = self.retriever.search(f"Domates {text_q}", k=10, exclude_docs=excl)
                from rag import mentions_known_topic
                # teşhis yok, sadece metin ve soruda hastalık/zararlı adı geçmiyor: dil modeliyle yeniden sırala
                if self.reranker is not None and not chunks and not mentions_known_topic(text_q):
                    cands = self.reranker.rerank(text_q, cands, combine=False)
                add(cands[:k])

        parts = []
        if diag and diag.get("ood"):
            parts.append("FOTOĞRAF ANALİZİ: Fotoğraf bir domates yaprağı olarak TANINMADI (başka bir bitki veya nesne "
                         "olabilir). Teşhis koyma; üreticiden tek bir domates yaprağını yakından, gün ışığında "
                         "çekmesini iste.")
        elif diag:
            tops = ", ".join(f"{p['name_tr']} %{p['prob'] * 100:.0f}" for p in diag["top"])
            status = "GÜVENİLİR" if diag["confident"] else f"DÜŞÜK GÜVEN (eşik %{diag['threshold'] * 100:.0f})"
            parts.append(f"FOTOĞRAF ANALİZİ ({status}): {tops}")
            if diag["top"][0]["class"] == "healthy" and diag["confident"]:
                parts.append("Model yaprağı sağlıklı görüyor.")
            elif diag["confident"] and not diag_found:
                parts.append(f"NOT: '{diag['top'][0]['name_tr']}' hastalığı mevcut resmi teknik talimatlarda yer "
                             "almıyor. Bunu açıkça söyle, genel önlemler için il/ilçe tarım müdürlüğüne yönlendir; "
                             "başka bir hastalığın bilgisini bu hastalığınmış gibi verme.")
        if note:
            parts.append(f"ÜRETİCİNİN NOTU: {note}")
        if question:
            parts.append(f"SORU: {question}")
        user = (SYSTEM + "\n\n" + "\n".join(parts) + "\n\nKAYNAKLAR:\n" +
                (format_sources(chunks) if chunks else "(kaynak bulunamadı)") +
                "\n\nGÖREV: Yukarıdaki kurallara ve kaynaklara göre üreticiye cevabını şimdi yaz. "
                "Kuralları tekrar etme, doğrudan cevapla.")
        # Tek kullanıcı mesajı: küçük modeller (Gemma) ayrı sistem mesajını sohbet sanabiliyor
        if chunks:
            answer = strip_annex_refs(self.generate([{"role": "user", "content": user}]))
        else:  # kaynak yoksa dil modeli çağrılmaz: uydurma yerine dürüstçe "bilmiyorum"
            answer = no_source_answer(diag)

        # İlaç tablosu: güvenilir teşhis varsa o sınıf için; yoksa soruda geçen konu adına göre
        table_cls, rows = None, []
        if diag and diag["confident"] and not diag.get("ood"):
            table_cls = diag["top"][0]["class"]
            rows = self.pesticides.for_class(table_cls)
        if not rows and text_q:
            rows = self.pesticides.for_text(text_q)
        table = self.pesticides.markdown(rows, cls=table_cls)
        return {"diagnosis": diag, "sources": chunks, "answer": answer.strip(), "prompt": user, "pesticide_table": table,
                "pesticide_rows": rows, "seconds": round(time.time() - t0, 1), "llm": self.llm_name}


def print_result(r):
    print("=" * 70)
    if r["diagnosis"]:
        d = r["diagnosis"]
        print("Teşhis:", ", ".join(f"{p['name_tr']} %{p['prob'] * 100:.0f}" for p in d["top"]),
              "" if d["confident"] else "(düşük güven)")
    print("-" * 70)
    print(r["answer"])
    if r["pesticide_table"]:
        print("\nİLAÇLI MÜCADELE (resmi tablodan):\n" + r["pesticide_table"])
    print("-" * 70)
    for i, c in enumerate(r["sources"], 1):
        print(f"[{i}] {c['doc_title']}, s.{c['pages'][0]}-{c['pages'][1]} — {c['section'][:70]}")
    print(f"({r['seconds']} sn, {r['llm']})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path)
    ap.add_argument("--note", default="")
    ap.add_argument("--question", default="")
    ap.add_argument("--llm", default=DEFAULT_LLM)
    ap.add_argument("--adapter", type=Path, help="LoRA adaptör klasörü (örn. models/lora_gemma1b)")
    args = ap.parse_args()
    a = Assistant(llm=args.llm, load_classifier=args.image is not None, adapter=args.adapter)
    print_result(a.answer(image=args.image, note=args.note, question=args.question))


if __name__ == "__main__":
    main()
