"""Uçtan uca hız ölçümü (Apple Silicon, MLX + PyTorch MPS).

Ölçülenler: sınıflandırıcı (fotoğraf başına), OOD kontrolü dahil; arama (soru başına); dil modeli (token/sn ve toplam).

Kullanım:
    python scripts/benchmark.py --image foto.jpg [--llm mlx-community/gemma-3-1b-it-4bit]
"""
import argparse
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def timeit(fn, n=10, warmup=2):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--llm", default=None)
    args = ap.parse_args()

    from assistant import Assistant
    from PIL import Image
    from predict import Classifier

    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    mem = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) // 2**30
    res = {"cihaz": f"{chip}, {mem} GB, macOS {platform.mac_ver()[0]}"}

    img = Image.open(args.image).convert("RGB")
    clf = Classifier()
    res["sınıflandırıcı_ms"] = round(timeit(lambda: clf.predict(img)) * 1000, 1)
    res["dikkat_haritası_ms"] = round(timeit(lambda: clf.explain(img), n=5) * 1000, 1)

    a = Assistant(llm=args.llm, load_classifier=False)
    res["arama_ms"] = round(timeit(lambda: a.retriever.search("yapraklarda kahverengi halkalı lekeler var")) * 1000, 1)

    from mlx_lm import generate

    prompt = a.tok.apply_chat_template([{"role": "user", "content": "Domateste mildiyö nedir? Üç cümleyle anlat."}],
                                       add_generation_prompt=True, tokenize=False)
    generate(a.model, a.tok, prompt=prompt, max_tokens=16)  # ısınma
    t = time.perf_counter()
    out = generate(a.model, a.tok, prompt=prompt, max_tokens=200)
    dt = time.perf_counter() - t
    n_tok = len(a.tok.encode(out))
    res["dil_modeli"] = a.llm_name
    res["dil_modeli_token_sn"] = round(n_tok / dt, 1)

    clf_res = clf.predict(img)
    a.classifier = clf
    t = time.perf_counter()
    r = a.answer(image=img, question="Ne yapmalıyım?")
    res["uçtan_uca_cevap_sn"] = round(time.perf_counter() - t, 1)
    res["teşhis"] = clf_res["top"][0]["name_tr"]
    print(json.dumps(res, ensure_ascii=False, indent=1))
    name = Path(a.llm_name.split(" ")[0]).name
    (ROOT / "data" / "eval" / f"benchmark_{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    _ = r


if __name__ == "__main__":
    main()
