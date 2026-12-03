"""PlantVillage domates fotoğraflarını tek bir zip'e paketler ve train/val/test bölmesi yapar.

exFAT diskte binlerce küçük dosya çok yer kapladığı için fotoğraflar tek zip içinde tutulur.

Kullanım:
    python scripts/prepare_data.py <kaynak_klasör> <çıktı_klasörü>
"""
import json
import random
import sys
import zipfile
from collections import Counter
from pathlib import Path

SEED = 42
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Klasör adı -> kısa sınıf adı (ve Türkçe karşılığı, ileride arayüzde kullanmak için)
CLASSES = {
    "Tomato___Bacterial_spot": ("bacterial_spot", "Bakteriyel leke"),
    "Tomato___Early_blight": ("early_blight", "Erken yanıklık (Alternaria)"),
    "Tomato___Late_blight": ("late_blight", "Mildiyö (geç yanıklık)"),
    "Tomato___Leaf_Mold": ("leaf_mold", "Yaprak küfü"),
    "Tomato___Septoria_leaf_spot": ("septoria_leaf_spot", "Septorya yaprak lekesi"),
    "Tomato___Spider_mites Two-spotted_spider_mite": ("spider_mites", "Kırmızı örümcek"),
    "Tomato___Target_Spot": ("target_spot", "Hedef leke"),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": ("yellow_leaf_curl_virus", "Sarı yaprak kıvırcıklık virüsü (TYLCV)"),
    "Tomato___Tomato_mosaic_virus": ("mosaic_virus", "Domates mozaik virüsü (ToMV)"),
    "Tomato___healthy": ("healthy", "Sağlıklı"),
}


def main(src: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    splits = {"train": [], "val": [], "test": []}

    with zipfile.ZipFile(out / "tomato.zip", "w", compression=zipfile.ZIP_STORED) as zf:
        for folder, (cls, _) in CLASSES.items():
            files = sorted(
                p for p in (src / folder).iterdir()
                if p.is_file() and not p.name.startswith(".")  # macOS ._ dosyalarını atla
            )
            rng.shuffle(files)
            n = len(files)
            n_val, n_test = round(n * VAL_RATIO), round(n * TEST_RATIO)
            parts = {
                "val": files[:n_val],
                "test": files[n_val:n_val + n_test],
                "train": files[n_val + n_test:],
            }
            for split, items in parts.items():
                for p in items:
                    arc = f"{cls}/{p.name}"
                    zf.write(p, arc)
                    splits[split].append([arc, cls])

    meta = {
        "classes": [c for c, _ in CLASSES.values()],
        "classes_tr": {c: tr for c, tr in CLASSES.values()},
        "seed": SEED,
        "splits": splits,
    }
    (out / "splits.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))

    for split, items in splits.items():
        counts = Counter(c for _, c in items)
        print(f"{split:5s} {len(items):6d}  " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
