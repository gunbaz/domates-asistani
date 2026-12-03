"""PlantDoc domates tarla fotoğraflarını tek zip'e paketler, kopyaları ayıklar ve 5 kat (fold) bölmesi yapar.

PlantDoc'un kendi train/test ayrımı kullanılmaz (domateste test sadece ~69 fotoğraf).
Bunun yerine tüm fotoğraflar sınıf oranları korunarak 5 kata bölünür (çapraz doğrulama için).

Kullanım:
    python scripts/prepare_plantdoc.py <plantdoc_klasörü> data
"""
import hashlib
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from eval_field import PLANTDOC_MAP
from PIL import Image
from sklearn.model_selection import StratifiedKFold

N_FOLDS = 5
SEED = 42


def main(src: Path, out: Path) -> None:
    by_hash = {}
    conflicts = 0
    for split in ("train", "test"):
        for folder, cls in PLANTDOC_MAP.items():
            d = src / split / folder
            if not d.is_dir():
                continue
            for p in sorted(d.iterdir()):
                if p.name.startswith("."):
                    continue
                data = p.read_bytes()
                try:
                    Image.open(p).convert("RGB")
                except Exception:
                    continue
                h = hashlib.md5(data).hexdigest()
                if h in by_hash:
                    if by_hash[h][1] != cls:
                        conflicts += 1
                        by_hash[h] = (by_hash[h][0], None)  # farklı etiketli kopya: güvenilmez, at
                    continue
                by_hash[h] = (p, cls)

    items = [(p, cls, h) for h, (p, cls) in by_hash.items() if cls is not None]
    items.sort(key=lambda t: t[2])
    labels = [cls for _, cls, _ in items]

    # Sadece 2 örneği olan sınıflar (kırmızı örümcek) her kata düşemez; onları kat dışında, eğitimde tutarız.
    counts = Counter(labels)
    cv_idx = [i for i, c in enumerate(labels) if counts[c] >= N_FOLDS]
    folds = [-1] * len(items)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for f, (_, te) in enumerate(skf.split(cv_idx, [labels[i] for i in cv_idx])):
        for j in te:
            folds[cv_idx[j]] = f

    records = []
    with zipfile.ZipFile(out / "plantdoc_tomato.zip", "w", compression=zipfile.ZIP_STORED) as zf:
        for (p, cls, h), f in zip(items, folds):
            arc = f"{cls}/{h}{p.suffix.lower()}"
            zf.write(p, arc)
            records.append({"arc": arc, "cls": cls, "fold": f, "source": f"{p.parent.parent.name}/{p.parent.name}/{p.name}"})

    (out / "plantdoc_folds.json").write_text(json.dumps({"n_folds": N_FOLDS, "seed": SEED, "items": records},
                                                        ensure_ascii=False, indent=1))
    raw = sum(1 for s in ("train", "test") for f in PLANTDOC_MAP if (src / s / f).is_dir()
              for p in (src / s / f).iterdir() if not p.name.startswith("."))
    print(f"ham={raw} benzersiz={len(records)} farklı_etiketli_kopya={conflicts}")
    per = defaultdict(Counter)
    for r in records:
        per[r["fold"]][r["cls"]] += 1
    for f in sorted(per):
        print(f"kat {f:2d}: {sum(per[f].values()):4d}  " + ", ".join(f"{k}={v}" for k, v in sorted(per[f].items())))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
