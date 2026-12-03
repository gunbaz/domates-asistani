"""Eğitilmiş sınıflandırıcıyı PlantDoc'taki gerçek tarla fotoğraflarıyla test eder.

PlantDoc hiç eğitimde kullanılmadı; train/ ve test/ klasörlerinin ikisi de değerlendirmeye girer.
PlantDoc'ta "Target Spot" sınıfı yok, kırmızı örümcekte sadece 2 fotoğraf var.

Kullanım:
    python scripts/eval_field.py <plantdoc_klasörü> [--ckpt models/tomato_efficientnet_b0.pt]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parent.parent
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

# PlantDoc klasör adı -> bizim sınıf adımız
PLANTDOC_MAP = {
    "Tomato Early blight leaf": "early_blight",
    "Tomato Septoria leaf spot": "septoria_leaf_spot",
    "Tomato leaf": "healthy",
    "Tomato leaf bacterial spot": "bacterial_spot",
    "Tomato leaf late blight": "late_blight",
    "Tomato leaf mosaic virus": "mosaic_virus",
    "Tomato leaf yellow virus": "yellow_leaf_curl_virus",
    "Tomato mold leaf": "leaf_mold",
    "Tomato two spotted spider mites leaf": "spider_mites",
}
THRESHOLDS = (0.4, 0.5, 0.6, 0.7, 0.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plantdoc", type=Path)
    ap.add_argument("--ckpt", type=Path, default=ROOT / "models" / "tomato_efficientnet_b0.pt")
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu")
    classes = ckpt["classes"]
    c2i = {c: i for i, c in enumerate(classes)}
    model = timm.create_model(ckpt["model"], pretrained=False, num_classes=len(classes),
                              **ckpt.get("model_kwargs", {}))
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)
    tf = T.Compose([T.Resize(ckpt["img"]), T.CenterCrop(ckpt["img"]), T.ToTensor(), T.Normalize(MEAN, STD)])

    items, skipped = [], 0
    for split in ("train", "test"):
        for folder, cls in PLANTDOC_MAP.items():
            d = args.plantdoc / split / folder
            if not d.is_dir():
                continue
            for p in sorted(d.iterdir()):
                if p.name.startswith("."):
                    continue
                items.append((p, c2i[cls]))

    probs, labels = [], []
    with torch.no_grad():
        for i in range(0, len(items), 32):
            batch, ys = [], []
            for p, y in items[i:i + 32]:
                try:
                    batch.append(tf(Image.open(p).convert("RGB")))
                    ys.append(y)
                except Exception:
                    skipped += 1
            if batch:
                out = model(torch.stack(batch).to(device)).softmax(1).cpu()
                probs.append(out)
                labels += ys
    probs = torch.cat(probs).numpy()
    labels = np.array(labels)
    preds = probs.argmax(1)
    conf = probs.max(1)
    top3 = np.mean([labels[i] in np.argsort(-probs[i])[:3] for i in range(len(labels))])

    present = sorted(set(labels.tolist()))
    names = [classes[i] for i in present]
    report = classification_report(labels, preds, labels=present, target_names=names, digits=4,
                                   output_dict=True, zero_division=0)
    acc = float((preds == labels).mean())

    print(f"fotoğraf={len(labels)} atlanan={skipped}")
    print(f"TARLA  top1_acc={acc:.4f}  top3_acc={top3:.4f}  macro_f1={report['macro avg']['f1-score']:.4f}")
    print(classification_report(labels, preds, labels=present, target_names=names, digits=4, zero_division=0))

    print("Güven eşiği analizi (eşiğin altındakilere 'emin değilim' denirse):")
    thr_rows = []
    for t in THRESHOLDS:
        m = conf >= t
        cov = float(m.mean())
        a = float((preds[m] == labels[m]).mean()) if m.any() else float("nan")
        thr_rows.append({"threshold": t, "coverage": cov, "accuracy_when_confident": a})
        print(f"  eşik {t:.1f}: cevap verilen oran={cov:.2%}  bu cevapların doğruluğu={a:.2%}")

    # Neyle karıştırıyor?
    pred_counts = np.bincount(preds, minlength=len(classes))
    print("\nTahmin dağılımı:", {classes[i]: int(n) for i, n in enumerate(pred_counts) if n})

    cm = confusion_matrix(labels, preds, labels=list(range(len(classes))))
    stem = args.ckpt.stem
    out_dir = args.ckpt.parent
    from train_classifier import save_confusion  # aynı çizim fonksiyonu
    save_confusion(cm, classes, out_dir / f"{stem}_field_confusion.png")
    (out_dir / f"{stem}_field_metrics.json").write_text(json.dumps({
        "n": int(len(labels)), "skipped": skipped, "top1_acc": acc, "top3_acc": float(top3),
        "report": report, "thresholds": thr_rows, "confusion": cm.tolist(), "classes": classes,
    }, indent=1))


if __name__ == "__main__":
    main()
