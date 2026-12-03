"""Domates yaprak hastalığı sınıflandırıcısını eğitir (ImageNet'te önceden eğitilmiş modeli fine-tune eder).

Kullanım:
    python scripts/train_classifier.py --model efficientnet_b0 --epochs 5
Çıktılar models/ altına yazılır: model ağırlıkları, metrikler (json), karışıklık matrisi (png).
"""
import argparse
import io
import json
import time
import zipfile
from pathlib import Path

import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class ZipImages(Dataset):
    """Fotoğrafları tek zip dosyasından okur. Zip her worker'da ayrı açılır."""

    def __init__(self, zip_path, items, class_to_idx, transform):
        self.zip_path, self.items, self.c2i, self.tf = zip_path, items, class_to_idx, transform
        self._zf = None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        if self._zf is None:
            self._zf = zipfile.ZipFile(self.zip_path)
        arc, cls = self.items[i]
        img = Image.open(io.BytesIO(self._zf.read(arc)))
        img.draft("RGB", (448, 448))  # büyük JPEG'leri küçültülmüş çözerek hızlandırır
        img = img.convert("RGB")
        return self.tf(img), self.c2i[cls]


def run_epoch(model, loader, device, criterion, optimizer=None, scheduler=None):
    train = optimizer is not None
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    preds, labels = [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
            p = out.argmax(1)
            total += y.numel()
            correct += (p == y).sum().item()
            loss_sum += loss.item() * y.numel()
            preds.append(p.cpu())
            labels.append(y.cpu())
    return loss_sum / total, correct / total, torch.cat(preds).numpy(), torch.cat(labels).numpy()


def save_confusion(cm, names, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    for i in range(len(names)):
        for j in range(len(names)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title("Test seti karışıklık matrisi")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="efficientnet_b0")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    torch.manual_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    meta = json.loads((DATA / "splits.json").read_text())
    classes = meta["classes"]
    c2i = {c: i for i, c in enumerate(classes)}
    zip_path = DATA / "tomato.zip"

    train_tf = T.Compose([
        T.RandomResizedCrop(args.img, scale=(0.6, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(20),
        T.ColorJitter(0.3, 0.3, 0.3, 0.03),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])
    eval_tf = T.Compose([T.Resize(args.img), T.CenterCrop(args.img), T.ToTensor(), T.Normalize(MEAN, STD)])

    def loader(split, tf, shuffle):
        ds = ZipImages(zip_path, meta["splits"][split], c2i, tf)
        return DataLoader(ds, batch_size=args.batch, shuffle=shuffle, num_workers=args.workers,
                          persistent_workers=args.workers > 0)

    train_dl = loader("train", train_tf, True)
    val_dl = loader("val", eval_tf, False)
    test_dl = loader("test", eval_tf, False)

    model = timm.create_model(args.model, pretrained=True, num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * len(train_dl), pct_start=0.15)

    MODELS.mkdir(exist_ok=True)
    out_path = MODELS / f"tomato_{args.model}.pt"
    best_acc, history = 0.0, []
    print(f"cihaz={device} model={args.model} train={len(train_dl.dataset)} val={len(val_dl.dataset)} "
          f"test={len(test_dl.dataset)}", flush=True)

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc, _, _ = run_epoch(model, train_dl, device, criterion, optimizer, scheduler)
        va_loss, va_acc, _, _ = run_epoch(model, val_dl, device, criterion)
        dt = time.time() - t0
        history.append(dict(epoch=ep, train_loss=tr_loss, train_acc=tr_acc, val_loss=va_loss, val_acc=va_acc, sec=dt))
        print(f"epoch {ep}/{args.epochs}  train_loss={tr_loss:.3f} train_acc={tr_acc:.4f}  "
              f"val_loss={va_loss:.3f} val_acc={va_acc:.4f}  ({dt:.0f} sn)", flush=True)
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save({"model": args.model, "img": args.img, "classes": classes,
                        "classes_tr": meta["classes_tr"], "state_dict": model.state_dict()}, out_path)

    # En iyi model ile test
    ckpt = torch.load(out_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    te_loss, te_acc, preds, labels = run_epoch(model, test_dl, device, criterion)
    report = classification_report(labels, preds, target_names=classes, digits=4, output_dict=True)
    print(f"\nTEST  acc={te_acc:.4f}  macro_f1={report['macro avg']['f1-score']:.4f}")
    print(classification_report(labels, preds, target_names=classes, digits=4))

    cm = confusion_matrix(labels, preds)
    save_confusion(cm, classes, MODELS / f"tomato_{args.model}_confusion.png")
    (MODELS / f"tomato_{args.model}_metrics.json").write_text(json.dumps(
        {"args": vars(args), "history": history, "best_val_acc": best_acc, "test_acc": te_acc,
         "report": report, "confusion": cm.tolist(), "classes": classes}, indent=1))


if __name__ == "__main__":
    main()
