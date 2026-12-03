"""PlantVillage (laboratuvar) + PlantDoc (tarla) fotoğraflarıyla karışık eğitim, 5 katlı çapraz doğrulama.

Her katta: PlantVillage eğitim seti + PlantDoc'un diğer 4 katı ile eğitilir,
PlantDoc'un ayrılan katında (tarla) ve PlantVillage test setinde (laboratuvar) ölçülür.
Aynı kat, karşılaştırma için ilk modelle (sadece PlantVillage) de ölçülür.
Erken durdurma yok: test katına bakarak model seçmemek için son epoch kullanılır.

Kullanım:
    python scripts/train_mixed.py                    # 5 kat + tüm veriyle son model
    python scripts/train_mixed.py --folds 0 --epochs 1 --max-steps 5 --no-final   # hızlı deneme
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from torchvision import transforms as T
from train_classifier import DATA, MEAN, MODELS, STD, ZipImages, save_confusion

THRESHOLDS = (0.4, 0.5, 0.6, 0.7, 0.8)


def build_tf(img):
    train_tf = T.Compose([
        T.RandomResizedCrop(img, scale=(0.25, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(30),
        T.ColorJitter(0.4, 0.4, 0.4, 0.05),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.3),
        T.RandomGrayscale(p=0.05),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])
    eval_tf = T.Compose([T.Resize(img), T.CenterCrop(img), T.ToTensor(), T.Normalize(MEAN, STD)])
    return train_tf, eval_tf


@torch.no_grad()
def predict(model, ds, device, batch=64, workers=4):
    model.eval()
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers)
    probs, labels = [], []
    for x, y in dl:
        probs.append(model(x.to(device)).softmax(1).cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def summarize(probs, labels):
    preds = probs.argmax(1)
    top3 = np.mean([labels[i] in np.argsort(-probs[i])[:3] for i in range(len(labels))])
    return {
        "acc": float((preds == labels).mean()),
        "top3": float(top3),
        "macro_f1": float(f1_score(labels, preds, labels=sorted(set(labels.tolist())), average="macro", zero_division=0)),
    }


def model_kwargs(args):
    # ViT/DINOv2 modelleri farklı çözünürlükte eğitilmiş; konum gömmelerini bizim boyuta uyarla
    return {"img_size": args.img} if args.model.startswith("vit_") else {}


def train_one(args, train_ds, n_pv, n_pd, n_classes, device):
    # Her epoch'ta örneklerin ~pd_share kadarı tarla fotoğrafı olsun
    w = np.concatenate([np.full(n_pv, (1 - args.pd_share) / n_pv), np.full(n_pd, args.pd_share / n_pd)])
    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=n_pv, replacement=True)
    dl = DataLoader(train_ds, batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                    persistent_workers=args.workers > 0, drop_last=True)
    steps_per_epoch = min(len(dl), args.max_steps) if args.max_steps else len(dl)

    model = timm.create_model(args.model, pretrained=True, num_classes=n_classes, **model_kwargs(args)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch,
                                                pct_start=0.15)
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, n, correct, loss_sum = time.time(), 0, 0, 0.0
        for step, (x, y) in enumerate(dl):
            if step >= steps_per_epoch:
                break
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            n += y.numel()
            correct += (out.argmax(1) == y).sum().item()
            loss_sum += loss.item() * y.numel()
        print(f"   epoch {ep}/{args.epochs} loss={loss_sum / n:.3f} acc={correct / n:.4f} ({time.time() - t0:.0f} sn)",
              flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="efficientnet_b0")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--pd-share", type=float, default=0.3, help="her epoch'ta tarla fotoğrafı oranı")
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    ap.add_argument("--max-steps", type=int, default=0, help="hızlı deneme için epoch başına adım sınırı")
    ap.add_argument("--no-final", action="store_true")
    ap.add_argument("--final-only", action="store_true", help="çapraz doğrulamayı atla, sadece son modeli eğit")
    ap.add_argument("--baseline", type=Path, default=MODELS / "tomato_efficientnet_b0.pt")
    args = ap.parse_args()

    torch.manual_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    pv = json.loads((DATA / "splits.json").read_text())
    pd_meta = json.loads((DATA / "plantdoc_folds.json").read_text())
    classes = pv["classes"]
    c2i = {c: i for i, c in enumerate(classes)}
    train_tf, eval_tf = build_tf(args.img)
    pv_zip, pd_zip = DATA / "tomato.zip", DATA / "plantdoc_tomato.zip"
    pd_items = [[r["arc"], r["cls"]] for r in pd_meta["items"]]
    pd_folds = np.array([r["fold"] for r in pd_meta["items"]])
    pv_train = ZipImages(pv_zip, pv["splits"]["train"], c2i, train_tf)
    pv_test = ZipImages(pv_zip, pv["splits"]["test"], c2i, eval_tf)

    base = torch.load(args.baseline, map_location="cpu")
    base_model = timm.create_model(base["model"], pretrained=False, num_classes=len(classes))
    base_model.load_state_dict(base["state_dict"])
    base_model.to(device)

    tag = f"mixed_{args.model}"

    def train_final():
        print("\n=== Son model: PlantVillage + tüm PlantDoc ===", flush=True)
        pd_all = ZipImages(pd_zip, pd_items, c2i, train_tf)
        model = train_one(args, ConcatDataset([pv_train, pd_all]), len(pv_train), len(pd_all), len(classes), device)
        MODELS.mkdir(exist_ok=True)
        torch.save({"model": args.model, "model_kwargs": model_kwargs(args), "img": args.img,
                    "classes": classes, "classes_tr": pv["classes_tr"],
                    "state_dict": model.state_dict(), "trained_on": "plantvillage_train+plantdoc_all"},
                   MODELS / f"tomato_{tag}.pt")
        print(f"kaydedildi: models/tomato_{tag}.pt", flush=True)

    if args.final_only:
        train_final()
        return

    folds = args.folds if args.folds is not None else list(range(pd_meta["n_folds"]))
    results, pooled_p, pooled_y, pooled_bp = [], [], [], []

    for f in folds:
        print(f"\n=== Kat {f} ===", flush=True)
        tr_idx, te_idx = np.where(pd_folds != f)[0], np.where(pd_folds == f)[0]
        pd_train = ZipImages(pd_zip, [pd_items[i] for i in tr_idx], c2i, train_tf)
        pd_test = ZipImages(pd_zip, [pd_items[i] for i in te_idx], c2i, eval_tf)
        model = train_one(args, ConcatDataset([pv_train, pd_train]), len(pv_train), len(pd_train),
                          len(classes), device)

        p, y = predict(model, pd_test, device)
        bp, _ = predict(base_model, pd_test, device)
        lp, ly = predict(model, pv_test, device)
        r = {"fold": f, "n_field": int(len(y)), "field": summarize(p, y), "field_baseline": summarize(bp, y),
             "lab_test_acc": float((lp.argmax(1) == ly).mean())}
        results.append(r)
        pooled_p.append(p)
        pooled_y.append(y)
        pooled_bp.append(bp)
        print(f"   TARLA yeni={r['field']['acc']:.4f} (top3 {r['field']['top3']:.4f}, F1 {r['field']['macro_f1']:.4f})"
              f"  | ilk model={r['field_baseline']['acc']:.4f}  | LAB test={r['lab_test_acc']:.4f}", flush=True)
        del model
        torch.mps.empty_cache() if device.type == "mps" else None

    P, Y, BP = np.concatenate(pooled_p), np.concatenate(pooled_y), np.concatenate(pooled_bp)
    present = sorted(set(Y.tolist()))
    names = [classes[i] for i in present]
    preds, conf = P.argmax(1), P.max(1)

    def ms(key, sub):
        v = np.array([r[key][sub] for r in results])
        return f"{v.mean():.4f} ± {v.std():.4f}"

    print("\n===== ÖZET (katların ortalaması ± std) =====")
    print(f"Tarla doğruluk   yeni: {ms('field', 'acc')}   ilk model: {ms('field_baseline', 'acc')}")
    print(f"Tarla top-3      yeni: {ms('field', 'top3')}   ilk model: {ms('field_baseline', 'top3')}")
    print(f"Tarla macro F1   yeni: {ms('field', 'macro_f1')}   ilk model: {ms('field_baseline', 'macro_f1')}")
    lab = np.array([r["lab_test_acc"] for r in results])
    print(f"Laboratuvar test doğruluğu (yeni): {lab.mean():.4f} ± {lab.std():.4f}")
    print("\nTüm katlar birleşik (her tarla fotoğrafı bir kez tahmin edildi):")
    print(classification_report(Y, preds, labels=present, target_names=names, digits=4, zero_division=0))
    thr = []
    print("Güven eşiği analizi:")
    for t in THRESHOLDS:
        m = conf >= t
        a = float((preds[m] == Y[m]).mean()) if m.any() else float("nan")
        thr.append({"threshold": t, "coverage": float(m.mean()), "accuracy_when_confident": a})
        print(f"  eşik {t:.1f}: cevap verilen oran={m.mean():.2%}  bu cevapların doğruluğu={a:.2%}")

    MODELS.mkdir(exist_ok=True)
    cm = confusion_matrix(Y, preds, labels=list(range(len(classes))))
    save_confusion(cm, classes, MODELS / f"tomato_{tag}_cv_field_confusion.png")
    (MODELS / f"tomato_{tag}_cv_metrics.json").write_text(json.dumps({
        "args": {k: str(v) for k, v in vars(args).items()}, "folds": results, "thresholds": thr,
        "pooled_report": classification_report(Y, preds, labels=present, target_names=names, output_dict=True,
                                               zero_division=0),
        "pooled_baseline_acc": float((BP.argmax(1) == Y).mean()),
        "confusion": cm.tolist(), "classes": classes}, indent=1))

    if not args.no_final:
        train_final()


if __name__ == "__main__":
    main()
