"""'Bu bir domates yaprağı değil' tespiti (dağılım dışı / OOD tespiti).

Yöntem (yeniden eğitim gerektirmez):
  - kNN: Sınıflandırıcının çıkardığı özellik vektörü, eğitim fotoğraflarının vektörleriyle karşılaştırılır.
    Skor = en yakın k eğitim fotoğrafına ortalama kosinüs benzerliği. Düşükse "tanımadığım bir şey".
  - Karşılaştırma için temel yöntem: MSP (en yüksek softmax olasılığı).

Değerlendirme:
  - Dağılım içi (ID): PlantVillage domates test seti (eğitimde görülmedi)
  - Yakın OOD: başka bitkilerin yaprakları (PlantVillage biber/patates, PlantDoc domates dışı)
  - Uzak OOD: sıradan fotoğraflar (Imagenette)
  Metrikler: AUROC ve FPR@%95TPR (domates yapraklarının %95'ini kabul edecek eşikte yabancı fotoğrafların kaçı geçiyor)

Kullanım:
    python scripts/ood.py build      # eğitim özellik bankası + eşik -> models/ood_*.npy/json
    python scripts/ood.py build-neg --neg <domates dışı yaprak klasörü> ...   # isteğe bağlı negatif banka
    python scripts/ood.py eval --near <klasör> [--near ...] --far <klasör>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from predict import DEFAULT_CKPT, Classifier
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from train_classifier import DATA, MODELS, ZipImages

K = 5
TPR_TARGET = 0.95
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".jfif"}


class Folder(Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = paths, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i])
        img.draft("RGB", (448, 448))
        return self.tf(img.convert("RGB")), 0


def list_images(folder, limit=None, seed=0):
    ps = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXT and not p.name.startswith("."))
    if limit and len(ps) > limit:
        rng = np.random.default_rng(seed)
        ps = [ps[i] for i in sorted(rng.choice(len(ps), limit, replace=False))]
    return ps


@torch.no_grad()
def features(clf, ds, batch=64):
    m = clf.model
    feats, msp = [], []
    for x, _ in DataLoader(ds, batch_size=batch, num_workers=4):
        x = x.to(clf.device)
        f = m.forward_head(m.forward_features(x), pre_logits=True)
        logits = m.get_classifier()(f)
        feats.append(torch.nn.functional.normalize(f, dim=1).cpu())
        msp.append(logits.softmax(1).max(1).values.cpu())
    return torch.cat(feats).numpy().astype(np.float32), torch.cat(msp).numpy()


def knn_score(q, bank, k=K, chunk=512, exclude_self=False):
    """exclude_self: sorgu bankanın içindeyse kendisiyle eşleşmesini (benzerlik ~1) at."""
    bank_t = torch.from_numpy(bank)
    out = []
    for i in range(0, len(q), chunk):
        sims = torch.from_numpy(q[i:i + chunk]) @ bank_t.T
        top = sims.topk(k + 1 if exclude_self else k, dim=1).values
        out.append((top[:, 1:] if exclude_self else top).mean(1))
    return torch.cat(out).numpy()


def field_loo_scores(clf, bank):
    """Tarla fotoğrafları (PlantDoc) bankada olduğundan kendileri hariç kNN skoru."""
    c2i = {c: i for i, c in enumerate(clf.classes)}
    pd = json.loads((DATA / "plantdoc_folds.json").read_text())
    f, _ = features(clf, ZipImages(DATA / "plantdoc_tomato.zip", [[r["arc"], r["cls"]] for r in pd["items"]], c2i, clf.tf))
    return knn_score(f, bank, exclude_self=True)


def fpr_at_tpr(id_s, ood_s, tpr=TPR_TARGET):
    thr = np.quantile(id_s, 1 - tpr)  # ID'nin %95'i bu eşiğin üstünde
    return float((ood_s >= thr).mean()), float(thr)


def stem(ckpt):
    return Path(ckpt).stem


def build(args):
    clf = Classifier(args.ckpt)
    c2i = {c: i for i, c in enumerate(clf.classes)}
    pv = json.loads((DATA / "splits.json").read_text())
    pd = json.loads((DATA / "plantdoc_folds.json").read_text())
    bank_parts = []
    for name, ds in [
        ("PlantVillage train", ZipImages(DATA / "tomato.zip", pv["splits"]["train"], c2i, clf.tf)),
        ("PlantDoc tümü", ZipImages(DATA / "plantdoc_tomato.zip", [[r["arc"], r["cls"]] for r in pd["items"]], c2i, clf.tf)),
    ]:
        f, _ = features(clf, ds)
        print(f"{name}: {len(f)} vektör")
        bank_parts.append(f)
    bank = np.concatenate(bank_parts)
    np.save(MODELS / f"{stem(args.ckpt)}_ood_bank.npy", bank.astype(np.float16))

    # Eşik: hem laboratuvar (PlantVillage doğrulama, eğitimde görülmedi) hem tarla (PlantDoc, kendisi hariç)
    # fotoğraflarının en az %95'i kabul edilsin -> ikisinden düşük olanı. Tarla fotoğrafları gerçek kullanımı temsil eder.
    val_f, _ = features(clf, ZipImages(DATA / "tomato.zip", pv["splits"]["val"], c2i, clf.tf))
    thr_lab = float(np.quantile(knn_score(val_f, bank), 1 - TPR_TARGET))
    thr_field = float(np.quantile(field_loo_scores(clf, bank), 1 - TPR_TARGET))
    thr = min(thr_lab, thr_field)
    (MODELS / f"{stem(args.ckpt)}_ood.json").write_text(json.dumps(
        {"k": K, "threshold": thr, "threshold_lab": thr_lab, "threshold_field": thr_field,
         "tpr_target": TPR_TARGET, "bank_size": len(bank)}, indent=1))
    print(f"kNN eşiği: laboratuvar {thr_lab:.4f}, tarla {thr_field:.4f} -> kullanılan {thr:.4f}")


def list_negatives(folders, per_class, seed=0):
    """Her alt klasörden (sınıf) en fazla per_class fotoğraf."""
    paths = []
    for folder in folders:
        for sub in sorted(p for p in Path(folder).iterdir() if p.is_dir()):
            paths += list_images(sub, limit=per_class, seed=seed)
    return paths


def build_neg(args):
    """Domates dışı yapraklardan negatif banka + marj eşiği.
    Kural: domates bankasına benzerlik - negatif bankaya benzerlik < marj ise 'domates değil'."""
    clf = Classifier(args.ckpt)
    c2i = {c: i for i, c in enumerate(clf.classes)}
    bank = np.load(MODELS / f"{stem(args.ckpt)}_ood_bank.npy").astype(np.float32)
    paths = list_negatives(args.neg, args.per_class)
    neg, _ = features(clf, Folder(paths, clf.tf))
    np.save(MODELS / f"{stem(args.ckpt)}_ood_neg.npy", neg.astype(np.float16))
    pv = json.loads((DATA / "splits.json").read_text())
    val_f, _ = features(clf, ZipImages(DATA / "tomato.zip", pv["splits"]["val"], c2i, clf.tf))
    pd = json.loads((DATA / "plantdoc_folds.json").read_text())
    pd_f, _ = features(clf, ZipImages(DATA / "plantdoc_tomato.zip", [[r["arc"], r["cls"]] for r in pd["items"]], c2i, clf.tf))
    diff_lab = knn_score(val_f, bank) - knn_score(val_f, neg)
    diff_field = knn_score(pd_f, bank, exclude_self=True) - knn_score(pd_f, neg)
    m_lab = float(np.quantile(diff_lab, 1 - TPR_TARGET))
    m_field = float(np.quantile(diff_field, 1 - TPR_TARGET))
    cfg_path = MODELS / f"{stem(args.ckpt)}_ood.json"
    cfg = json.loads(cfg_path.read_text())
    cfg.update({"neg_margin": min(m_lab, m_field), "neg_margin_lab": m_lab, "neg_margin_field": m_field,
                "neg_size": len(neg), "neg_sources": [Path(f).name for f in args.neg]})
    cfg_path.write_text(json.dumps(cfg, indent=1))
    print(f"negatif banka: {len(neg)} fotoğraf; marj: laboratuvar {m_lab:.4f}, tarla {m_field:.4f} -> {cfg['neg_margin']:.4f}")


def evaluate(args):
    clf = Classifier(args.ckpt)
    c2i = {c: i for i, c in enumerate(clf.classes)}
    bank = np.load(MODELS / f"{stem(args.ckpt)}_ood_bank.npy").astype(np.float32)
    cfg = json.loads((MODELS / f"{stem(args.ckpt)}_ood.json").read_text())
    neg_path = MODELS / f"{stem(args.ckpt)}_ood_neg.npy"
    neg = np.load(neg_path).astype(np.float32) if neg_path.exists() and "neg_margin" in cfg else None
    pv = json.loads((DATA / "splits.json").read_text())
    thr = cfg["threshold"]

    def scores(f, exclude_self=False):
        s = knn_score(f, bank, exclude_self=exclude_self)
        d = s - knn_score(f, neg) if neg is not None else None
        return s, d

    def accept(s, d):
        a = s >= thr
        return a & (d >= cfg["neg_margin"]) if d is not None else a

    id_f, id_msp = features(clf, ZipImages(DATA / "tomato.zip", pv["splits"]["test"], c2i, clf.tf))
    id_s, id_d = scores(id_f)
    pd = json.loads((DATA / "plantdoc_folds.json").read_text())
    pd_f, _ = features(clf, ZipImages(DATA / "plantdoc_tomato.zip", [[r["arc"], r["cls"]] for r in pd["items"]], c2i, clf.tf))
    fd_s, fd_d = scores(pd_f, exclude_self=True)
    acc = {"lab_knn": float((id_s >= thr).mean()), "field_knn": float((fd_s >= thr).mean())}
    if neg is not None:
        acc.update({"lab_knn_neg": float(accept(id_s, id_d).mean()), "field_knn_neg": float(accept(fd_s, fd_d).mean())})
    print("Domates yaprağı kabul oranı:", {k: round(v, 3) for k, v in acc.items()})
    print("(AUROC sütunları laboratuvar test setine göre; MSP = en yüksek softmax olasılığı, 'fark' = domates - negatif)\n")
    hdr = f"{'set':34s} {'n':>5s} | {'AUROC MSP':>9s} {'AUROC kNN':>9s} {'AUROC fark':>10s} | {'geçen kNN':>9s} {'geçen kNN+neg':>13s}"
    print(hdr)
    rows = []
    sets = [("yakın", p) for p in args.near] + [("uzak", p) for p in args.far]
    for kind, folder in sets:
        paths = list_images(folder, limit=args.limit)
        f, msp = features(clf, Folder(paths, clf.tf))
        s, d = scores(f)
        y = np.r_[np.ones(len(id_s)), np.zeros(len(s))]
        r = {"set": f"{kind}: {Path(folder).name}", "n": len(paths),
             "auroc_msp": float(roc_auc_score(y, np.r_[id_msp, msp])),
             "auroc_knn": float(roc_auc_score(y, np.r_[id_s, s])),
             "fpr95_knn": fpr_at_tpr(id_s, s)[0],
             "pass_knn": float((s >= thr).mean())}
        if d is not None:
            r.update({"auroc_diff": float(roc_auc_score(y, np.r_[id_d, d])), "pass_knn_neg": float(accept(s, d).mean())})
        rows.append(r)
        print(f"{r['set'][:34]:34s} {r['n']:5d} | {r['auroc_msp']:9.3f} {r['auroc_knn']:9.3f} "
              f"{r.get('auroc_diff', float('nan')):10.3f} | {r['pass_knn']:9.3f} {r.get('pass_knn_neg', float('nan')):13.3f}")
    (MODELS / f"{stem(args.ckpt)}_ood_eval.json").write_text(json.dumps(
        {"config": cfg, "id_accept": acc, "rows": rows}, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "build-neg", "eval"])
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--near", nargs="*", default=[])
    ap.add_argument("--far", nargs="*", default=[])
    ap.add_argument("--neg", nargs="*", default=[], help="domates dışı yaprak klasörleri (alt klasör = sınıf)")
    ap.add_argument("--per-class", type=int, default=150)
    ap.add_argument("--limit", type=int, default=600)
    args = ap.parse_args()
    {"build": build, "build-neg": build_neg, "eval": evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
