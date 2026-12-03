"""Tek bir yaprak fotoğrafından hastalık tahmini yapar (ilk 3 tahmin + güven).

Güven eşiğinin altındaysa teşhis koymaz, daha net fotoğraf ister.

Kullanım:
    python scripts/predict.py foto.jpg [--ckpt models/tomato_mixed_vit_small_patch14_dinov2.lvd142m.pt] [--json]
"""
import argparse
import json
from pathlib import Path

import timm
import torch
from PIL import Image
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT = ROOT / "models" / "tomato_mixed_vit_small_patch14_dinov2.lvd142m.pt"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
THRESHOLD = 0.7  # çapraz doğrulamada bu eşikte cevapların ~%83'ü doğruydu


@torch.no_grad()
def attention_map(model, x):
    """ViT son katmanında CLS token'ın görüntü yamalarına dikkati (başlıkların ortalaması) -> [h, w] ısı haritası.
    "Model yaprakta nereye baktı?" sorusuna kaba bir cevap; kanıt değil, sezgi içindir."""
    if not hasattr(model, "blocks"):
        return None
    attn = model.blocks[-1].attn
    cache = {}
    hook = attn.register_forward_pre_hook(lambda m, inp: cache.__setitem__("x", inp[0]))
    with torch.no_grad():
        model(x)
    hook.remove()
    t = cache["x"]
    B, N, C = t.shape
    qkv = attn.qkv(t).reshape(B, N, 3, attn.num_heads, C // attn.num_heads).permute(2, 0, 3, 1, 4)
    q, k = attn.q_norm(qkv[0]), attn.k_norm(qkv[1])
    a = ((q * attn.scale) @ k.transpose(-2, -1)).softmax(-1)  # [B, heads, N, N]
    n_prefix = getattr(model, "num_prefix_tokens", 1)
    cls = a[0, :, 0, n_prefix:].mean(0)
    side = int(cls.numel() ** 0.5)
    m = cls.reshape(side, side)
    return ((m - m.min()) / (m.max() - m.min() + 1e-8)).float().cpu().numpy()


def overlay(image, heat, alpha=0.45):
    """Isı haritasını fotoğrafın (ortadan kırpılmış kare) üstüne bindir."""
    import numpy as np
    from matplotlib import colormaps

    img = image.convert("RGB")
    side = min(img.size)
    left, top = (img.width - side) // 2, (img.height - side) // 2
    img = img.crop((left, top, left + side, top + side)).resize((448, 448))
    h = Image.fromarray((heat * 255).astype("uint8")).resize((448, 448), Image.BICUBIC)
    colored = (colormaps["inferno"](np.asarray(h) / 255.0)[..., :3] * 255).astype("uint8")
    return Image.blend(img, Image.fromarray(colored), alpha)


class Classifier:
    def __init__(self, ckpt_path=DEFAULT_CKPT, device=None):
        self.device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        ckpt = torch.load(ckpt_path, map_location="cpu")
        self.classes, self.classes_tr = ckpt["classes"], ckpt["classes_tr"]
        self.model = timm.create_model(ckpt["model"], pretrained=False, num_classes=len(self.classes),
                                       **ckpt.get("model_kwargs", {}))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval().to(self.device)
        self.tf = T.Compose([T.Resize(ckpt["img"]), T.CenterCrop(ckpt["img"]), T.ToTensor(), T.Normalize(MEAN, STD)])
        # "Domates yaprağı değil" tespiti için eğitim özellik bankası (scripts/ood.py build ile oluşur)
        stem = Path(ckpt_path).with_suffix("")
        bank, cfg = Path(f"{stem}_ood_bank.npy"), Path(f"{stem}_ood.json")
        self.ood = None
        if bank.exists() and cfg.exists():
            import numpy as np
            self.ood = {"bank": torch.from_numpy(np.load(bank).astype("float32")), **json.loads(cfg.read_text())}
            neg = Path(f"{stem}_ood_neg.npy")
            if neg.exists() and "neg_margin" in self.ood:
                self.ood["neg"] = torch.from_numpy(np.load(neg).astype("float32"))

    def explain(self, image):
        """Fotoğraf + dikkat ısı haritası (PIL.Image) ya da desteklenmiyorsa None."""
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        x = self.tf(image.convert("RGB")).unsqueeze(0).to(self.device)
        heat = attention_map(self.model, x)
        return overlay(image, heat) if heat is not None else None

    @torch.no_grad()
    def predict(self, image, k=3, threshold=THRESHOLD):
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        x = self.tf(image.convert("RGB")).unsqueeze(0).to(self.device)
        feat = self.model.forward_head(self.model.forward_features(x), pre_logits=True)
        probs = self.model.get_classifier()(feat).softmax(1)[0].cpu()
        top = probs.topk(k)
        preds = [{"class": self.classes[i], "name_tr": self.classes_tr[self.classes[i]], "prob": round(float(p), 4)}
                 for p, i in zip(top.values, top.indices)]
        out = {"confident": preds[0]["prob"] >= threshold, "threshold": threshold, "top": preds, "ood": False}
        if self.ood is not None:
            f = torch.nn.functional.normalize(feat, dim=1).cpu()[0]
            score = float((self.ood["bank"] @ f).topk(self.ood["k"]).values.mean())
            out["ood_score"] = round(score, 4)
            out["ood"] = score < self.ood["threshold"]
            if "neg" in self.ood:  # domates dışı yapraklara daha çok benziyorsa da reddet
                diff = score - float((self.ood["neg"] @ f).topk(self.ood["k"]).values.mean())
                out["ood_margin"] = round(diff, 4)
                out["ood"] = out["ood"] or diff < self.ood["neg_margin"]
            if out["ood"]:
                out["confident"] = False
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--explain", type=Path, help="dikkat ısı haritalarının kaydedileceği klasör")
    args = ap.parse_args()

    clf = Classifier(args.ckpt)
    for img in args.images:
        r = clf.predict(img)
        if args.explain:
            args.explain.mkdir(parents=True, exist_ok=True)
            vis = clf.explain(img)
            if vis is not None:
                vis.save(args.explain / f"{img.stem}_dikkat.jpg")
        if args.json:
            print(json.dumps({"image": str(img), **r}, ensure_ascii=False))
            continue
        print(f"\n{img.name}")
        if r["ood"]:
            print(f"  Bu fotoğraf domates yaprağına benzemiyor (benzerlik {r['ood_score']:.2f}). "
                  "Tek bir domates yaprağını yakından çek.")
        elif r["confident"]:
            print(f"  Teşhis: {r['top'][0]['name_tr']} (%{r['top'][0]['prob'] * 100:.0f})")
        else:
            print(f"  Emin değilim (en yüksek %{r['top'][0]['prob'] * 100:.0f}). "
                  "Yaprağı yakından, gün ışığında tekrar çek.")
        for p in r["top"]:
            print(f"    - {p['name_tr']:42s} %{p['prob'] * 100:5.1f}")


if __name__ == "__main__":
    main()
