#!/usr/bin/env bash
# Projenin kullandığı tüm açık verileri indirir ve hazırlar (deponun kendisinde veri yok).
#   - PlantVillage (laboratuvar fotoğrafları, sadece domates)  -> data/tomato.zip + data/splits.json
#   - PlantDoc (tarla fotoğrafları, sadece domates)            -> data/plantdoc_tomato.zip + data/plantdoc_folds.json
#   - Tarım ve Orman Bakanlığı (TAGEM) teknik talimatları      -> data/docs/*.pdf
# Kullanım: bash scripts/download_data.sh   (proje kökünden; Python ortamı: PY değişkeni)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$ROOT/data/docs"

echo "== PlantVillage (domates) =="
git clone --depth 1 --filter=blob:none --sparse https://github.com/spMohanty/PlantVillage-Dataset.git "$TMP/pv"
git -C "$TMP/pv" sparse-checkout set --no-cone '/raw/color/Tomato*'
"$PY" "$ROOT/scripts/prepare_data.py" "$TMP/pv/raw/color" "$ROOT/data"

echo "== PlantDoc (domates) =="
git clone --depth 1 --filter=blob:none --sparse https://github.com/pratikkayal/PlantDoc-Dataset.git "$TMP/pd"
git -C "$TMP/pd" sparse-checkout set --no-cone '/train/Tomato*' '/test/Tomato*'
(cd "$ROOT/scripts" && "$PY" prepare_plantdoc.py "$TMP/pd" "$ROOT/data")

echo "== TAGEM teknik talimatları =="
B="https://www.tarimorman.gov.tr"
curl -fsSL -o "$ROOT/data/docs/acik_alan_domates_entegre.pdf" "$B/TAGEM/Belgeler/Entegre/A%C3%A7%C4%B1k%20Alan%20Domates%20Entegre%20M%C3%BCcadele%20Teknik%20Talimat%C4%B1.pdf"
curl -fsSL -o "$ROOT/data/docs/ortualti_entegre.pdf" "$B/TAGEM/Belgeler/Entegre/%C3%96rt%C3%BCalt%C4%B1%20Entegre%20M%C3%BCcadele%20Teknik%20Talimat%C4%B1.pdf"
curl -fsSL -o "$ROOT/data/docs/sebze_hastaliklari_zmtt.pdf" "$B/TAGEM/Belgeler/yayin/Sebze%20Hastal%C4%B1klar%C4%B1%20Zirai%20M%C3%BCcadele%20Teknik%20Talimatlar%C4%B1.pdf"
curl -fsSL -o "$ROOT/data/docs/sebze_zararlilari_zmtt.pdf" "$B/TAGEM/Belgeler/yayin/Sebze%20Zararl%C4%B1lar%C4%B1%20Zirai%20M%C3%BCcadele%20Teknik%20Talimatlar%C4%B1.pdf"
if [[ "${1:-}" == "--ood" ]]; then
  # "Domates değil" tespiti için test ve negatif banka verileri -> data/ood/
  echo "== OOD verileri =="
  O="$ROOT/data/ood"; mkdir -p "$O"
  git -C "$TMP/pd" sparse-checkout set --no-cone '/train/*' '/test/*'
  mkdir -p "$O/plantdoc_other" "$O/neg_plantdoc_train"
  for d in "$TMP"/pd/test/*;  do case "$(basename "$d")" in Tomato*) ;; *) cp -R "$d" "$O/plantdoc_other/";; esac; done
  for d in "$TMP"/pd/train/*; do case "$(basename "$d")" in Tomato*) ;; *) cp -R "$d" "$O/neg_plantdoc_train/";; esac; done
  "$PY" - "$O" <<'EOF'
import hashlib, sys
from pathlib import Path
O = Path(sys.argv[1]); h = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
test = {h(p) for p in (O / "plantdoc_other").rglob("*") if p.is_file()}
for p in [p for p in (O / "neg_plantdoc_train").rglob("*") if p.is_file() and h(p) in test]:
    p.unlink()
EOF
  git -C "$TMP/pv" sparse-checkout set --no-cone '/raw/color/Pepper*' '/raw/color/Potato*' '/raw/color/Apple*' \
      '/raw/color/Cherry*' '/raw/color/Strawberry*' '/raw/color/Squash*' '/raw/color/Corn*'
  mkdir -p "$O/pv_pepper_potato" "$O/neg_pv"
  cp -R "$TMP"/pv/raw/color/Pepper* "$TMP"/pv/raw/color/Potato* "$O/pv_pepper_potato/"
  for c in Apple Cherry Strawberry Squash Corn; do cp -R "$TMP"/pv/raw/color/$c* "$O/neg_pv/"; done
  curl -fsSL https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz | tar xz -C "$O"
  echo "OOD: python scripts/ood.py build-neg --neg data/ood/neg_pv data/ood/neg_plantdoc_train"
  echo "     python scripts/ood.py eval --near data/ood/pv_pepper_potato data/ood/plantdoc_other --far data/ood/imagenette2-160/val"
fi
echo "Tamam."
