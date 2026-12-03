#!/usr/bin/env bash
# Gemma 3 1B'yi (4-bit) damıtma verisiyle LoRA ile eğitir (QLoRA, Apple Silicon / MLX).
# Önce: python scripts/make_sft_data.py  -> data/sft/{train,valid}.jsonl
# Sadece cevap kısmında kayıp hesaplanır (--mask-prompt); istem (kaynaklar) ezberletilmez.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python}"
"$PY" -m mlx_lm lora \
  --model mlx-community/gemma-3-1b-it-4bit \
  --train --data "$ROOT/data/sft" \
  --fine-tune-type lora --num-layers 16 \
  --batch-size 2 --iters "${ITERS:-400}" --learning-rate 1e-4 \
  --max-seq-length 4096 --grad-checkpoint --mask-prompt \
  --steps-per-eval 50 --val-batches 10 \
  --adapter-path "$ROOT/models/lora_gemma1b"
