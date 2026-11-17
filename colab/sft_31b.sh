# Supervised kit run only (the RL update of colab/train_31b.sh finished on 2026-11-16).
# If /content/init_adapter/ holds a saved adapter, training continues from it.
set -x
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pip uninstall -y -q torchao
mkdir -p /content/gda && cd /content/gda && tar xzf /content/code.tgz
M=/content/models/31b
hf download google/gemma-4-31B-it-qat-q4_0-unquantized --local-dir $M > /content/dl.log 2>&1
INIT=""; [ -f /content/init_adapter/adapter_model.safetensors ] && INIT="--init-adapter /content/init_adapter"
python training/train_lora.py --model $M --gpu-headroom-gib 4 --max-tokens 16384 --grad-accum 4 \
   --data data/kit/lora_native_resolved.jsonl --epochs 1 --lr ${SFT_LR:-1.5e-4} --max-steps ${SFT_STEPS:-27} --save-every 3 \
   --max-minutes ${SFT_MINUTES:-90} $INIT --out out/sft_v3 > sft_v3.log 2>&1
echo "sft exit $?"
