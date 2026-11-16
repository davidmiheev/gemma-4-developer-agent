# Job for a Colab G4 (96 GB) runtime: one RL update on our locate rollouts, then supervised
# training on the public kit. Started with: scripts/colab.sh start NAME colab/train_31b.sh
# Expects /content/code.tgz (training/*.py and the data files, see docs/COLAB.md).
# Measured on 2026-11-16 (31B, full precision, gradient checkpointing): 486 tokens/s at 8,192
# tokens, 314 at 16,384 (peak 80 GiB); without checkpointing not even 8,192 tokens fit.
set -x
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pip uninstall -y -q torchao            # the preinstalled version makes peft fail on import
mkdir -p /content/gda && cd /content/gda && tar xzf /content/code.tgz
M=/content/models/31b
hf download google/gemma-4-31B-it-qat-q4_0-unquantized --local-dir $M > /content/dl.log 2>&1
T="python training/train_lora.py --model $M --gpu-headroom-gib 4 --max-tokens 16384 --grad-accum 4"

$T --data data/rl_round0b.jsonl --reweight global --min-weight 0.1 --holdout-share 0.2 \
   --save-every 3 ${RL_ARGS:---epochs 2 --lr 1e-4 --negative-scale 0.3} --out out/rl_r0 > rl_r0.log 2>&1
echo "rl exit $?"

$T --data data/kit/lora_native_resolved.jsonl --epochs 2 --lr 2e-4 --save-every 5 \
   --max-minutes ${SFT_MINUTES:-150} --out out/sft_v3 > sft_v3.log 2>&1
echo "sft exit $?"
