# Job for a Colab G4 (96 GB) runtime: the RL update `rl_r1` on the Berth locate rollouts
# (gda-berth-rl1 version 2, 246 episodes). Started with: scripts/colab.sh start NAME colab/rl_r1.sh
# Expects /content/code.tgz (training/train_lora.py, training/data.py, data/rl_round1.jsonl).
# With --min-weight 0.1: 106 training runs, 312 sequences, 3.25 M tokens a pass (about 2.2
# hours at 416 tokens/s). If /content/init_adapter/ holds a saved adapter, training continues
# from it (set RL_ARGS="--skip-sequences N ..." to leave out what it has already seen).
set -x
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pip uninstall -y -q torchao            # the preinstalled version makes peft fail on import
mkdir -p /content/gda && cd /content/gda && tar xzf /content/code.tgz
M=/content/models/31b
hf download google/gemma-4-31B-it-qat-q4_0-unquantized --local-dir $M > /content/dl.log 2>&1
INIT=""; [ -f /content/init_adapter/adapter_model.safetensors ] && INIT="--init-adapter /content/init_adapter"
python training/train_lora.py --model $M --gpu-headroom-gib 4 --max-tokens 16384 --grad-accum 4 \
   --data data/rl_round1.jsonl --reweight global --min-weight 0.1 --holdout-share 0.2 \
   --save-every 3 --max-minutes ${RL_MINUTES:-170} $INIT \
   ${RL_ARGS:---epochs 1 --lr 1e-4 --negative-scale 0.3} --out out/rl_r1 > rl_r1.log 2>&1
echo "rl exit $?"
tar czf /content/adapters.tgz out/rl_r1/adapter out/rl_r1/training_summary.json rl_r1.log
