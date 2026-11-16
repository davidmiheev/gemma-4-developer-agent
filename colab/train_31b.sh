# Job for a Colab G4 (96 GB) runtime: supervised training on the public kit, then one RL
# update on our locate rollouts. Started with: scripts/colab.sh start NAME colab/train_31b.sh
# Expects /content/code.tgz (training/*.py and the data files, see docs/COLAB.md).
# The RL step reads extra arguments from /content/rl_args.txt if that file exists by then
# (upload it while the supervised run is going), e.g. "--epochs 2 --lr 1e-4 --negative-scale 0.3".
set -x
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pip uninstall -y -q torchao            # the preinstalled version makes peft fail on import
mkdir -p /content/gda && cd /content/gda && tar xzf /content/code.tgz
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h /content | tail -1; free -g | sed -n 2p
M=/content/models/31b
hf download google/gemma-4-31B-it-qat-q4_0-unquantized --local-dir $M > /content/dl.log 2>&1
T="python training/train_lora.py --model $M --gpu-headroom-gib 4 --max-tokens 16384 --grad-accum 4"

$T --data data/kit/lora_native_resolved.jsonl --bench-lengths 8192 16384 --bench-both \
   --epochs 2 --lr 2e-4 --save-every 10 --max-minutes ${SFT_MINUTES:-200} --out out/sft_v3 > sft_v3.log 2>&1
echo "sft exit $?"
tar czf /content/sft_v3.tgz out/sft_v3/adapter out/sft_v3/*.json

RL_ARGS=$(cat /content/rl_args.txt 2> /dev/null || echo "--epochs 2 --lr 1e-4 --negative-scale 0.3")
$T --data data/rl_round0b.jsonl --reweight global --min-weight 0.1 --holdout-share 0.2 \
   --bench-lengths 16384 --bench-both --save-every 5 $RL_ARGS --out out/rl_r0 > rl_r0.log 2>&1
echo "rl exit $?"
tar czf /content/rl_r0.tgz out/rl_r0/adapter out/rl_r0/*.json
ls -la /content/*.tgz
