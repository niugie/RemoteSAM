#!/bin/bash
# 提交: cd ~/RemoteSAM-master && jsub < run_infer_a100.jsub.sh
#JSUB -q gpu
#JSUB -gpgpu "1 type=NVIDIAA100-PCIE-40GB"
#JSUB -J remotesam-a100
#JSUB -o logs/infer.%J.out
#JSUB -e logs/infer.%J.err
#JSUB -cwd /home/25031111068/RemoteSAM-master

set -eo pipefail
mkdir -p logs outputs_infer

source /apps/software/anaconda3/etc/profile.d/conda.sh
export PS1="${PS1:-}"
conda activate RemoteSAM

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export REMOTESAM_BERT=/home/25031111068/RemoteSAM-master/pretrained_weights/bert-base-uncased
export PYTHONUNBUFFERED=1

nvidia-smi
ln -sfn pretrained_weights/RemoteSAMv1.pth pretrained_weights/checkpoint.pth
# 必须用仓库内脚本，不要用 remotesam_xdhpc_infer 里的旧脚本
python ./infer_demo.py ./assets/demo.jpg
ls -lh outputs_infer
