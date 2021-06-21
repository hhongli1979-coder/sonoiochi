#!/bin/bash
echo "Please run the script as: "
echo "for example: bash scripts/run_eval.sh  0 Asecend  /dataset_path  /ckpt_path"
echo "After running the script, the network runs in the background, The log will be generated in logx/output.log"

export LANG="zh_CN.UTF-8"
export DEVICE_ID=$1
echo "start training"
python eval.py --device_target=$2 --dataset_path=$3 --ckpt_path=$4 >eval_output.log 2>&1 &
cd ../
