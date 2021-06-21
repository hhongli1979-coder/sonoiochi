#!/bin/bash
echo "Please run the script as: "
echo "sh scripts/run_distribute_train.sh DEVICE_NUM DATASET_PATH RANK_TABLE_FILE"
echo "for example: bash scripts/run_alone_train.sh 0 data/mindrecord/ Ascend False"
echo "After running the script, the network runs in the background, The log will be generated in logx/output.log"

export LANG="zh_CN.UTF-8"
export DEVICE_ID=$1
echo "start training"
python train.py --dataset_path=$2 --device_target=$3 --do_eval=$4 >output.log 2>&1 &
cd ../
