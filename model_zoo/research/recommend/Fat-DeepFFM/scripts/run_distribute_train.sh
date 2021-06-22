#!/bin/bash
echo "Please run the script as: "
echo "sh scripts/run_distribute_train.sh DEVICE_NUM DATASET_PATH RANK_TABLE_FILE"
echo "for example: bash scripts/run_distribute_train.sh  /dataset_path 8  scripts/hccl_8p.json Flase"
echo "After running the script, the network runs in the background, The log will be generated in logx/output.log"

export LANG="zh_CN.UTF-8"
export RANK_SIZE=$2
export RANK_TABLE_FILE=$3
for ((i = 0; i < RANK_SIZE; i++)); do
  export DEVICE_ID=$i
  export RANK_ID=$i
  echo "start training for rank $i, device $DEVICE_ID"
  rm -rf Task$i
  mkdir ./Task$i
  cp *.py ./Task$i
  cp -r ./src ./Task$i
  cd ./Task$i || exit
  python train.py --dataset_path=$1 --do_eval=$4 >output.log 2>&1 &
  cd ../
done
