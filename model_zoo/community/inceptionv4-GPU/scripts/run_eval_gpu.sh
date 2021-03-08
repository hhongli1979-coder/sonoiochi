#!/bin/bash

rm -rf evaluation
mkdir evaluation
cp ./*.py ./evaluation
cp -r ./src ./evaluation
cd ./evaluation

export DEVICE_ID=0
export RANK_SIZE=8

DATA_DIR=$1
CKPT_DIR=$2

echo "start evaluation"

python eval.py --dataset_path=$DATA_DIR --checkpoint_path=$CKPT_DIR --platform GPU  > eval.log 2>&1 &
