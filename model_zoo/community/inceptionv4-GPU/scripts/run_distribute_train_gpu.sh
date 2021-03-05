#!/bin/bash

rm -rf device
mkdir device
cp ./*.py ./device
cp -r ./src ./device
cd ./device

DATA_DIR=$1

export DEVICE_ID=0
export RANK_SIZE=8

echo "start training"

mpirun -n 8 --allow-run-as-root python train.py --dataset_path=$DATA_DIR --platform GPU > train.log 2>&1 &
