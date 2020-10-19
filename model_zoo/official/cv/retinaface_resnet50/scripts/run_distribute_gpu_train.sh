#!/bin/bash

echo "=============================================================================================================="
echo "Please run the script as: "
echo "bash run_distribute_gpu_train.sh DEVICE_NUM CUDA_VISIBLE_DEVICES"
echo "for example: bash run_distribute_gpu_train.sh 3 0,1,2"
echo "=============================================================================================================="

RANK_SIZE=$1
export CUDA_VISIBLE_DEVICES="$2"

mpirun --allow-run-as-root -n $RANK_SIZE \
	python train.py > train.log 2>&1 &