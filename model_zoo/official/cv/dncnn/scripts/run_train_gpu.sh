#!/bin/bash
if [ "$2" == "DnCNN-S" ]
then
    python train.py --dataset_path=$1 --model_type=$2 --ckpt_prefix=$3 --noise_level=$4
else
    python train.py --dataset_path=$1 --model_type=$2 --ckpt_prefix=$3
fi
