#!/bin/bash


echo "=============================================================================================================="
echo "Please run the script as: "
echo "bash run_train_gpu.sh"
echo "for example: bash src/run_train_gpu.sh"
echo "=============================================================================================================="


python train.py  \
    --device_target="GPU" > output.train.log 2>&1 &
