#!/bin/bash

echo "=============================================================================================================="
echo "Please run the script as: "
echo "bash run_train_multi_gpu.sh"
echo "for example: bash run_train_multi_gpu.sh"
echo "=============================================================================================================="



mpirun -n 8 python train.py \
        --device_target="GPU" --is_distributed=1 > output.multi_gpu.train.log 2>&1 &
