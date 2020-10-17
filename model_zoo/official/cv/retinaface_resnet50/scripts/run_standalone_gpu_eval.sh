#!/bin/bash

echo "=============================================================================================================="
echo "Please run the script as: "
echo "bash run_standalone_gpu_eval.sh CUDA_VISIBLE_DEVICES"
echo "for example: bash run_standalone_gpu_eval.sh 0"
echo "=============================================================================================================="

export CUDA_VISIBLE_DEVICES="$1"
python eval.py > eval.log 2>&1 &