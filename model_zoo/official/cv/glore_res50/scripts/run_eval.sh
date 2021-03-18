#!/bin/bash

echo "=============================================================================================================="
echo "Please run the script as: "
echo "bash run.sh DATA_PATH DEVICE_ID CKPT_PATH"
echo "For example: bash run.sh /path/dataset 0 /path/ckpt"
echo "It is better to use the absolute path."
echo "=============================================================================================================="
set -e
DATA_PATH=$1
DEVICE_ID=$2
CKPT_PATH=$3
export DATA_PATH=${DATA_PATH}

EXEC_PATH=$(pwd)

echo "$EXEC_PATH"

export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

cd ../
mkdir eval
export DEVICE_ID=$2
export RANK_ID=$2
env > env0.log
python eval.py --data_url $1 --is_modelarts False --device_id $2 --ckpt_path $3> ./eval/eval.log 2>&1

if [ $? -eq 0 ];then
    echo "training success"
else
    echo "training failed"
    exit 2
fi
echo "finish"
cd ../
