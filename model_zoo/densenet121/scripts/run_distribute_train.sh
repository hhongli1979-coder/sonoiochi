#!/bin/bash
# Copyright 2020 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

echo "=============================================================================================================="
echo "Please run the scipt as: "
echo "sh run_distribute_train.sh DEVICE_NUM RANK_TABLE_FILE DATASET BATCH_SIZE EPOCH_SIZE LR LR_SCHEDULER"
echo "for example: sh run_distribute_train.sh 8 /data/hccl.json /path/to/dataset 32 120 0.1 cosine_annealing"
echo "It is better to use absolute path."
echo "================================================================================================================="

echo "After running the scipt, the network runs in the background. The log will be generated in LOGx/log.txt"

export RANK_SIZE=$1
export RANK_TABLE_FILE=$2
DATASET=$3
BATCH_SIZE=$4
EPOCH_SIZE=$5
LR=$6
LR_SCHEDULER=$7


for((i=0;i<RANK_SIZE;i++))
do
    export DEVICE_ID=$i
    rm -rf LOG$i
    mkdir ./LOG$i
    cp ./*.py ./LOG$i
    cp -r ./src ./LOG$i
    cd ./LOG$i || exit
    export RANK_ID=$i
    echo "start training for rank $i, device $DEVICE_ID"
    env > env.log
    python train.py  \
    --data_dir=$DATASET  \
    --per_batch_size=$BATCH_SIZE  \
    --max_epoch=$EPOCH_SIZE  \
    --lr=$LR \
    --lr_scheduler=$LR_SCHEDULER > log.txt 2>&1 &

    cd ../
done
