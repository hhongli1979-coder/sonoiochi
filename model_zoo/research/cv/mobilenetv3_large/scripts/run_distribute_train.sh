#!/bin/bash
# Copyright 2021 Huawei Technologies Co., Ltd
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
# sh scripts/run_distribute_train.sh /home/szu/jhq/mindspore/model_zoo/utils/hccl_tools/hccl_4p_4567_127.0.0.1.json 4,5,6,7 4 /mass_data/dataset/imagenet/train/ /mass_data/dataset/imagenet/val/
export RANK_TABLE_FILE=$1
VISIABLE_DEVICES=$2
IFS="," read -r -a CANDIDATE_DEVICE <<< "$VISIABLE_DEVICES"
export RANK_SIZE=$3
TRAIN_DATA_DIR=$4
EVAL_DATA_DIR=$5

#export RANK_TABLE_FILE='/home/szu/jhq/mindspore/model_zoo/utils/hccl_tools/hccl_4p_4567_127.0.0.1.json'
#VISIABLE_DEVICES=4,5,6,7
#IFS="," read -r -a CANDIDATE_DEVICE <<< "$VISIABLE_DEVICES"
#export RANK_SIZE=4
#TRAIN_DATA_DIR='/mass_data/dataset/imagenet/train/'
#EVAL_DATA_DIR='/mass_data/dataset/imagenet/val/'

cores=`cat /proc/cpuinfo|grep "processor" |wc -l`
echo "the number of logical core" $cores
avg_core_per_rank=`expr $cores \/ $RANK_SIZE`
core_gap=`expr $avg_core_per_rank \- 1`
echo "avg_core_per_rank" $avg_core_per_rank
echo "core_gap" $core_gap
for((i=0;i<RANK_SIZE;i++))
do
    start=`expr $i \* $avg_core_per_rank`
    export DEVICE_ID=${CANDIDATE_DEVICE[i]}
    export RANK_ID=$i
    export DEPLOY_MODE=0
    export GE_USE_STATIC_MEMORY=1
    end=`expr $start \+ $core_gap`
    cmdopt=$start"-"$end

    rm -rf train_parallel$i
    mkdir ./train_parallel$i
    cp  *.py ./train_parallel$i
    cd ./train_parallel$i || exit
    echo "start training for rank $i, device $DEVICE_ID rank_id $RANK_ID"

    env > env.log
    taskset -c $cmdopt python -u ../train_mobilenetv3.py \
    --train_dataset_path=$TRAIN_DATA_DIR --eval_dataset_path=$EVAL_DATA_DIR  > log.txt 2>&1 &
    cd ../
done
