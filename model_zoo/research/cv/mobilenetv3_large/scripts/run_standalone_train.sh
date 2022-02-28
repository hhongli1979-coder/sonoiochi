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

export DEVICE_ID=$1
export RANK_SIZE=1
TRAIN_DATA_DIR=$2
EVAL_DATA_DIR=$3
python ./train_mobilenetv3.py  \
    --train_dataset_path=$TRAIN_DATA_DIR \
    --eval_dataset_path=$EVAL_DATA_DIR \
    --device_id=$DEVICE_ID \
    --run_distribute=False > log.txt 2>&1 &