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
# sh scripts/run_eval.sh 5 ../../../modelarts_checkpoints_74.4/mobilenetv3-370_1067.ckpt /mass_data/dataset/imagenet/val/
export DEVICE_ID=$1
CHECKPOINT_PATH=$2
DATA_DIR=$3
export RANK_SIZE=1

rm -rf evaluation_ascend
mkdir ./evaluation_ascend
cd ./evaluation_ascend || exit
echo  "start evaluating for device id $DEVICE_ID"
env > env.log
python ../eval.py  --dataset_path=$DATA_DIR --checkpoint_path=$CHECKPOINT_PATH > eval.log 2>&1 &
cd ../
