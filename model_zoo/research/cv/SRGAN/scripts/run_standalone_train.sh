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

if [ $# != 6 ]
then
    echo "Usage: sh run_standalone_trainsrresnet.sh  [DEVICE_NUM] [DISTRIBUTE] [DEVICE_ID] [LRPATH] [GTPATH] [VGGCKPT]"
    exit 1
fi

echo "After running the script, the network runs in the background. The log will be generated in LOGx/log.txt"

export RANK_SIZE=$1
export DISTRIBUTE=$2
export DEVICE_ID=$3
export LRPATH=$4
export GTPATH=$5
export VGGCKPT=$6

rm -rf ./train_standalone
mkdir ./train_standalone
cp -r ../src ./train_standalone
cp -r ../*.py ./train_standalone
cd ./train_standalone || exit

echo "start traning"
env > env.log
if [ $# == 6 ]
then
        python train.py --run_distribute=$DISTRIBUTE --device_id=$DEVICE_ID \
        --train_LR_path=$LRPATH --train_GT_path=$GTPATH > log 2>&1 &
echo "1"
fi
cd ..
