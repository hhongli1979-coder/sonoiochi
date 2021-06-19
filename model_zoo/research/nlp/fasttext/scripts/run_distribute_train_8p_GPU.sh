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
echo "sh run_standalone_train.sh DATASET_PATH"
echo "for example: sh run_standalone_train.sh /home/workspace/ag"
echo "It is better to use absolute path."
echo "=============================================================================================================="

get_real_path(){
  if [ "${1:0:1}" == "/" ]; then
    echo "$1"
  else
    echo "$(realpath -m $PWD/$1)"
  fi
}

DATASET=$(get_real_path $1)
echo $DATASET
DATANAME=$(basename $DATASET)
echo $DATANAME
DEVICEID=$2

export DEVICE_NUM=1
export DEVICE_ID=$DEVICEID
export RANK_ID=0
export RANK_SIZE=1


if [ -d "train_8p_gpu" ];
then
    rm -rf ./train_8p_gpu
fi
mkdir ./train_8p_gpu
cp ../*.py ./train_8p_gpu
cp -r ../src ./train_8p_gpu
cp -r ../scripts/*.sh ./train_8p_gpu
cd ./train_8p_gpu || exit
echo "start training for device $DEVICE_ID"
env > env.log
mpirun -n 8 python -u ../../train_gpu.py --data_path $DATASET --data_name $DATANAME > mpirun_log_fasttext.log 2>&1 &
cd ..



# mpirun -n 8 python -u ../train_gpu.py --data_path $DATASET --data_name $DATANAME > mpirun_log_fasttext.log 2>&1 &

