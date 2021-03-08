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

if [ $# != 2 ] && [ $# != 4 ] && [ $# != 5 ]
then
  echo "Usage: sh run_distribute_train.sh [DATASET_NAME] [DATASET_PATH] [TASK_TYPE] [PRETRAINED_PATH] [PLATFORM](optional)"
  exit 1
fi

get_real_path() {
  if [ "${1:0:1}" == "/" ]; then
    echo "$1"
  else
    echo "$(realpath -m $PWD/$1)"
  fi
}

DATASET_NAME=$1
PATH1=$(get_real_path $2)
PATH4=$(get_real_path $4)
if [ $# == 5 ]; then
  PLATFORM=$5
else
  PLATFORM="Ascend"
fi

if [ ! -d $PATH1 ]; then
  echo "error: DATASET_PATH=$PATH1 is not a directory"
  exit 1
fi

if [ $3 = "Pretrain" ] || [ $3 = "Finetune" ]; then
  if [ ! -f $PATH4 ]; then
    echo "error: $PATH4 is not a file"
    exit 1
  fi
fi

export DEVICE_ID=0
run_ascend() {
  ulimit -u unlimited
  export DEVICE_NUM=1
  export RANK_ID=0
  export RANK_SIZE=1

  echo "start training for device $DEVICE_ID"
  env >env.log
  python train.py --dataset=$DATASET_NAME --dataset_path=$1  --task_type=$2 --pre_trained=$3 --platform=Ascend > log.txt 2>&1 &
  cd ..
}

run_gpu() {
  env >env.log
  python train.py --dataset=$DATASET_NAME --dataset_path=$1 --platform=GPU  > log.txt 2>&1 &
  cd ..
}

if [ -d "train" ]; then
    rm -rf ./train
fi
WORKDIR=./train${DEVICE_ID}
mkdir $WORKDIR
cp ../*.py $WORKDIR
cp -r ../src $WORKDIR
cd $WORKDIR || exit

if [ "Ascend" == $PLATFORM ]; then
  run_ascend $PATH1 $3 $4
elif [ "GPU" == $PLATFORM ]; then
  run_gpu $PATH1 $3 $3
else
  echo "error: PLATFORM=$PLATFORM is not support, only support Ascend and GPU."
fi
