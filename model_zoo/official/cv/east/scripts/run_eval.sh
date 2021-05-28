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
if [ $# != 3 ]
then
<<<<<<< HEAD
<<<<<<< HEAD
<<<<<<< HEAD
    echo "Usage: sh run_eval.sh [DATASET_PATH] [CKPT_PATH] [DEVICE_ID]"
=======
    echo "Usage: sh run_distribute_train.sh [DATASET_PATH] [CKPT_PATH] [DEVICE_ID]"
>>>>>>> 884f48e6b2 (add)
=======
    echo "Usage: sh run_distribute_train.sh [DATASET_PATH] [CKPT_PATH] [DEVICE_ID]"
>>>>>>> 3125b467ba (add)
=======
    echo "Usage: sh run_eval.sh [DATASET_PATH] [CKPT_PATH] [DEVICE_ID]"
>>>>>>> 3e1cbe7076 (add east into r1.1)
exit 1
fi

get_real_path(){
  if [ "${1:0:1}" == "/" ]; then
    echo "$1"
  else
    echo "$(realpath -m $PWD/$1)"
  fi
}

DATASET_PATH=$(get_real_path $1)
CKPT_PATH=$(get_real_path $2)
echo $DATASET_PATH
echo $CKPT_PATH

if [ ! -d $DATASET_PATH ]
then
    echo "error: DATASET_PATH=$DATASET_PATH is not a directory"
exit 1
fi

if [ ! -f $CKPT_PATH ]
then
    echo "error: CKPT_PATH=$CKPT_PATH is not a file"
exit 1
fi

export DEVICE_NUM=1
export DEVICE_ID=$3

<<<<<<< HEAD
<<<<<<< HEAD
<<<<<<< HEAD
export RANK_ID=$3
=======
export RANK_ID=0
>>>>>>> 884f48e6b2 (add)
=======
export RANK_ID=0
>>>>>>> 3125b467ba (add)
=======
export RANK_ID=$3
>>>>>>> 3e1cbe7076 (add east into r1.1)
export RANK_SIZE=1

rm -rf ./eval_standalone
mkdir ./eval_standalone
cp ../*.py ./eval_standalone
cp -r ../src ./eval_standalone
cp -r ../evaluate ./eval_standalone
cp -r ../lanms ./eval_standalone
cd ./eval_standalone || exit
echo "start training for rank $RANK_ID, device $DEVICE_ID"
env > env.log
python eval.py \
    --test_img_path=$DATASET_PATH \
    --checkpoint_path=$CKPT_PATH \
    --device_num=$DEVICE_ID > log.txt 2>&1 &
cd ..