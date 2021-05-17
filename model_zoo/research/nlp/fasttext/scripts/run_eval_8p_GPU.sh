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
echo "sh run_eval.sh DATASET_PATH DATASET_NAME MODEL_CKPT"
echo "for example: sh run_eval.sh /home/workspace/ag/test*.mindrecord ag fasttext-5-118.ckpt"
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
DATANAME=$2
MODEL_CKPT=$3

echo "start loop"

# echo eval_res >> log_fasttext_eval.log
for((i=0;i<=7;i++));
do
    MODEL_CKPT_TRUE=./train_8p_gpu/ckpt_$i/$MODEL_CKPT
    echo "start training for rank $i, device $DEVICE_ID ,ckpt $MODEL_CKPT_TRUE"
    python ../eval.py  --data_path $DATASET --data_name $DATANAME --model_ckpt $MODEL_CKPT_TRUE> log_fasttext_eval_tem_$i.log 2>&1 &
    wait
done
echo "eval done"

cat log_fasttext_eval_*.log > log_fasttext_eval.log
echo "log done"