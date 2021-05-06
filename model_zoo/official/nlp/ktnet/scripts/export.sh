#!/usr/bin/env bash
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

PWD_DIR=`pwd`

python export.py \
  --device_id 0 \
  --dataset record \
  --batch_size 12 \
  --max_seq_len 384 \
  --train_wn_max_concept_length 49 \
  --train_nell_max_concept_length 27 \
  --ckpt_file $PWD_DIR/output/finetune_checkpoint/KTNET_record-4_8409.ckpt \
  --file_name atis_intent.mindir \
  --file_format MINDIR \
  --device_target Ascend
    

python export.py \
  --device_id 0 \
  --dataset squard \
  --batch_size 6 \
  --max_seq_len 384 \
  --train_wn_max_concept_length 49 \
  --train_nell_max_concept_length 27 \
  --ckpt_file $PWD_DIR/output/finetune_checkpoint/KTNET_squad-3_11010.ckpt \
  --file_name atis_intent.mindir \
  --file_format MINDIR \
  --device_target Ascend
  