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
export DEVICE_ID=$1
ckpt_num=$2

python3 feat2blfur_mat.py \
          --device_target Ascend \
          --device_id ${DEVICE_ID} \
          --resume ckpt/checkpoint_lightcnn-${ckpt_num}_39451.ckpt\
          --root_path /home/zsy/data/lfw/image \
          --img_list src/image_list_for_blufr.txt \
          --save_path mat_save/blfur_lightcnn-128epoch-${ckpt_num}.mat > test_standalone_log.log 2>&1 &

echo "run standalone test on device ${DEVICE_ID}"

