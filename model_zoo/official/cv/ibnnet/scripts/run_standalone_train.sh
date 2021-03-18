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

MODEL=resnet50_ibn_a
DATA_PATH=/C:\Users\Administrator\Desktop\MindSpore\IBN\IBN-Net-master\IBN-Net-master\ibnnet/
EXP_DIR=exp/$MODEL
mkdir -p $EXP_DIR

python -u train.py \
    -j 32 \
    --data $DATA_PATH \
    --train-batch 256 \
    --test-batch 100 \
    --lr 0.1 \
    --epochs 100 \
    -c exp/${MODEL} \
    --device_target CPU \
    --device_id 3 \
    2>&1 | tee exp/${MODEL}/log.txt
