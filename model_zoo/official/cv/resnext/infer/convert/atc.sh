#!/usr/bin/bash
model=$1
/usr/local/Ascend/atc/bin/atc \
  --model=$model \
  --framework=1 \
  --output=../data/model/resnext50 \
  --output_type=FP32 \
  --soc_version=Ascend310 \
  --input_shape="input:1,224,224,3" \
  --log=info \
  --insert_op_conf=aipp.config
