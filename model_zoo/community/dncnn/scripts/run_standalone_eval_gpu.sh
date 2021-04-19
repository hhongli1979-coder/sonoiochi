#!/bin/bash
DATA_PATH=$1
CKPT_PATH=$2
python eval.py --test_data_path=$DATA_PATH --ckpt_path=$CKPT_PATH > output.eval.log 2>&1 &
