#!/bin/bash
export DEVICE_ID=$1
export DATA_NAME=$2
python ../midas_eval.py  --device_id=$DEVICE_ID --data_name=$DATA_NAME > log.txt 2>&1 &