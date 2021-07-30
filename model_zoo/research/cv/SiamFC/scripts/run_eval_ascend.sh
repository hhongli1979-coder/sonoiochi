#!/bin/bash
export DEVICE_ID=$1
export MODEL_PATH=$2
python evel.py --device_id=${DEVICE_ID} --model_path=${MODEL_PATH}