#!/bin/bash
export DEVICE_ID=$1
export DATASET_PATH=$2
python train.py --device_id=${DEVICE_ID} --data_path=${DATASET_PATH}