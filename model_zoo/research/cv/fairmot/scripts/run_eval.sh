#!/bin/bash
export DEVICE_ID=$1
python ../fairmot_eval.py  --id=$DEVICE_ID > log.txt 2>&1 &