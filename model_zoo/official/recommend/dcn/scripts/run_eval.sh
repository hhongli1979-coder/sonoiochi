#!/bin/bash

echo "=============================================================================================================="
echo "Please run the script as: "
echo "bash run_eval.sh ckpt_filename "
echo "for example: bash run_eval.sh 0_8-24_1012.ckpt"
echo "=============================================================================================================="


CKPT=$1

loc=$(pwd)

ckpt_path=$loc"/"$CKPT
echo "ckpt_path:    "$ckpt_path
python eval.py  --ckpt_path=$ckpt_path > output.eval.log 2>&1 & 

