#!/bin/bash
if [ $# == 0 ]; then
    python eval.py > eval.log 2>&1 &
else
    python eval.py --ckpt_path=$1 > eval.log 2>&1 &
fi
