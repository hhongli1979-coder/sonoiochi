#!/bin/bash

rm -rf device
mkdir device
cp ./*.py ./device
cp -r ./src ./device
cd ./device
DATA_PATH=$1
python train.py --train_data=$DATA_PATH > output.train.log 2>&1 &
