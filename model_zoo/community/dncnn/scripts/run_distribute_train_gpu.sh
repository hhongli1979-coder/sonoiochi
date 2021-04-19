#!/bin/bash
rm -rf device
mkdir device
DATA_PATH=$1
cp ./*.py ./device
cp -r ./src ./device
cd ./device
mpirun -n 2 --allow-run-as-root python train.py --train_data=$DATA_PATH > output.train.log 2>&1 &
