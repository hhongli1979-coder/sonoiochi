#!/bin/bash
export PYTHONPATH=../../../../:$PYTHONPATH
worker_num=$1
ip=$2
port=$3

for((i=0;i<worker_num;i++));
do
  python simulator.py --pid=$i --http_ip=$ip --http_port=$port > simulator_$i.log 2>&1 &
done

