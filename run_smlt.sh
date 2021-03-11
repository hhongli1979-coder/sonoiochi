#!/bin/bash
server_num=$1
worker_num=$2
ip=$3
port=$4

for((i=0;i<worker_num;i++));
do
  ofs=`expr $i % $server_num`
  real_port=`expr $port + $ofs`
  echo $real_port
  python simulator.py --pid=$i --http_ip=$ip --http_port=$port --use_elb=True --server_num=$1 > simulator_$i.log 2>&1 &
done


#for((i=0;i<$1;i++));
#do
#  python simulator.py --pid=$i --http_port=10970 &
#done
