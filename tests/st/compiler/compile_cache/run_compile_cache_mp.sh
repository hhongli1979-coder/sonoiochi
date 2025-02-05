#!/bin/bash

file_name=$1
cache_path=$2
export GLOG_v=2
export MS_COMPILER_CACHE_ENABLE=1
export MS_COMPILER_CACHE_PATH=$cache_path

msrun --worker_num=8 --local_worker_num=8 $file_name
