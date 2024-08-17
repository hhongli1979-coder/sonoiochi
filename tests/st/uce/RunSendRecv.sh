#!/bin/bash

CURRENT_PATH=`pwd`
SCRIPTS_PATH=$(cd `dirname $0`; pwd)

export PYTHONPATH=${SCRIPTS_PATH}/../../../build/package:$PYTHONPATH

cd $CURRENT_PATH

pip show mindspore

mpirun -n 2 python ${SCRIPTS_PATH}/test_send_recv.py