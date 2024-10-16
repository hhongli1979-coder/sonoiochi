#!/bin/bash

### ascend deterministic
export HCCL_DETERMINISTIC=true
export ASCEND_LAUNCH_BLOCKING=1
export TE_PARALLEL_COMPILER=1
# mindspore.set_context(deterministic="ON")
# CLOSE dataset shuffle
# set fixed seed (include mindspore and numpy)

python lenet.py ./dataset/train/
