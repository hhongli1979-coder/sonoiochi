#!/bin/bash

if [ $# -gt 0 ]; then
  export EXEC_MODE=PYNATIVE
fi

export VLOG_v='(30000,)'
export ENABLE_DEBUG_UCE=1

bash msrun_silent_check.sh data_parallel.py fp16_getnext
