#!/bin/bash

if [ $# -gt 0 ]; then
  export EXEC_MODE=PYNATIVE
fi

export VLOG_v='(30000,)'
export FOR_FAULT_INJECTION=1

rm -rf logs

bash msrun_silent_check.sh data_parallel.py
