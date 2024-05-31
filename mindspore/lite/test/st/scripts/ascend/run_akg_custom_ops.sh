#!/bin/bash

function SetUpAscendEnv() {
    export ASCEND_HOME_PATH=/usr/local/Ascend/latest
    ls /usr/local/Ascend/
    . ${ASCEND_HOME_PATH}/bin/setenv.bash
    export ASCEND_PYTHON_PATH=${ASCEND_HOME}/python/site-packages
    export TBE_IMPL_PATH=${ASCEND_HOME}/opp/built-in/op_impl/ai_core/tbe
    export PYTHONPATH=${ASCEND_PYTHON_PATH}:${TBE_IMPL_PATH}:${PYTHONPATH}
}

function RunAscendST() {
    echo "Run mindspore_lite akg st..."
    echo "-----------------------------------------------------------------------------------------"
    local base_path=${PWD}

    pytest ${base_path}/python/akg_custom_ops/test_paged_attention.py -s
    RET=$?
    if [ ${RET} -ne 0 ]; then
      echo "Run test_paged_attention failed."
      exit ${RET}
    fi
    echo "Run test_paged_attention success"

    pytest ${base_path}/python/akg_custom_ops/test_paged_attention_mask.py -s
    RET=$?
    if [ ${RET} -ne 0 ]; then
      echo "Run test_paged_attention_mask failed."
      exit ${RET}
    fi
    echo "Run test_paged_attention_mask success"

    pytest ${base_path}/python/akg_custom_ops/test_reshape_and_cache.py -s
    RET=$?
    if [ ${RET} -ne 0 ]; then
      echo "Run test_reshape_and_cache failed."
      exit ${RET}
    fi
    echo "Run test_reshape_and_cache success"
}

# Example:sh run_python_api_ascend.sh -r /home/temp_test -e x86_gpu
while getopts "r:e:" opt; do
    case ${opt} in
    r)
        release_path=${OPTARG}
        echo "release_path is ${release_path}"
        ;;
    ?)
        echo "unknown para"
        exit 1
        ;;
    esac
done

SetUpAscendEnv

RunAscendST
