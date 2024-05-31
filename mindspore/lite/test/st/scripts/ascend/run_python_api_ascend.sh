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
    echo "Run mindspore_lite python api st..."
    echo "-----------------------------------------------------------------------------------------"
    local base_path=${PWD}
    pytest ${base_path}/python/python_api/test_check_ascend.py -s
    RET=$?
    if [ ${RET} -ne 0 ]; then
      echo "Run test_check_ascend failed. Make sure mindspore/lite/python/api/_check_ascend.py:30"
      echo "compatible_cann_versions is updated correctly!"
      exit ${RET}
    fi
    echo "Run test_check_ascend success"
    pytest ${base_path}/python/python_api/test_lite_llm_engine_api.py -s
    RET=$?
    if [ ${RET} -ne 0 ]; then
      echo "Failed to run test_lite_llm_engine_api.py"
      exit ${RET}
    fi
    echo "Run test_lite_llm_engine_api success"
    pytest ${base_path}/python/python_api/test_lite_llm_engine_error_code.py -s
    RET=$?
    if [ ${RET} -ne 0 ]; then
      echo "Failed to run test_lite_llm_engine_error_code.py"
      exit ${RET}
    fi
    echo "Run test_lite_llm_engine_error_code success"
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
