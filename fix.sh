clear
npu-smi info
export DEVICE_ID=6
echo "Device ID: $DEVICE_ID"
export ROOT=/home/zwx/
export PYTHONPATH=$ROOT/mindspore/build/package:$PYTHONPATH
echo $PYTHONPATH
export PYTEST_ARGS="-q -rA --disable-warnings"

function test() {
    rm -rf graphs
    LOG_FILE=${OP}-${CONTEXT_DEVICE_TARGET}-${CONTEXT_MODE}-${GRAPH_OP_RUN}.log
    echo "start test $ROOT/test/MindSporeTest_${OP}/$LOG_FILE"
    if [ $OP == "add" ]; then
        pytest $PYTEST_ARGS operations_1/test_f_extend_add.py::test_dynamic_shape_f_extend_add
#         pytest $PYTEST_ARGS operations_1/test_f_extend_add.py
    elif [ $OP == "sub" ]; then
        pytest $PYTEST_ARGS operations/test_extend_sub.py::test_dynamic_shape_functional_sub
#         pytest $PYTEST_ARGS operations/test_extend_sub.py
    fi
}

function set_env_ascend() {
#     export MS_DISABLE_KERNEL_BACKOFF=1
    export CONTEXT_DEVICE_TARGET=Ascend
}

function set_env_pynative() {
    export CONTEXT_MODE=PYNATIVE_MODE
    export GRAPH_OP_RUN=0
}

function set_env_keybykey() {
    export CONTEXT_MODE=GRAPH_MODE
    export GRAPH_OP_RUN=1

}

function set_env_ge() {
    export CONTEXT_MODE=GRAPH_MODE
    export GRAPH_OP_RUN=0
}

function test_in_ascend() {
    cd $ROOT/test/MindSporeTest_${OP}
    set_env_ascend
#     set_env_pynative
#     test
    set_env_keybykey
    test
#     set_env_ge
#     test
}

export GLOG_v=3

export OP=add
test_in_ascend
# export OP=sub
# test_in_ascend
