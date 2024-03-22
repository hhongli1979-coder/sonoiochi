clear

npu-smi info
export DEVICE_ID=2
export GLOG_v=3

export MS_ENABLE_RUNTIME_PROFILER=1
unset ASCEND_GLOBAL_LOG_LEVEL
unset ASCEND_SLOG_PRINT_TO_STDOUT

python -c "import mindspore; print(mindspore.__file__)"

function test_mindspore()
{
    echo "mindspore start to test $1"
    rm -rf $1
    taskset -c 0-23 python ms_perf.py $1
    ls -l $1/RuntimeProfilerJson*.json
}

function test_torch()
{
    echo "torch start to test $1"
    python pt_perf.py $1
}

test_mindspore add
test_mindspore sub
test_mindspore gelu
test_torch add
test_torch sub
test_torch gelu

