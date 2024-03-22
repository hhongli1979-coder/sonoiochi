clear

npu-smi info
export DEVICE_ID=2
export GLOG_v=3

export MS_ENABLE_RUNTIME_PROFILER=1

python -c "import mindspore; print(mindspore.__file__)"

function test_timeline()
{
    echo "start to test $1"
    rm -rf $1
    taskset -c 0-23 python timeline.py $1
    ls -l $1/RuntimeProfilerJson*.json
}

test_timeline add
test_timeline sub
test_timeline gelu

