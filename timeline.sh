clear

npu-smi info
export DEVICE_ID=3

export GLOG_v=3

export MS_ENABLE_RUNTIME_PROFILER=1

function test_timeline()
{
    echo "start to test $1"
    rm -rf $1
    python timeline.py $1
    ls -l $1/RuntimeProfilerSummary*.json

}

test_timeline add
test_timeline sub
test_timeline gelu

