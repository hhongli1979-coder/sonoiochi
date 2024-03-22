clear

npu-smi info
export DEVICE_ID=3

export GLOG_v=3

export MS_ENABLE_RUNTIME_PROFILER=1


rm -rf add
rm -rf sub
rm -rf gelu

python timeline.py add
python timeline.py sub
python timeline.py gelu

ll add/RuntimeProfilerSummary*.csv
ll sub/RuntimeProfilerSummary*.csv
ll gelu/RuntimeProfilerSummary*.csv

