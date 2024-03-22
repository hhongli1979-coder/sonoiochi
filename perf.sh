clear

npu-smi info
export DEVICE_ID=0

export GLOG_v=3

export CONTEXT_MODE=PYNATIVE_MODE
export CONTEXT_DEVICE_TARGET=Ascend
export GRAPH_OP_RUN=1

export PYTEST_ARGS="-q --disable-warnings"

cp read_csv.py /home/opsdev/zouwenxiang/test/MindSporeTest_add
cd /home/opsdev/zouwenxiang/test/MindSporeTest_add

# export TESTCASE="test_kernel_f_add_float32_6d_787x11x2x10x10x11_random"
export TESTCASE="test_e2e_f_add_float32_7d_77x10x10x2x10x10x12_random"

rm -rf operations/test_kernel_f*
rm -rf operations/test_e2e_f*

pytest $PYTEST_ARGS operations_1/test_f_add_perf.py::$TESTCASE

OP_SUMMARY=`ls -l operations/${TESTCASE}*/profiler/PROF_*/device_$DEVICE_ID/summary/op_summary*.csv | awk '{print $9}'`

tail -n 1 operations/performance_data_Ascend.csv

python read_csv.py $OP_SUMMARY
