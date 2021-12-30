BASE_DIR=`git rev-parse --show-toplevel`
THIRDPARTYLIB=${BASE_DIR}/build/output/tmp/mindspore-lite-1.5.0-linux-x64/runtime/lib
GLOGLIB=${BASE_DIR}/build/output/tmp/mindspore-lite-1.5.0-linux-x64/runtime/third_party/glog
LD_LIBRARY_PATH=${MSLIB}:${THIRDPARTYLIB}:${GLOGLIB} gdb ./lenet
