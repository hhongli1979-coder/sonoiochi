pushd system_test/release/ubuntu_x86/mindspore-lite-1.0.0-runtime-x86-cpu-train
base=`git rev-parse --show-toplevel`
ms_models_path=${base}/mindspore/lite/test/ms_models
train_io_path=../../../train_io
model_name=$1
app_path=${base}/mindspore/lite/build/tools/net_train/net_train
LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:${base}/lite/build/src:./third_party/libjpeg-turbo/lib:./third_party/opencv/lib \
gdb --args ${app_path} \
 --modelFile=${ms_models_path}/${model_name}_train.ms \
 --inDataFile=${train_io_path}/${model_name}_input1.bin,${train_io_path}/${model_name}_input2.bin \
 --expectedDataFile=${train_io_path}/${model_name}_outputs.bin \
 --exportFile=${ms_models_path}/${model_name}_train_exported.ms 
popd
