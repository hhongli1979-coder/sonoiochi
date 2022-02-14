base=`git rev-parse --show-toplevel`
ms_models_path=${base}/trc/system_test/models_train
train_io_path=${base}/trc/system_test/train_io
model_name=$1
app_path=${base}/mindspore/lite/build/tools/benchmark_train/benchmark_train
LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:${base}/lite/build/src:./third_party/libjpeg-turbo/lib:./third_party/opencv/lib \
${app_path} \
 --modelFile=${ms_models_path}/${model_name}_train.mindir.ms \
 --inDataFile=${train_io_path}/${model_name}_input \
 --expectedDataFile=${train_io_path}/${model_name}_output \
  --layerCheckSum=true \
  --timeProfiling=true
# --exportFile=${ms_models_path}/${model_name}_train_exported.ms 

