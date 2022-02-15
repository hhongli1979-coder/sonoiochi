base=`git rev-parse --show-toplevel`
ms_models_path=${base}/trc/system_test/models_train
train_io_path=${base}/trc/system_test/train_io
model_name=$1
app_path=${base}/mindspore/lite/build/tools/benchmark_train/benchmark_train
RUNTIME=${base}/mindspore/lite/build/src
OPENCV=${base}/third_party/opencv/build/lib
MINDDATA=${base}/mindspore/lite/build/minddata
JPEG=${base}/mindspore/lite/test/do_test
LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:${RUNTIME}:${OPENCV}:${MINDDATA}:${JPEG} \
${app_path} \
 --modelFile=${ms_models_path}/${model_name}_train.mindir.ms \
 --inDataFile=${train_io_path}/${model_name}_input \
 --expectedDataFile=${train_io_path}/${model_name}_output \
  --layerCheckSum=true \
  --timeProfiling=true
# --exportFile=${ms_models_path}/${model_name}_train_exported.ms 

