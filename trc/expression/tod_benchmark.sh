base=`git rev-parse --show-toplevel`
system_test=${base}/trc/system_test
app_path=${base}/mindspore/lite/build/tools/benchmark_train/benchmark_train
#model_path=mnv2_train.ms
model_path=mobile_export_train.ms
#model_path=../system_test/models_train/mobilenetv2_train.mindir.ms
epoch_num=1
threads=2
in_folder=${base}/trc/system_test/train_io
model_name=mobilenetv2
#debug="gdb --args"

LD_LIBRARY_PATH=${base}/mindspore/lite/build/src:${base}/mindspore/lite/build/minddata:${base}/mindspore/lite/build/_deps/jpeg_turbo-src/_build  \
   ${debug} ${app_path} \
   --epochs=${epoch_num} \
   --modelFile=${model_path} \
   --inDataFile="${in_folder}/${model_name}_input" \
   --expectedDataFile="${in_folder}/${model_name}_output" \
   --exportFile=${export_file} \
   --layerCheckSum=true \
   --timeProfiling=true \
   --numThreads=${threads} \
   --inferenceFile=${inference} \
   --lossName=${loss_name}

