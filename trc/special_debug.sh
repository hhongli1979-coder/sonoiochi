base=`git rev-parse --show-toplevel`
#debug="valgrind --leak-check=full --track-origins=yes"
#debug=""
debug="gdb --args"
app_path=${base}/mindspore/lite/build/tools/benchmark_train/benchmark_train
epoch_num=1
model_prefix=emnist
ms_models_path=${base}/mindspore/lite/test/st/benchmark_train_test
bb_model_file="${ms_models_path}/${model_prefix}_bb.ms"
model_file="${ms_models_path}/${model_prefix}_head.ms"
export_file="${ms_models_path}/${model_prefix}_tod_head"
threads=1
inference=""
#loss_name=StridedSlice-op313
loss_name=""
#in_folder=${base}/trc/system_test/train_io
in_folder=${base}//mindspore/lite/examples/export_models/train_io
#model_name=mini_yolov3_darknet53




LD_LIBRARY_PATH=${base}/mindspore/lite/build/src:${base}/mindspore/lite/build/minddata:${base}/mindspore/lite/build/_deps/jpeg_turbo-src/_build  \
   ${debug} ${app_path} \
   --epochs=${epoch_num} \
   --modelFile=${model_file} \
   --bbModelFile=${bb_model_file} \
   --inDataFile="${in_folder}/${model_prefix}_input" \
   --expectedDataFile="${in_folder}/${model_prefix}_output" \
   --exportFile=${export_file} \
   --layerCheckSum=false \
   --timeProfiling=false \
   --numThreads=${threads} \
   --inferenceFile=${inference} \
   --lossName=${loss_name}