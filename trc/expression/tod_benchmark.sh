base=`git rev-parse --show-toplevel`
test_case=$1
system_test=${base}/trc/system_test
app_path=${base}/mindspore/lite/build/tools/benchmark_train/benchmark_train
models_path=${system_test}/models_train
epoch_num=1
threads=1
in_folder=${base}/trc/system_test/train_io
#debug="gdb --args"
#debug="valgrind --leak-check=full --log-file=valgrind.txt"

case "${test_case}" in 
   1) 
      do_api=--unifiedApi=true
      model_name=mobilenetv2
      model_path=${models_path}/${model_name}_fwd.mindir.ms
   ;;
   2) 
      model_name=mobilenetv2
      model_path=${model_name}_export_train.ms
   ;;
   3)
      model_name=lenet
      model_path=${model_name}_export_train.ms
   ;;
esac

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
   --lossName=${loss_name} \
   ${do_api}


