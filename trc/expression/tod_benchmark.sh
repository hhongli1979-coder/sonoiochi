base=`git rev-parse --show-toplevel`
test_case=$1
system_test=${base}/trc/system_test
app_path=${base}/mindspore/lite/build/tools/benchmark_train/benchmark_train
models_path=${system_test}/models_train
epoch_num=1
threads=1
in_folder=${base}/trc/system_test/train_io
PATH=$PATH:/opt/tools/platform-tools
#debug="gdb --args"
#debug="valgrind --leak-check=full --log-file=valgrind.txt"

function run_test() {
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
}



function run_script() {
  pushd ${base}/mindspore/lite/test/st
  ./scripts/run_net_train.sh -r ${base}/trc/system_test/release \
    -m  ${base}/trc/system_test/models_train \
    -c ${base}/trc/expression/models_ms_train.cfg \
    -i ${base}/trc/system_test/train_io \
    -e ${backend} \
    -d 66J0218B22000854 -q 2 ${epoch_num} ${valgrind}
  if [ "$?" == 0 ] ; then
    echo "**** Execution Success*****"
    exit 0
  else
    echo "****** Execution failure *******"
    exit 1
  fi
  popd
}

function run_script_lock() {
(
  echo "wait for lock..."
  flock 200
  run_script
) 200> /var/lock/mylock
}


case "${test_case}" in 
   1) 
      do_api=--unifiedApi=true
      model_name=mobilenetv2
      model_path=${models_path}/${model_name}_fwd.mindir.ms
      run_test
   ;;
    2) 
      do_api=--unifiedApi=true
      model_name=lenet_expr
      model_path=${models_path}/${model_name}.ms
      run_test
   ;;
   3) 
      model_name=mobilenetv2
      model_path=${model_name}_export_train.ms
      run_test
   ;;
   4)
      model_name=lenet
      model_path=${model_name}_export_train.ms
      run_test
      ;;
   5)
      backend=x86_train
      run_script
      ;;
   6)
      backend=arm64_train
      run_script_lock
      ;;
   7) 
     backend=arm32_train
     run_script_lock
     ;;
esac


