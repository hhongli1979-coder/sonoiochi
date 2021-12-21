#!/bin/bash
base=`git rev-parse --show-toplevel`
version=1.5.0
image=mindspore/mindspore-gpu:1.2.0
enable_fp16=0
models_path=${base}/trc/system_test/models_train
args=$@
for i in $@
do
  case "$i" in
    "-o")
    enable_fp16=1
    ;;
  esac
done
rm -f ${base}/trc/system_test/models_train/$1_fwd.mindir
rm -f ${base}/trc/system_test/models_train/$1_train.mindir
if [ -z "$CLOUD_MODEL_ZOO" ]; then
  echo "Set model zoo to default"
  CLOUD_MODEL_ZOO=${base}../models/
fi
if [ "$1" == "resnet" ] || [ "$1" == "resnet_mix_precision" ]
then
  args=""
fi
docker run --user "$(id -u):$(id -g)" \
--env CLOUD_MODEL_ZOO=${CLOUD_MODEL_ZOO} -w ${models_path} --runtime=nvidia -v /home/$USER:/home/$USER \
-v /opt/share:/opt/share \
--privileged=true \
${image}  python ${models_path}/$1_train_export.py $args
if [ "$?" != "0" ]; then
  echo "fail in export"
  exit 1
fi

lib_base=${base}/trc/system_test/release/ubuntu_x86/mindspore-lite-${version}-linux-x64
model_path=${models_path}/$1
if [ $enable_fp16 -eq 1 ]; then
  model_path=${models_path}/$1_mix_precision
fi  
echo "model path:" ${model_path}
model_file=${model_path}_train.mindir
LD_LIBRARY_PATH=${lib_base}/tools/converter/lib:${lib_base}/tools/converter/third_party/glog/lib \
${base}/trc/system_test/release/ubuntu_x86/mindspore-lite-${version}-linux-x64/tools/converter/converter/converter_lite \
--fmk=MINDIR --trainModel=true --modelFile=${model_file} --outputFile=${model_file}
#trc/run_converter.sh ${models_path}/$1_train.mindir
if [ "$?" != "0" ]; then
  echo "failed convert on ${model_file}"
  exit 1
fi  

model_file=${model_path}_fwd.mindir
if [ -f "$model_file" ]; then
  echo "convert fwd file"
  LD_LIBRARY_PATH=${lib_base}/tools/converter/lib:${lib_base}/tools/converter/third_party/glog/lib \
  ${base}/trc/system_test/release/ubuntu_x86/mindspore-lite-${version}-linux-x64/tools/converter/converter/converter_lite \
  --fmk=MINDIR --modelFile=${model_file} --outputFile=${model_file}
  
  if [ "$?" != "0" ]; then
    echo "failed convert on ${model_file}"
    exit 1
  fi
fi

 echo "copy files"
 model_name=$1
 if [ $enable_fp16 -eq 1 ]; then
  model_name=$1_mix_precision
 fi  
 rm -f ${base}/mindspore/lite/test/st/benchmark_train_test/${model_name}_train.ms ${base}/mindspore/lite/test/st/benchmark_train_test/${model_name}_fwd.ms
 cp ${models_path}/${model_name}_train.mindir.ms ${base}/mindspore/lite/test/st/benchmark_train_test/${model_name}_train.ms  || exit 1
 if [ -f ${models_path}/${model_name}_fwd.mindir.ms ]; then
  cp ${models_path}/${model_name}_fwd.mindir.ms ${base}/mindspore/lite/test/st/benchmark_train_test/${model_name}_fwd.ms  || exit 1
 fi 
 chmod -R u+w ${base}/mindspore/lite/examples/export_models/mindir
 cp ${models_path}/${model_name}_train.mindir ${base}/mindspore/lite/examples/export_models/mindir/ || exit 1
 if [ -f ${models_path}/${model_name}_fwd.mindir ]; then 
  cp ${models_path}/${model_name}_fwd.mindir ${base}/mindspore/lite/examples/export_models/mindir/ || exit 1
 fi 
 echo "change mode"
 chmod u-w ${base}/mindspore/lite/examples/export_models/mindir/*.mindir
 rm -f ${base}/mindspore/lite/examples/export_models/train_io/${model_name}_input*.bin
 cp ${base}/trc/system_test/train_io/${model_name}_input*.bin ${base}/mindspore/lite/examples/export_models/train_io
 rm -f ${base}/mindspore/lite/examples/export_models/train_io/${model_name}_output*.bin
 cp ${base}/trc/system_test/train_io/${model_name}_output*.bin ${base}/mindspore/lite/examples/export_models/train_io
if [ "$?" != "0" ]; then
echo "copy failed"
exit 1
fi
${base}/trc/check_time.sh -e 1 -t 1 -m $@
exit 0
