#!/bin/bash
base=`git rev-parse --show-toplevel`
version=1.5.0
image=mindspore/mindspore-gpu:1.2.0
models_path=${base}/trc/system_test/models_train
rm -f ${base}/trc/system_test/models_train/$1_fwd.mindir
rm -f ${base}/trc/system_test/models_train/$1_train.mindir
if [ -z "$CLOUD_MODEL_ZOO" ]; then
  echo "Set model zoo to default"
  CLOUD_MODEL_ZOO=${base}/../models/
fi
docker run --user "$(id -u):$(id -g)" \
--env CLOUD_MODEL_ZOO=$CLOUD_MODEL_ZOO -w ${models_path} --runtime=nvidia -v /home/$USER:/home/$USER \
-v /opt/share:/opt/share \
--privileged=true \
${image}  python ${models_path}/$1_train_export.py
if [ "$?" != "0" ]; then
  echo "fail in export"
  exit 1
fi
lib_base=${base}/trc/system_test/release/ubuntu_x86/mindspore-lite-${version}-linux-x64
model_name=${models_path}/$1_train.mindir
if [ -f "$model_name" ]; then
  LD_LIBRARY_PATH=${lib_base}/tools/converter/lib:${lib_base}/tools/converter/third_party/glog/lib \
  ${base}/trc/system_test/release/ubuntu_x86/mindspore-lite-${version}-linux-x64/tools/converter/converter/converter_lite \
  --fmk=MINDIR --trainModel=true --modelFile=${model_name} --outputFile=${model_name}
  #trc/run_converter.sh ${models_path}/$1_train.mindir
  if [ "$?" != "0" ]; then
    echo "failed convert on ${model_name}"
    exit 1
  fi

  echo "copy file"
  rm -f ${base}/mindspore/lite/test/st/benchmark_train_test/$1_train.ms
  cp ${models_path}/$1_train.mindir.ms ${base}/mindspore/lite/test/st/benchmark_train_test/$1_train.ms

  if [ "$?" != "0" ]; then
  echo "copy failed"
  exit 1
  fi
fi  

model_name=${models_path}/$1_fwd.mindir
if [ -f "$model_name" ]; then
  echo "convert fwd file"
  LD_LIBRARY_PATH=${lib_base}/tools/converter/lib:${lib_base}/tools/converter/third_party/glog/lib \
  ${base}/trc/system_test/release/ubuntu_x86/mindspore-lite-${version}-linux-x64/tools/converter/converter/converter_lite \
  --fmk=MINDIR --modelFile=${model_name} --outputFile=${model_name}
  
  if [ "$?" != "0" ]; then
    echo "failed convert on ${model_name}"
    exit 1
  fi
fi

 echo "copy files"
 rm -f ${base}/mindspore/lite/test/st/benchmark_train_test/$1_train.ms ${base}/mindspore/lite/test/st/benchmark_train_test/$1_fwd.ms
 cp ${models_path}/$1_train.mindir.ms ${base}/mindspore/lite/test/st/benchmark_train_test/$1_train.ms  || exit 1
 if [ -f ${models_path}/$1_fwd.mindir.ms ]; then
  cp ${models_path}/$1_fwd.mindir.ms ${base}/mindspore/lite/test/st/benchmark_train_test/$1_fwd.ms  || exit 1
 fi 
 chmod -R u+w ${base}/mindspore/lite/examples/export_models/mindir
 cp ${models_path}/$1_train.mindir ${base}/mindspore/lite/examples/export_models/mindir/ || exit 1
 if [ -f ${models_path}/$1_fwd.mindir ]; then 
  cp ${models_path}/$1_fwd.mindir ${base}/mindspore/lite/examples/export_models/mindir/ || exit 1
 fi 
 echo "change mode"
 chmod u-w ${base}/mindspore/lite/examples/export_models/mindir/*.mindir
 rm -f ${base}/mindspore/lite/examples/export_models/train_io/$1_input*.bin
 cp ${base}/trc/system_test/train_io/$1_input*.bin ${base}/mindspore/lite/examples/export_models/train_io
 rm -f ${base}/mindspore/lite/examples/export_models/train_io/$1_output*.bin
 cp ${base}/trc/system_test/train_io/$1_output*.bin ${base}/mindspore/lite/examples/export_models/train_io
if [ "$?" != "0" ]; then
echo "copy failed"
exit 1
fi
${base}/trc/check_time.sh -e 1 -t 1 -m $@
exit 0
