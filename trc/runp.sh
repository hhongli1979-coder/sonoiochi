#!/bin/bash
base=`git rev-parse --show-toplevel`
image=mindspore_build:210311
models_path=${base}/trc/system_test/models_train
docker run --user "$(id -u):$(id -g)" \
--env CLOUD_MODEL_ZOO=${base}/model_zoo/ -w ${models_path} --runtime=nvidia -v /home/$USER:/home/$USER \
-v /opt/share:/opt/share \
--privileged=true \
${image}  python ${models_path}/$1_train_export.py
if [ "$?" != "0" ]; then
  echo "fail in export"
  exit 1
fi
lib_base=${base}/trc/system_test/release/ubuntu_x86/mindspore-lite-1.2.0-train-linux-x64
LD_LIBRARY_PATH=${lib_base}/tools/converter/lib:${lib_base}/tools/converter/third_party/glog/lib \
${base}/trc/system_test/release/ubuntu_x86/mindspore-lite-1.2.0-train-linux-x64/tools/converter/converter/converter_lite \
--fmk=MINDIR --trainModel=true --modelFile=${mindir_path}/$1_train.mindir --outputFile=${mindir_path}/$1_train.mindir
#trc/run_converter.sh ${models_path}/$1_train.mindir
if [ "$?" != "0" ]; then
  echo "failed convert on ${models_path}/$1_train.mindir"
  exit 1
fi
 echo "copy file"
 rm -f ${base}/mindspore/lite/test/benchmark_train_test/$1_train.ms
 cp ${models_path}/$1_train.mindir.ms ${base}/mindspore/lite/test/benchmark_train_test/$1_train.ms

if [ "$?" != "0" ]; then
echo "copy failed"
exit 1
fi
trc/check_time.sh -e 1 -t 1 -m $1 -p 
exit 0






