#!/bin/bash
base=`git rev-parse --show-toplevel`
image=mindspore/mindspore-gpu:1.3.0
models_path=${base}/trc/ops_test/models_train
mindir_path=${base}/trc/ops_test/mindir
version=1.5.0
docker run --user "$(id -u):$(id -g)" \
-w ${models_path} --runtime=nvidia -v /home/$USER:/home/$USER \
-v /opt/share:/opt/share \
--privileged=true \
${image}  python ${models_path}/$1_train_export.py
if [ "$?" != "0" ]; then
  echo "fail in export"
  exit 1
fi

if [ "$?" = "0" ]; then
<<<<<<< HEAD
  lib_base=${base}/trc/system_test/release/ubuntu_x86/mindspore-lite-1.3.0-linux-x64
  LD_LIBRARY_PATH=${lib_base}/tools/converter/lib:${lib_base}/tools/converter/third_party/glog/lib \
  ${base}/trc/system_test/release/ubuntu_x86/mindspore-lite-1.3.0-linux-x64/tools/converter/converter/converter_lite \
=======
  lib_base=${base}/trc/system_test/release/ubuntu_x86/mindspore-lite-${version}-linux-x64
  LD_LIBRARY_PATH=${lib_base}/tools/converter/lib:${lib_base}/tools/converter/third_party/glog/lib \
  ${base}/trc/system_test/release/ubuntu_x86/mindspore-lite-${version}-linux-x64/tools/converter/converter/converter_lite \
>>>>>>> b32e9ffda56078156d30bde1a255700c6aff1105
   --fmk=MINDIR --trainModel=true --modelFile=${mindir_path}/$1_train.mindir --outputFile=${mindir_path}/$1_train.mindir
  # ${base}/trc/run_converter.sh ${mindir_path}/$1_train.mindir
fi
if [ "$?" = "0" ]; then
 echo "copy file"
 rm -f ${base}/mindspore/lite/test/st/benchmark_train_test/$1_train.ms
 cp ${mindir_path}/$1_train.mindir.ms ${base}/mindspore/lite/test/st/benchmark_train_test/$1_train.ms
else
  echo "fail in export"
  exit 1
fi
if [ "$?" = "0" ]; then
 ${base}/trc/check_time.sh -i ${base}/trc/ops_test/train_io -e 1 -t 1 -m $1 $2
fi





