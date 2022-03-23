#!/bin/bash
base=`git rev-parse --show-toplevel`
app_path=${base}/mindspore/lite/build/tools/benchmark_train/benchmark_train
in_folder=${base}/trc/system_test/train_io
model=mini_yolov3_darknet53
image=mindspore/mindspore-gpu:1.2.0.cv2
#image=mindspore/mindspore-gpu:1.2.0
models_path=${base}/trc/system_test/models_train
#model_zoo=$(realpath ${base}/../models)
model_zoo=${base}/model_zoo
version=1.5.0
model_name=${models_path}/${model}_train.mindir

if [ "$1" = "export" ]; then
   rm -f ${models_path}/${model}_train.mindir || exit 1
   docker run --user "$(id -u):$(id -g)" \
   --env CLOUD_MODEL_ZOO=${model_zoo} -w ${models_path} --runtime=nvidia -v /home/$USER:/home/$USER \
   -v /opt/share:/opt/share \
   --privileged=true \
   ${image}  python ${models_path}/${model}_train_export.py 
  if [ "$?" != "0" ]; then
    echo "fail in export"
    exit 1
   fi
  shift
fi

lib_base=${base}/trc/system_test/release/ubuntu_x86/mindspore-lite-${version}-linux-x64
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
 rm -f ${base}/mindspore/lite/test/st/benchmark_train_test/${model}_train.ms || exit 1
 cp ${models_path}/${model}_train.mindir.ms ${base}/mindspore/lite/test/st/benchmark_train_test/${model}_train.ms || exit 1
else
  echo "did not convert !!!!"
fi

inputs="${in_folder}/${model}_input"
epoch_num=1
threads=1

${base}/trc/check_time.sh -e 1 -t 1 -m ${model} -l StridedSlice-op313 $@
