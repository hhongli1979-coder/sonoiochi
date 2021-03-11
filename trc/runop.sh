#!/bin/bash
base=`git rev-parse --show-toplevel`
image=mindspore_build:210311
models_path=${base}/trc/ops_test/models_train
docker run --user "$(id -u):$(id -g)" \
--env CLOUD_MODEL_ZOO=${base}/model_zoo/ -w ${models_path} --runtime=nvidia -v /home/$USER:/home/$USER \
-v /opt/share:/opt/share \
--privileged=true \
${image}  python ${models_path}/$1_train_export.py
if [ "$?" != "0" ]; then
  echo "fail in export"
  exit 1
fi

if [ "$?" = "0" ]; then
    trc/run_converter.sh ${models_path}/$1_train.mindir
fi
if [ "$?" = "0" ]; then
 echo "copy file"
 rm -f ${base}/mindspore/lite/test/benchmark_train_test/$1_train.ms
 cp ${models_path}/$1_train.mindir.ms ${base}/mindspore/lite/test/benchmark_train_test/$1_train.ms
fi
if [ "$?" = "0" ]; then
 trc/check_time.sh -i ${base}/trc/ops_test/train_io -e 1 -t 1 -m $1 -p 
fi





