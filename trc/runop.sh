#!/bin/bash
base=`git rev-parse --show-toplevel`
image=mindspore/mindspore-gpu:1.2.0
models_path=${base}/trc/ops_test/models_train
mindir_path=${base}/trc/ops_test/mindir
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
    ${base}/trc/run_converter.sh ${mindir_path}/$1_train.mindir
fi
if [ "$?" = "0" ]; then
 echo "copy file"
 rm -f ${base}/mindspore/lite/test/benchmark_train_test/$1_train.ms
 cp ${mindir_path}/$1_train.mindir.ms ${base}/mindspore/lite/test/benchmark_train_test/$1_train.ms
fi
if [ "$?" = "0" ]; then
 ${base}/trc/check_time.sh -i ${base}/trc/ops_test/train_io -e 1 -t 1 -m $1 -p 
fi





