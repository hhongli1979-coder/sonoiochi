#!/bin/bash
base=`git rev-parse --show-toplevel`
image=mindspore/mindspore-gpu:1.2.0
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
trc/run_converter.sh ${models_path}/$1_train.mindir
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






