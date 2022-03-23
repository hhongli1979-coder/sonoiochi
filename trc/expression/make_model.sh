base=`git rev-parse --show-toplevel`
train_path=${base}/trc/system_test/models_train
docker_image=mindspore/mindspore-gpu:1.2.0
library_paths=${base}/mindspore/lite/test/do_test:\
${base}/mindspore/lite/build/tools/converter/registry
model_name=$1

#docker_image=mindspore_build:210712
docker run -it --user $(id -u):$(id -g) \
--env CLOUD_MODEL_ZOO=${base}/../models/ \
-w ${base} \
--runtime=nvidia \
-v /home/$USER:/home/$USER -v /opt/share:/opt/share \
--privileged=true \
${docker_image} /bin/bash -c \
"cd ${train_path} && python ${model_name}_train_export.py"

LD_LIBRARY_PATH=${library_paths} ${base}/trc/run_converter.sh ${train_path}/${model_name}_train.mindir
LD_LIBRARY_PATH=${library_paths} ${base}/trc/run_converter.sh ${train_path}/${model_name}_fwd.mindir
