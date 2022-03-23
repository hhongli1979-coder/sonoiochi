#!/bin/bash
base=`git rev-parse --show-toplevel`
#docker_image=mindspore_dev_pytorch:1.1.0
docker_image=mindspore/mindspore-gpu:1.3.0
#docker_image=mindspore_build:210712
docker run -it --user $(id -u):$(id -g) \
--env CLOUD_MODEL_ZOO=${base}/model_zoo \
-w ${base} \
--runtime=nvidia \
-v /home/$USER:/home/$USER -v /opt/share:/opt/share \
--privileged=true \
${docker_image} /bin/bash 


#mindspore_dev_pytorch:1.1.0
#mindspore/mindspore-gpu:1.1.0
