#!/bin/bash
base=`git rev-parse --show-toplevel`
docker_image=mindspore/mindspore-gpu:1.2.0.torch
user="$(id -u):$(id -g)"
if [ "$1" == "root" ]; then
  user="root:root"
fi
docker run -it --user ${user} \
--env CLOUD_MODEL_ZOO=${base}/model_zoo \
-w ${base} \
--runtime=nvidia \
-v /home/$USER:/home/$USER -v /opt/share:/opt/share \
--privileged=true \
${docker_image} /bin/bash 
