#!/bin/bash
docker run -it --user $(id -u):$(id -g) --runtime=nvidia -v /home/$USER:/home/$USER --privileged=true mindspore/mindspore-gpu:0.7.0-beta /bin/bash 
