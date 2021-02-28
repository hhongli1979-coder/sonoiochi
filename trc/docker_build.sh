#!/bin/bash
docker run -it --user $(id -u):$(id -g) -w /home/$USER --runtime=nvidia -v /home/$USER:/home/$USER -v /opt/share:/opt/share --privileged=true mindspore_build:1.1.1 /bin/bash 
