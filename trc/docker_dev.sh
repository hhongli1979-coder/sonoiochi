#!/bin/bash
docker run -it --user $(id -u):$(id -g) -w /home/$USER --runtime=nvidia -v /home/$USER:/home/$USER --privileged=true mindspore_dev:5 /bin/bash 
