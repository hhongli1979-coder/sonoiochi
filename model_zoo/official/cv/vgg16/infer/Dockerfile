ARG FROM_IMAGE_NAME
#基础镜像
FROM $FROM_IMAGE_NAME
ARG SDK_PKG
#将SDK安装包拷贝到镜像中
COPY ./$SDK_PKG . 
#安装SDK
RUN ./$SDK_PKG --install
#使环境变量生效
RUN /bin/bash -c "source ~/.bashrc"