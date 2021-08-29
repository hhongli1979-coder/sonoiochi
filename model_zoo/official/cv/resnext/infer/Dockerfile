ARG FROM_IMAGE_NAME
#基础镜像
FROM $FROM_IMAGE_NAME

ARG SDK_PKG
COPY ./$SDK_PKG . 
RUN ./$SDK_PKG --install
RUN /bin/bash -c "source ~/.bashrc"