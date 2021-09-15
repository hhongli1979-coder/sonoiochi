ARG FROM_IMAGE_NAME
#Base mirror
FROM $FROM_IMAGE_NAME
ARG SDK_PKG
#Copy the SDK installation package to the image
COPY ./$SDK_PKG . 
#Install SDK
RUN ./$SDK_PKG --install
#Make environment variables take effect
RUN /bin/bash -c "source ~/.bashrc"