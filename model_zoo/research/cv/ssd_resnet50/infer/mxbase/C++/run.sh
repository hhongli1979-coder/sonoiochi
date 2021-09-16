#!/bin/bash

export ASCEND_HOME=/usr/local/Ascend
export ARCH_PATTERN=x86_64-linux
export ASCEND_VERSION=nnrt/latest
# OM_FILE=/home/data/sjtu_liu/CLY/SSD_ResNet50/ssd_resnet50.om

MXBASE_CODE_DIR=/home/sjtu_liu/CLY/SSD_ResNet50/mxbase/C++
OM_FILE=/home/sjtu_liu/CLY/SSD_ResNet50/ssd_resnet50.om
cd $MXBASE_CODE_DIR
rm -rf dist
mkdir dist
cd dist
cmake ..
make -j
make install

cd ${MXBASE_CODE_DIR}
cp ${MXBASE_CODE_DIR}/dist/ssd_resnet50 .

# ./ssd_resnet50 ${OM_FILE} ./test.jpg
