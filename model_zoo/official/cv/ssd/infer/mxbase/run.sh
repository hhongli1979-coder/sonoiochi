#!/bin/bash

export ASCEND_HOME=/usr/local/Ascend
export ARCH_PATTERN=x86_64-linux
export ASCEND_VERSION=ascend-toolkit/latest

MXBASE_CODE_DIR=/home/lig/SSD_VGG_MS_code/infer/mxbase/C++
OM_FILE=/home/lig/SSD_VGG_MS_code/ssd_vgg16.om

export MXSDK_OPENSOURCE_DIR=${MXBASE_CODE_DIR}/opensource/dist

export LD_LIBRARY_PATH=${MXBASE_CODE_DIR}/dist/opensource/lib:/usr/local/Ascend/ascend-toolkit/latest/acllib/lib64

cd $MXBASE_CODE_DIR
rm -rf dist
mkdir dist
cd dist
cmake ..
make -j
make install

cd ${MXBASE_CODE_DIR}/samples/C++/
cp ${MXBASE_CODE_DIR}/dist/samples/C++/ssd_vgg16 .

./ssd ${OM_FILE} ./test.jpg