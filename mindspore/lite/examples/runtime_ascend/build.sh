#!/bin/bash
# Copyright 2021 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

usage()
{
  echo "Usage:"
  echo "bash build.sh [-e ascend] [-a x86|arm64] "
  echo ""
  echo "Options:"
  echo "    -e device, default Ascend."
  echo "    -a mindspore version is x86 or arm64, default x86."
}

BASEPATH=$(
  cd "$(dirname $0)" || exit
  pwd
)
get_version() {
  VERSION_STR=$(cat ${BASEPATH}/../../../../version.txt)
}

# check and set options
checkopts()
{
  # Init default values of build options
  MINDSPORE_FILE_NAME="mindspore-lite-${VERSION_STR}-linux-x64"
  MINDSPORE_FILE="${MINDSPORE_FILE_NAME}.tar.gz"
  MINDSPORE_LITE_DOWNLOAD_URL="https://ms-release.obs.cn-north-4.myhuaweicloud.com/${VERSION_STR}/MindSpore/lite/release/linux/x86_64/ascend/${MINDSPORE_FILE}"
  # Process the options
  # Process the options
  while getopts 'e:a' op
  do
    OPTARG=$(echo ${OPTARG} | tr '[A-Z]' '[a-z]')
    case "${opt}" in
      e)
        DEVICE=$OPTARG
        if [[ "X${DEVICE}" != "XAscend" ]]; then
          echo "Unknown DEVICE option ${OPTARG}!"
          usage
          exit 1
        fi
        ;;
      a)
        arch=${OPTARG}
        echo "arch is ${arch}"
        if [[ "X${arch}" != "Xx86" && "X${arch}" != "Xarm64" ]]; then
          echo "Unknown arch option ${arch}"
          usage
          exit 1
        fi
        if [[ "X${arch}" == "Xarm64" ]]; then
          MINDSPORE_FILE_NAME="mindspore-lite-${VERSION_STR}-linux-aarch64"
          MINDSPORE_FILE="${MINDSPORE_FILE_NAME}.tar.gz"
          MINDSPORE_LITE_DOWNLOAD_URL="https://ms-release.obs.cn-north-4.myhuaweicloud.com/${VERSION_STR}/MindSpore/lite/release/linux/aarch64/ascend/${MINDSPORE_FILE}"
        fi
        ;;
      ?)
        echo "unknown para"
        exit 1;;
    esac
  done
}

export ASCEND_HOME=//usr/local/Ascend/latest
if [ -d ${ASCEND_HOME}/ascend-toolkit ]; then
export LD_LIBRARY_PATH=$ASCEND_HOME/fwkacllib/lib64:/usr/local/lib:$ASCEND_HOME/ascend-toolkit/latest/fwkacllib/lib64:$ASCEND_HOME/driver/lib64:$LD_LIBRARY_PATH
export PYTHONPATH=$ASCEND_HOME/ascend-toolkit/latest/fwkacllib/python/site-packages:$PYTHONPATH
export ASCEND_OPP_PATH=$ASCEND_HOME/ascend-toolkit/latest/opp
else
export LD_LIBRARY_PATH=$ASCEND_HOME/fwkacllib/lib64:/usr/local/lib:$ASCEND_HOME/driver/lib64:$LD_LIBRARY_PATH
export PYTHONPATH=$ASCEND_HOME/fwkacllib/python/site-packages:$PYTHONPATH
export ASCEND_OPP_PATH=$ASCEND_HOME/opp
fi

get_version
checkopts "$@"

MODEL_DOWNLOAD_URL="https://download.mindspore.cn/model_zoo/official/lite/quick_start/mobilenetv2.ms"

mkdir -p build
mkdir -p lib
mkdir -p model
if [ ! -e ${BASEPATH}/model/mobilenetv2.ms ]; then
  #wget -c -O ${BASEPATH}/model/mobilenetv2.ms --no-check-certificate ${MODEL_DOWNLOAD_URL}
  cp ./*.mindir ${BASEPATH}/model/
fi
if [ ! -e ${BASEPATH}/build/${MINDSPORE_FILE} ]; then
  #wget -c -O ${BASEPATH}/build/${MINDSPORE_FILE} --no-check-certificate ${MINDSPORE_LITE_DOWNLOAD_URL}
  cp ./${MINDSPORE_FILE} ${BASEPATH}/build/
fi
tar xzvf ${BASEPATH}/build/${MINDSPORE_FILE} -C ${BASEPATH}/build/
cp -r ${BASEPATH}/build/${MINDSPORE_FILE_NAME}/runtime/lib/*.so.* ${BASEPATH}/lib
cp -r ${BASEPATH}/build/${MINDSPORE_FILE_NAME}/runtime/include ${BASEPATH}/
cd ${BASEPATH}/build || exit
cmake ${BASEPATH}
make
