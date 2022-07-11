#!/bin/bash
# Copyright 2022 Huawei Technologies Co., Ltd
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

get_package_archname() {
  case $(uname -m) in
   x86_64)
     echo "linux-x64"
     ;;
   aarch64)
     echo "linux-aarch64"
     ;;
   armv7l | armv8l)
     echo "linux-aarch32"
     ;;
   *)
     echo ""
     ;;
  esac
}

BASEPATH=$(cd "$(dirname $0)" || exit; pwd)
VERSION_STR=$(cat ${BASEPATH}/../../../../version.txt)
OS_ARCH=$(uname -m)
ARCH_NAME="$(get_package_archname)"
if [ -z "${ARCH_NAME}" ]; then
    echo "not support arch"
    exit 1
fi
MODEL_DOWNLOAD_URL="https://download.mindspore.cn/model_zoo/official/lite/quick_start/mobilenetv2.ms"
MINDSPORE_FILE_NAME="mindspore-lite-${VERSION_STR}-${ARCH_NAME}"
MINDSPORE_FILE="${MINDSPORE_FILE_NAME}.tar.gz"
MINDSPORE_LITE_DOWNLOAD_URL="https://ms-release.obs.cn-north-4.myhuaweicloud.com/${VERSION_STR}/MindSpore/lite/release/linux/${OS_ARCH}/${MINDSPORE_FILE}"

mkdir -p build || exit
mkdir -p lib || exit
mkdir -p model || exit
if [ ! -e ${BASEPATH}/model/mobilenetv2.ms ]; then
    if ! wget -c -O ${BASEPATH}/model/mobilenetv2.ms --no-check-certificate ${MODEL_DOWNLOAD_URL}
    then
        echo "download mindspore model failed."
        exit 1
    fi

fi
if [ ! -e ${BASEPATH}/build/${MINDSPORE_FILE} ]; then
   if ! wget -c -O ${BASEPATH}/build/${MINDSPORE_FILE} --no-check-certificate ${MINDSPORE_LITE_DOWNLOAD_URL}
   then
       echo "download mindspore lite failed."
       exit 1
   fi
fi

if ! tar xzvf ${BASEPATH}/build/${MINDSPORE_FILE} -C ${BASEPATH}/build/
then
   echo "extract mindspore lite failed."
   exit 1
fi
cp -r ${BASEPATH}/build/${MINDSPORE_FILE_NAME}/runtime/lib/libmindspore-lite.a ${BASEPATH}/lib
cp -r ${BASEPATH}/build/${MINDSPORE_FILE_NAME}/runtime/third_party/glog/* ${BASEPATH}/lib
cp -r ${BASEPATH}/build/${MINDSPORE_FILE_NAME}/runtime/include ${BASEPATH}/
cd ${BASEPATH}/build || exit
cmake ${BASEPATH}
make
