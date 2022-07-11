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

display_usage()
{
    echo -e "\nUsage: build.sh [-r release.tar.gz]\n"
}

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

checkopts()
{
  TARBALL=""
  while getopts 'r:' opt
  do
    case "${opt}" in
      r)
        TARBALL=$OPTARG
        ;;
      *)
        echo "Unknown option ${opt}!"
        display_usage
        exit 1
    esac
  done
}

checkopts "$@"

BASEPATH=$(cd "$(dirname $0)" || exit; pwd)
VERSION_STR=$(cat ${BASEPATH}/../../../../version.txt)
OS_ARCH=$(uname -m)
ARCH_NAME="$(get_package_archname)"
if [ -z "${ARCH_NAME}" ]; then
    echo "not support arch"
    exit 1
fi
MINDSPORE_FILE_NAME="mindspore-lite-${VERSION_STR}-${ARCH_NAME}"
MINDSPORE_FILE="${MINDSPORE_FILE_NAME}.tar.gz"
MINDSPORE_LITE_DOWNLOAD_URL="https://ms-release.obs.cn-north-4.myhuaweicloud.com/${VERSION_STR}/MindSpore/lite/release/linux/${ARCH_NAME}/${MINDSPORE_FILE}"

mkdir -p build/${MINDSPORE_FILE_NAME}
mkdir -p lib

if [ -n "$TARBALL" ]; then
  cp ${TARBALL} ${BASEPATH}/build/${MINDSPORE_FILE}
fi

if [ ! -e ${BASEPATH}/build/${MINDSPORE_FILE} ]; then
  wget -c -O ${BASEPATH}/build/${MINDSPORE_FILE} --no-check-certificate ${MINDSPORE_LITE_DOWNLOAD_URL}
fi

tar xzvf ${BASEPATH}/build/${MINDSPORE_FILE} -C ${BASEPATH}/build/${MINDSPORE_FILE_NAME} --strip-components=1

cp -r ${BASEPATH}/build/${MINDSPORE_FILE_NAME}/runtime/lib/* ${BASEPATH}/lib
cp ${BASEPATH}/build/${MINDSPORE_FILE_NAME}/runtime/third_party/libjpeg-turbo/lib/*so.* ${BASEPATH}/lib
cd ${BASEPATH}/ || exit

mvn package
