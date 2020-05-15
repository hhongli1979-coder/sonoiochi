#!/bin/bash
# Copyright 2019 Huawei Technologies Co., Ltd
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

set -e

init_param() {
  OS=$(uname)
  core=$(< /proc/cpuinfo grep -c "processor")
  CUR_DIR=$(dirname "$(readlink -f ""$0"")")

  BASEPATH="${CUR_DIR}/.."

  OUTPUT_DIR="${BASEPATH}/output"
  THIRD_PARTY_DIR="${BASEPATH}/third_party"
  BUILD_DIR="${CUR_DIR}/build"
  BUILD_OUTPUT_DIR="${CUR_DIR}/output"
}

clear_build_dir() {
  [[ -n "${BUILD_DIR}" ]] && rm -rf "${BUILD_DIR}"
  mkdir -pv "${BUILD_DIR}"
  [[ -n "${BUILD_OUTPUT_DIR}" ]] && rm -rf "${BUILD_OUTPUT_DIR}"
  mkdir -pv "${BUILD_OUTPUT_DIR}"
}

usage() {
  echo -e "Usage: "
  echo -e "sh build.sh [-I arm32 | arm64] [-f]"
  echo -e " "
  echo -e "Options:"
  echo -e "    -d BUILD_TYPE=Debug, Default:Release"
  echo -e "    -c: Enable code coverage"
  echo -e "    -f: Switch compiling float16 operators on"
  echo -e "    -h: Usage"
  echo -e "    -I: Select compile platform version"
  echo -e "    -N: support npu"
  echo -e "    -j: Set make j core number"
  echo -e "    -o: only compile converter"
  echo -e "For example:"
  echo -e "Usage: sh build.sh -I arm64 -f"
  echo -e ""
}

check_options() {
  # Init default values of build options
  THREAD_NUM=8
  PREDICT_PLATFORM="x86_64"
  BUILD_TYPE="Release"
  # Process the options
  while getopts 'dhj:' opt
  do
    OPTARG=$(echo ${OPTARG} | tr '[A-Z]' '[a-z]')
    case "${opt}" in
      d)
        BUILD_TYPE="Debug"
        echo "BUILD_TYPE=debug"
        ;;
      h)
        usage
        exit 0
        ;;
      j)
        THREAD_NUM=$OPTARG
        ;;
      *)
        echo "Unknown option ${opt}!"
        usage
        exit 1
    esac
  done
}

update_git_submodel() {
  cd ${CUR_DIR}
  git submodule update --init --recursive ../third_party/googletest
  git submodule update --init --recursive ../third_party/flatbuffers
  git submodule update --init --recursive ../third_party/protobuf

  git submodule foreach -q --recursive 'curdir=$(pwd); full=$(realpath $curdir/../../.gitmodules); \
    branch="$(git config -f $full \
    submodule.$name.branch)"; git checkout ${branch}'
}

move_third_party() {
  OUTPUT_3RD_PATH="${BASEPATH}/predict/output/3rd_party"
  [[ -n "$OUTPUT_3RD_PATH" ]] && rm -rf ${OUTPUT_3RD_PATH}
  mkdir ${OUTPUT_3RD_PATH}

  # flatbuffers
  mkdir -p ${OUTPUT_3RD_PATH}/flatbuffers/flatbuffers
  cp ${BASEPATH}/third_party/flatbuffers/include/flatbuffers/* ${OUTPUT_3RD_PATH}/flatbuffers/flatbuffers

  #securec
  mkdir -p ${OUTPUT_3RD_PATH}/securec/include ${OUTPUT_3RD_PATH}/securec/lib
  cp ${BASEPATH}/third_party/securec/include/* ${OUTPUT_3RD_PATH}/securec/include
  cp ${BUILD_DIR}/securec/src/libsecurec.a ${OUTPUT_3RD_PATH}/securec/lib

  #protobuf
  mkdir -p ${OUTPUT_3RD_PATH}/protobuf/lib
  cp ${BASEPATH}/third_party/protobuf/build/lib/libprotobuf.so* ${OUTPUT_3RD_PATH}/protobuf/lib
  mkdir -p ${OUTPUT_3RD_PATH}/opencv/lib
  cp ${BASEPATH}/third_party/opencv/build/lib/libopencv_world.so* ${OUTPUT_3RD_PATH}/opencv/lib
}

build_flatbuf() {
  if [[ ! -f "${BASEPATH}"/third_party/flatbuffers/build/flatc ]]; then
    cd "${BASEPATH}/third_party/flatbuffers"
    rm -rf build && mkdir -p build && cd build && cmake .. && make -j"${core}"
  fi
}

build_protobuf() {
  echo "building protobuffer start!"
    if [[ ! -f "${BASEPATH}"/third_party/protobuf/build/bin/protoc ]]; then
      cd "${BASEPATH}/third_party/protobuf"
      rm -rf build
      mkdir -p build
      ./autogen.sh
      ./configure --prefix="${BASEPATH}/third_party/protobuf/build"
      make clean
      make -j"${core}"
      make install
    fi

#    PROTOC_SRC_DIR="${CUR_DIR}/converter/proto/post_training"
#    mkdir -p ${PROTOC_OUT_DIR}
#    echo ${PROTOC_SRC_DIR}
#    find ${PROTOC_SRC_DIR} -name *.proto | xargs "$PROTOC_BIN" -I"${PROTOC_SRC_DIR}" --cpp_out="${PROTOC_SRC_DIR}"
}

pack_output() {
  tar_time=$(date "+%Y%m%d-%H%M%S")
  mkdir -p "${BASEPATH}/output"
  cd ${BASEPATH}/predict
  if [[ "$ENABLE_NPU" == "on" ]]; then
    tar -czf "../output/MS_${tar_time}_${PREDICT_PLATFORM}_npu.tar.gz" output/
    else
    tar -czf "../output/MS_${tar_time}_${PREDICT_PLATFORM}_cpu.tar.gz" output/
  fi
}

build_predict() {
  cd "${BASEPATH}/minnie/build"
  cmake -DCMAKE_BUILD_TYPE=${BUILD_TYPE} ..
  make VERBOSE=2 -j$THREAD_NUM
  compile_mslite_ret=$?

  if [[ "${compile_mslite_ret}" -ne 0 ]]; then
      echo "build fail!"
      return 1
  fi
}

echo "---------------- minnie: build start ----------------"

check_options "$@"

init_param

update_git_submodel

clear_build_dir

build_flatbuf

build_protobuf

build_predict

build_predict_ret=$?

if [[ "${build_predict_ret}" -ne 0 ]]; then
    echo "build_predict fail!"
    exit 1
fi

#move_third_party

#pack_output

echo "---------------- success to build predict project ----------------"


