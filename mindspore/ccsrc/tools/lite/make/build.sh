#!/usr/bin/env bash

set -e

CUR_DIR=$(cd "$(dirname $0)"; pwd)
BASE_DIR=${CUR_DIR}/../../../../../

usage()
{
  echo "Usage:"
  echo "bash build.sh [-d] [-a arm64|arm32] [-j[n]] [-m] [-f]"
  echo ""
  echo "Options:"
  echo "    -d Enable Debug"
  echo "    -m Enable Incremental compilation"
  echo "    -a Select ARM platform, default off"
  echo "    -j[n] Set the threads when building, default: -j8"
  echo "    -f Compile fp16 ops"
}

checkopts()
{
  # Init default values of build options
  THREAD_NUM="8"
  BUILD_TYPE="Release"
  BUILD_DEVICE_PLATFORM="off"
  MAKE_ONLY="off"
  ENABLE_FP16="off"

  # Process the options
  while getopts 'j:da:mf' opt
  do
    OPTARG=$(echo ${OPTARG} | tr '[A-Z]' '[a-z]')
    case "${opt}" in
      m)
        MAKE_ONLY="on"
        echo "Incremental compilation"
        ;;
      d)
        BUILD_TYPE="Debug"
        echo "Build Debug version"
        ;;
      j)
        THREAD_NUM=$OPTARG
        ;;
      a)
        if [[ "X$OPTARG" == "Xarm64" ]]; then
          BUILD_DEVICE_PLATFORM="arm64"
          echo "Enable arm64"
        elif [[ "X$OPTARG" == "Xarm32" ]]; then
          BUILD_DEVICE_PLATFORM="arm32"
          echo "Enable arm32"
        else
          echo "-I parameter must be arm64 or arm32"
          exit 1
        fi
        ;;
      f)
        ENABLE_FP16="on"
        echo "Enable fp16"
        ;;
      *)
        echo "Unknown option ${opt}!"
        usage
        exit 1
    esac
  done
}

checkndk() {
    if [ "${ANDROID_NDK}" ]; then
        echo -e "\e[31mANDROID_NDK_PATH=$ANDROID_NDK  \e[0m"
    else
        echo -e "\e[31mplease set ANDROID_NDK_PATH in environment variable for example: export ANDROID_NDK=/root/usr/android-ndk-r16b/ \e[0m"
        exit 1
    fi
}

geneflat() {
    FLAT_DIR="${BASE_DIR}/mindspore/ccsrc/tools/lite/schema"
    cd ${FLAT_DIR} && rm -rf "${FLAT_DIR}/inner" && mkdir -p "${FLAT_DIR}/inner"
    find . -name "*.fbs" -print0 | xargs -0 "${FLATC}" -c -b
    find . -name "*.fbs" -print0 | xargs -0 "${FLATC}" -c -b --reflect-types --gen-mutable --reflect-names --gen-object-api -o "${FLAT_DIR}/inner"
}

buildflat() {
    cd ${BASE_DIR}
    FLATC="${BASE_DIR}"/third_party/flatbuffers/build/flatc
    if [[ ! -f "${FLATC}" ]]; then
        git submodule update --init --recursive third_party/flatbuffers
        cd ${BASE_DIR}/third_party/flatbuffers
        rm -rf build && mkdir -pv build && cd build && cmake .. && make -j$THREAD_NUM
        geneflat
    fi
    if [[ "${MAKE_ONLY}" == "off" ]]; then
        geneflat
    fi
}

buildgtest() {
    cd ${BASE_DIR}
#    FLATC="${BASE_DIR}"/third_party/flatbuffers/build/flatc
#    if [[ ! -f "${FLATC}" ]]; then
        git submodule update --init --recursive third_party/googletest
#        cd ${BASE_DIR}/third_party/googletest
#        rm -rf build && mkdir -pv build && cd build && cmake .. && make -j$THREAD_NUM
#        geneflat
#    fi
#    if [[ "${MAKE_ONLY}" == "off" ]]; then
#        geneflat
#    fi
}

buildlite() {
    if [[ "${MAKE_ONLY}" == "off" ]]; then
        cd ${CUR_DIR}
        rm -rf build
        mkdir -pv build
        cd build
        if [[ "${BUILD_DEVICE_PLATFORM}" == "arm64" ]]; then
            checkndk
            cmake -DCMAKE_TOOLCHAIN_FILE="${ANDROID_NDK}/build/cmake/android.toolchain.cmake" -DANDROID_NATIVE_API_LEVEL="19"      \
                  -DANDROID_NDK="${ANDROID_NDK}" -DANDROID_ABI="arm64-v8a" -DANDROID_TOOLCHAIN_NAME="aarch64-linux-android-clang"  \
                  -DANDROID_STL="c++_shared" -DCMAKE_BUILD_TYPE="Release" -DBUILD_SERVER=off -DCMAKE_BUILD_TYPE=${BUILD_TYPE}      \
                  -DBUILD_DEVICE=on -DPLATFORM_ARM64=on -DBUILD_CONVERTER=off ..
        elif [[ "${BUILD_DEVICE_PLATFORM}" == "arm32" ]]; then
            checkndk
            cmake -DCMAKE_TOOLCHAIN_FILE="${ANDROID_NDK}/build/cmake/android.toolchain.cmake" -DANDROID_NATIVE_API_LEVEL="19"      \
                  -DANDROID_NDK="${ANDROID_NDK}" -DANDROID_ABI="armeabi-v7a" -DANDROID_TOOLCHAIN_NAME="clang"                      \
                  -DANDROID_STL="c++_shared" -DCMAKE_BUILD_TYPE="Release" -DBUILD_SERVER=off -DCMAKE_BUILD_TYPE=${BUILD_TYPE}      \
                  -DBUILD_DEVICE=on -DPLATFORM_ARM32=on -DBUILD_CONVERTER=off ..
        else
            cmake -DBUILD_SERVER=off -DBUILD_DEVICE=on -DPLATFORM_ARM64=off -DBUILD_CONVERTER=off -DCMAKE_BUILD_TYPE=${BUILD_TYPE} ..
        fi
    else
        echo ">>>>>>>><<<<<<<<<"
        cd ${CUR_DIR}/build
    fi
    VERBOSE=2 make -j$THREAD_NUM
}

echo "---------------- mindspore lite: build start ----------------"
checkopts "$@"
buildflat
buildgtest
buildlite
COMPILE_RET=$?
if [[ "${COMPILE_RET}" -ne 0 ]]; then
    echo "---------------- mindspore lite: build failed ----------------"
else
    echo "---------------- mindspore lite: build success ----------------"
fi
