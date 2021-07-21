# Distributed under the OSI-approved BSD 3-Clause License.  See accompanying
# file Copyright.txt or https://cmake.org/licensing for details.

cmake_minimum_required(VERSION 3.16.5)

# We name the project and the target for the ExternalProject_Add() call
# to something that will highlight to the user what we are working on if
# something goes wrong and an error message is produced.

project(opencl-headers-populate NONE)

include(ExternalProject)
ExternalProject_Add(opencl-headers-populate
                     "UPDATE_DISCONNECTED" "False" "URL" "http://114.116.244.255:8081/libs/OpenCL-Headers/v2020.12.18.tar.gz" "https://github.com/KhronosGroup/OpenCL-Headers/archive/v2020.12.18.tar.gz" "URL_HASH" "MD5=ea0296fb79951f43082b742234f26c9a"
                    SOURCE_DIR          "/home/gongdaguo/work/mindspore/mindspore/lite/examples/runtime_gpu_extend/cmake-build-debug/_deps/opencl-headers-src"
                    BINARY_DIR          "/home/gongdaguo/work/mindspore/mindspore/lite/examples/runtime_gpu_extend/cmake-build-debug/_deps/opencl-headers-build"
                    CONFIGURE_COMMAND   ""
                    BUILD_COMMAND       ""
                    INSTALL_COMMAND     ""
                    TEST_COMMAND        ""
                    USES_TERMINAL_DOWNLOAD  YES
                    USES_TERMINAL_UPDATE    YES
)
