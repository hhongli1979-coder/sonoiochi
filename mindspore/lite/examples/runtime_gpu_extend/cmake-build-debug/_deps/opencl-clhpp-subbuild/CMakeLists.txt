# Distributed under the OSI-approved BSD 3-Clause License.  See accompanying
# file Copyright.txt or https://cmake.org/licensing for details.

cmake_minimum_required(VERSION 3.16.5)

# We name the project and the target for the ExternalProject_Add() call
# to something that will highlight to the user what we are working on if
# something goes wrong and an error message is produced.

project(opencl-clhpp-populate NONE)

include(ExternalProject)
ExternalProject_Add(opencl-clhpp-populate
                     "UPDATE_DISCONNECTED" "False" "URL" "http://114.116.244.255:8081/libs/OpenCL-CLHPP/v2.0.12.tar.gz" "https://github.com/KhronosGroup/OpenCL-CLHPP/archive/v2.0.12.tar.gz" "URL_HASH" "MD5=bd00fca8f861b3b65660d719f00a58dd"
                    SOURCE_DIR          "/home/gongdaguo/work/mindspore/mindspore/lite/examples/runtime_gpu_extend/cmake-build-debug/_deps/opencl-clhpp-src"
                    BINARY_DIR          "/home/gongdaguo/work/mindspore/mindspore/lite/examples/runtime_gpu_extend/cmake-build-debug/_deps/opencl-clhpp-build"
                    CONFIGURE_COMMAND   ""
                    BUILD_COMMAND       ""
                    INSTALL_COMMAND     ""
                    TEST_COMMAND        ""
                    USES_TERMINAL_DOWNLOAD  YES
                    USES_TERMINAL_UPDATE    YES
)
