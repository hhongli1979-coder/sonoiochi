cmake_minimum_required(VERSION 3.14)
project (OpTest)

option(ENABLE_ARM "enable arm" on)

add_compile_definitions(BUILD_TEST)
if (ENABLE_ARM)
    set(ASSEMBLY_SRC
            ${CMAKE_CURRENT_SOURCE_DIR}/fp32/assembly/arm64/IndirectGemm8x8.s)
    set_property(SOURCE ${ASSEMBLY_SRC} PROPERTY LANGUAGE C)
    add_compile_definitions(ENABLE_ARM)
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../../)

## use ANDROID_NDK to cross compile
if (ENABLE_ARM)
    if (NOT DEFINED ENV{ANDROID_NDK})
        message(FATAL_ERROR "env ANDROID_NDK should be setted for ARM compile")
    endif()
    set(CMAKE_CXX_FLAGS "CMAKE_CXX_FLAGS -DCMAKE_TOOLCHAIN_FILE=$ENV{ANDROID_NDK}/build/cmake/android.toolchain.cmake")
    set(CMAKE_CXX_FLAGS "CMAKE_CXX_FLAGS -DANDROID_NATIVE_API_LEVEL=19")
    set(CMAKE_CXX_FLAGS "CMAKE_CXX_FLAGS -DANDROID_NDK=$ENV{ANDROID_NDK}")
    set(CMAKE_CXX_FLAGS "CMAKE_CXX_FLAGS -DANDROID_ABI=arm64-v8a")
    set(CMAKE_CXX_FLAGS "CMAKE_CXX_FLAGS -DANDROID_TOOLCHAIN_NAME=aarch64-linux-android-clang")
    set(CMAKE_CXX_FLAGS "CMAKE_CXX_FLAGS -DANDROID_STL=c++_shared")
endif()


add_executable(optest
        ${CMAKE_CURRENT_SOURCE_DIR}/opdemo.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/common/convolution_common.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/fp32/convolution.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/quantization/quantize.cc
        ${ASSEMBLY_SRC}
        )
