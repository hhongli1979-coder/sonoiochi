cmake_minimum_required(VERSION 3.12.1)
project (mindata-lite)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++17")
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fvisibility=hidden")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fvisibility=hidden")
set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -s")

option(DEBUG_MODE "Enable debug" OFF)
option(ENABLE_ASAN "Enable Google Sanitizer to find memory bugs" OFF)
option(MINDDATA_LITE_PLATFORM "predict arm64" x86_64)

set(MD_LITE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(MD_LITE_BUILD_DIR ${CMAKE_CURRENT_SOURCE_DIR}/build/${MINDDATA_LITE_PLATFORM})
set(3RD_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../third_party)
set(ENABLE_ANDROID ON)

if (DEBUG_MODE)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g")
  set(CMAKE_BUILD_TYPE "Debug")
  set(ENABLE_ASAN ON)
else()
  set(CMAKE_BUILD_TYPE "Release")
endif()

include_directories(${3RD_DIR}/googletest/googletest/include/)
include_directories(${3RD_DIR}/googletest/googlemock/include/)

if("${MINDDATA_LITE_PLATFORM}" STREQUAL "arm64")
  message("*********************minddata lite compile arm*********************")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DMS_USE_ARM=1")
  set(ANDROID_NDK $ENV{ANDROID_NDK})
  if(ANDROID_NDK)
    add_subdirectory(${3RD_DIR}/googletest ${CMAKE_BINARY_DIR}/googletest)
    link_directories(${MD_LITE_BUILD_DIR}/googletest/googlemock/gtest)

    add_subdirectory(${3RD_DIR}/securec ${CMAKE_BINARY_DIR}/securec)
    link_directories(${MD_LITE_BUILD_DIR}/securec/src)

    include_directories(${3RD_DIR}/eigen/)
    include_directories(${3RD_DIR}/securec/include)
    include_directories(${3RD_DIR}/json/include)

    add_library(jpeg-turbo STATIC IMPORTED)
    set_target_properties(jpeg-turbo PROPERTIES
        IMPORTED_LOCATION ${3RD_DIR}/libjpeg-turbo/lib/libturbojpeg.a
    )
    include_directories(${3RD_DIR}/libjpeg-turbo/include)

    add_subdirectory(${3RD_DIR}/eigen ${CMAKE_BINARY_DIR}/eigen)

    set(nlohmann_json_DIR ${3RD_DIR}/json/build)
    find_package(nlohmann_json REQUIRED)

    set(OpenCV_DIR ${3RD_DIR}/opencv/build)
    find_package(OpenCV REQUIRED)
    include_directories(${OpenCV_INCLUDE_DIRS})
  else()
    message(FATAL_ERROR "please set ANDROID_NDK in environment variable for example: export ANDROID_NDK=/root/usr/android-ndk-r16b/")
  endif()

  include_directories(${ANDROID_SYSROOT}/usr/include/)
  if(${ANDROID_ABI} STREQUAL "armeabi-v7a")
    include_directories(${ANDROID_SYSROOT}/usr/include/arm-linux-androideabi)
  elseif(${ANDROID_ABI} STREQUAL "arm64-v8a")
    include_directories(${ANDROID_SYSROOT}/usr/include/aarch64-linux-android)
  else()
    include_directories(${ANDROID_SYSROOT}/usr/include/arm-linux-androideabi)
  endif()

else()
  # include libsecurec.a x86
  message("*********************minddata lite x86*********************")
  if(EXISTS "${MD_LITE_DIR}/../build/mindspore/securec/src/libsecurec.a")
    link_directories(${MD_LITE_DIR}/../build/mindspore/securec/src)
  else()
    include(${MD_LITE_DIR}/../cmake/dependency_securec.cmake)
    link_directories(${MD_LITE_BUILD_DIR}/securec/src)
  endif()

  # include libgtest.so x86
  if(EXISTS "${MD_LITE_DIR}/../build/googletest/googlemock/gtest/libgtest.so")
    link_directories(${MD_LITE_DIR}/../build/googletest/googlemock/gtest)
  else()
    include(${MD_LITE_DIR}/../cmake/dependency_gtest.cmake)
    link_directories(${MD_LITE_BUILD_DIR}/googletest/googlemock/gtest)
  endif()

  #uses mindspore utils.cmake

  set(ENABLE_X86 ON)

  include(${MD_LITE_DIR}/../cmake/utils.cmake)

  include(${MD_LITE_DIR}/../cmake/external_libs/jpeg_turbo.cmake)

  include(${MD_LITE_DIR}/../cmake/external_libs/eigen.cmake)

  include(${MD_LITE_DIR}/../cmake/external_libs/json.cmake)

  include(${MD_LITE_DIR}/../cmake/external_libs/opencv.cmake)
endif()

add_subdirectory(dataset)
add_subdirectory(dataset-test)
