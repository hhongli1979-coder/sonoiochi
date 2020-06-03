include_directories(${PREDICT_DIR})
include_directories(${3RD_DIR}/securec/include)
include_directories(${PREDICT_DIR}/../mindspore/ccsrc)
include_directories(${PREDICT_DIR}/../mindspore)

file(GLOB_RECURSE _CURRENT_SRC_FILES RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "*.cc")
set_property(SOURCE ${_CURRENT_SRC_FILES} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_MD)

# include log_level
add_library(mindspore_gvar SHARED ${PREDICT_DIR}/../mindspore/ccsrc/gvar/logging_level.cc)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++17")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC -fvisibility=default")
option(ENABLE_ASAN "Enable Google Sanitizer to find memory bugs" OFF)

if (DEBUG_MODE)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g")
option(ENABLE_ASAN "Enable Google Sanitizer to find memory bugs" ON)
endif()

if (ENABLE_ANDROID)
  add_compile_definitions(ENABLE_ANDROID)
endif()

if (ENABLE_X86)
  add_compile_definitions(ENABLE_X86)
endif()

add_library(ccsrc_common_util
  OBJECT
  ${PREDICT_DIR}/../mindspore/ccsrc/common/utils.cc)

add_library(ccsrc_utils_log_adapter
  OBJECT
  ${PREDICT_DIR}/../mindspore/ccsrc/utils/log_adapter.cc)

add_subdirectory(util)
add_subdirectory(core)
add_subdirectory(engine)
add_subdirectory(kernels)
add_subdirectory(api)

set(submodules
  $<TARGET_OBJECTS:ccsrc_common_util>
  $<TARGET_OBJECTS:utils>
  $<TARGET_OBJECTS:ccsrc_utils_log_adapter>
  $<TARGET_OBJECTS:kernels>
  $<TARGET_OBJECTS:kernels-image>
  $<TARGET_OBJECTS:kernels-data>
  $<TARGET_OBJECTS:API>
  $<TARGET_OBJECTS:engine-datasetops>
  $<TARGET_OBJECTS:engine-datasetops-source>
  $<TARGET_OBJECTS:engine-datasetops-source-sampler>
  $<TARGET_OBJECTS:engine>
  $<TARGET_OBJECTS:core>)

if (NOT ENABLE_X86)
  set(submodules
    ${submodules}
    hello.cc)
endif()

add_library(dataset_lite
  SHARED
  ${submodules})


target_link_options(dataset_lite PRIVATE -Wl,-init,mindspore_log_init)


if (ENABLE_X86)
  target_link_libraries(dataset_lite
    mindspore_gvar
    securec
    mindspore::protobuf
    mindspore::jpeg_turbo 
    mindspore::opencv_core 
    mindspore::opencv_imgcodecs
    mindspore::opencv_imgproc
    mindspore::eigen
    mindspore::json)
else()
  target_link_libraries(dataset_lite
    mindspore_gvar
    protobuf
    jpeg-turbo
    securec
    opencv_core
    opencv_imgcodecs
    opencv_imgproc
    nlohmann_json)
endif()
