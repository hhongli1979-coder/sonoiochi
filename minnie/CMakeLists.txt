set(SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../mindspore/ccsrc)
set(3RD_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../third_party)

option(BUILD_MINNIE_TYPE "build minnie type, ONCLOUD or ONDEVICE" "ONCLOUD")
if (BUILD_MINNIE_TYPE MATCHES "ONDEVICE")
    add_compile_definitions(MINNIE_ON_DEVICE)
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/BuildMinnieGraph.cmake)
elseif(BUILD_MINNIE_TYPE MATCHES "ONCLOUD")
endif()

if ((BUILD_MINNIE_TYPE MATCHES "ONCLOUD") OR (BUILD_MINNIE_TYPE MATCHES "ONDEVICE"))
    file(GLOB_RECURSE MINNIE_FBS ${SRC_DIR}/schema/*.fbs)
    ms_build_flatbuffers("${MINNIE_FBS}" "${MINNIE_FBS}" minnie_fbs "${SRC_DIR}/schema/inner")

    include_directories(${SRC_DIR})
    include_directories(${SRC_DIR}/schema/inner)

    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../mindspore/ccsrc/tools/benchmark benchmark.out)
#    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../mindspore/ccsrc/tools/converter convertor.out)
endif()
