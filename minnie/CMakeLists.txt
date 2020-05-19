set(SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../mindspore/ccsrc)
set(3RD_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../third_party)

file(GLOB_RECURSE MINNIE_FBS ${SRC_DIR}/schema/*.fbs)
ms_build_flatbuffers("${MINNIE_FBS}" "${MINNIE_FBS}" minnie_fbs "${SRC_DIR}/schema/inner")

include_directories(${SRC_DIR})

add_subdirectory(${SRC_DIR}/tools/benchmark benchmark.out)
add_subdirectory(${SRC_DIR}/tools/converter convertor.out)
