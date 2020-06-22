## TODO tflite fbs

file(GLOB_RECURSE TFLITE_SRC_LIST ${CMAKE_CURRENT_SOURCE_DIR}/*.cc)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../../build/converter)
add_library(tflite_parser_mid OBJECT
        ${TFLITE_SRC_LIST}
        )
