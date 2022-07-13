set(3RD_DIR ../../../third_party)
include_directories(${3RD_DIR}/protobuf/build/include)
include_directories(${3RD_DIR}/flatbuffers/include)
include_directories(${3RD_DIR}/opencv/build/include/opencv4)

file(GLOB QUANTIZER
        ${CMAKE_CURRENT_SOURCE_DIR}/quant_helper/*
        ${CMAKE_CURRENT_SOURCE_DIR}/*.cc
        )

if(MSLITE_ENABLE_WEIGHT_DECODE)
    list(REMOVE_ITEM QUANTIZER ${CMAKE_CURRENT_SOURCE_DIR}/fse_decoder.cc)
    list(REMOVE_ITEM QUANTIZER ${CMAKE_CURRENT_SOURCE_DIR}/fse_bit_stream.cc)
endif()

set_property(SOURCE ${QUANTIZER} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_LITE)
add_library(quantizer_mid OBJECT ${QUANTIZER})

add_dependencies(quantizer_mid fbs_src)
add_dependencies(quantizer_mid fbs_inner_src)
