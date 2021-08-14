set(3RD_DIR ../../../third_party)
include_directories(${3RD_DIR}/protobuf/build/include)
include_directories(${3RD_DIR}/flatbuffers/include)
include_directories(${3RD_DIR}/opencv/build/include/opencv4)

file(GLOB SPARSIFIER
        ${CMAKE_CURRENT_SOURCE_DIR}/post_training_sparsifier.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/sparsify_utils.cc
        )
set_property(SOURCE ${SPARSIFIER} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_LITE)
add_library(sparsifier_mid OBJECT ${SPARSIFIER})

add_dependencies(sparsifier_mid fbs_src)
add_dependencies(sparsifier_mid fbs_inner_src)